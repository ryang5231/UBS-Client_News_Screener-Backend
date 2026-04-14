from __future__ import annotations

import argparse
import hashlib
import sys
import time
from typing import Any, Dict, List, TypedDict

from apps.agents.retriever import config as ingest_config
from apps.agents.retriever.fetch.fetch_article import fetch_and_parse_many
from apps.agents.retriever.nlp.person_filter import is_relevant_person_mention
from apps.agents.retriever.sources import (
    bing_news,
    google_news,
    wiki_profile,
)
from apps.agents.retriever.sources.forbes_profile import ForbesScraper

from dateutil import parser as dtp

__all__ = ["run_ingestion"]


# ---------------------- Utilities ----------------------
def sha1(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8")).hexdigest()


class IngestionResult(TypedDict):
    articles: List[Dict[str, Any]]
    combined_profile: Dict[str, Any]


def normalize_people(s: str) -> List[str]:
    return [p.strip() for p in s.split(",") if p.strip()]


def _sort_key_publish_date(rec: Dict):
    """Sort by publish_date (latest first)."""
    try:
        # If it's already a timestamp (float), return it directly
        if isinstance(rec.get("publish_date"), (int, float)):
            return float(rec["publish_date"])
        # Otherwise parse the date string to timestamp
        dt = dtp.parse(rec.get("publish_date") or "1900-01-01T00:00:00Z")
        return dt.timestamp()
    except Exception:
        return 0.0  # Return Unix epoch for invalid dates


# ---------------------- Main Ingestion ----------------------
def run_ingestion(
    people: List[str],
    per_person_limit: int = ingest_config.MAX_PER_PERSON,
    delay_s: float = ingest_config.DEFAULT_DELAY_S,
    hitl_search_terms: str = "",
    no_filter: bool = False,
    debug: bool = False,
    filter_mode: str = "balanced",
    source: str = "google",
) -> IngestionResult:
    """
    Programmatic entry point. Returns a list[dict] of articles with fields:
      person, title, publish_date, url, source, content
    """
    seen = set()
    results: List[Dict] = []
    combined_profile: Dict = {}

    # Init forbes scraper on startup and keep it running
    scraper = None
    if source in ["profile", "all"]:
        if debug:
            print("[Retriever][DEBUG] Booting headless browser session...", file=sys.stderr)
        scraper = ForbesScraper(headless=True)
        scraper.__enter__()

    # try finally blocks for safe teardown of scraper
    try: 
        for person in people:
            kept, dropped = 0, 0

            # ---- Select News Source ----
            if source == "google":
                items = google_news.query_person_feed(
                    person, hitl_search_terms, limit=per_person_limit
                )
            elif source == "bing":
                items = bing_news.query_person_feed(
                    person, hitl_search_terms, limit=per_person_limit
                )
            elif source == "profile":
                combined_profile = {"person": person.lower()}
                profile = wiki_profile.get_profile(person)
                if scraper:
                    forbes = scraper.find_profile(person.lower())
                    if forbes:
                        combined_profile["forbes"] = forbes
                if profile:
                    combined_profile["wikipedia"] = profile
                continue
            elif source == "all":
                g_items = google_news.query_person_feed(
                    person, hitl_search_terms, limit=per_person_limit
                )
                b_items = bing_news.query_person_feed(
                    person, hitl_search_terms, limit=per_person_limit
                )
                items = g_items + b_items

                combined_profile = {"person": person.lower()}
                profile = wiki_profile.get_profile(person)
                if scraper:
                    forbes_profile_data = scraper.find_profile(person.lower())
                    if forbes_profile_data:
                        combined_profile.update(forbes_profile_data)

                if profile:
                    combined_profile.update(profile)
            else:
                raise ValueError(f"Unsupported source: {source}")

            if debug:
                print(f"[Retriever][DEBUG] RSS items for {person}: {len(items)}", file=sys.stderr)

            # ---- Extract URLs for Threading ----
            urls_to_fetch = []
            for item in items:
                url = item.get("link") or item.get("id")
                if url:
                    urls_to_fetch.append(url)
                else:
                    dropped += 1
                    if debug:
                        print(f"[Retriever][DEBUG] ({person}): missing URL in RSS item", file=sys.stderr)

            # ---- Concurrent Fetch and Parse ----
            if debug:
                print(f"[Retriever][DEBUG] Fetching {len(urls_to_fetch)} articles concurrently...", file=sys.stderr)
            
            fetched_articles = fetch_and_parse_many(
                urls_to_fetch, 
                user_agent=ingest_config.USER_AGENT, 
                timeout=ingest_config.REQUEST_TIMEOUT_S, 
                debug=debug
            )

            # ---- Process Returned Articles ----
            for art in fetched_articles:
                url = art["url"]
                title = art["title"]
                content = art["content"]
                publish_date = art.get("publish_date", 0.0)
                src = art.get("source", "")

                # ---- Filtering ----
                passes = (
                    True
                    if no_filter
                    else is_relevant_person_mention(
                        person, title, content, mode=filter_mode
                    )
                )
                if not passes:
                    dropped += 1
                    if debug:
                        print(
                            f"[Retriever][DEBUG] ({person}) filtered: {title[:100]}", file=sys.stderr
                        )
                    time.sleep(delay_s)
                    continue

                # ---- Deduplication ----
                key = sha1(f"{person}|{url}")
                if key in seen:
                    dropped += 1
                    if debug:
                        print(f"[Retriever][DEBUG] ({person}) dup -> {url}", file=sys.stderr)
                    time.sleep(delay_s)
                    continue
                seen.add(key)

                # ---- Record Final ----
                rec = {
                    "person": person,
                    "title": title,
                    "publish_date": publish_date,
                    "url": url,
                    "source": src,
                    "content": content,
                }
                results.append(rec)
                kept += 1

                if debug:
                    print(f"[Retriever][DEBUG] ({person}) ✅ kept: {title[:100]}", file=sys.stderr)
                time.sleep(delay_s)

            if debug:
                print(
                    f"[Retriever results] {person}: {kept} kept, {dropped} dropped", file=sys.stderr
                )

    finally:
        if scraper:
            if debug:
                print("[DEBUG] Tearing down browser session...", file=sys.stderr)
            scraper.__exit__(None, None, None)
            
    # ---- Sort by date ----
    results.sort(key=_sort_key_publish_date, reverse=True)

    return {"articles": results, "combined_profile": combined_profile}


# ---------------------- CLI Wrapper ----------------------
def main():
    ap = argparse.ArgumentParser(description="HNWI News Ingestion Pipeline")
    ap.add_argument(
        "--people", required=True, type=str, help="Comma-separated list of names"
    )
    ap.add_argument("--limit", type=int, default=ingest_config.MAX_PER_PERSON)
    ap.add_argument("--delay", type=float, default=ingest_config.DEFAULT_DELAY_S)
    ap.add_argument("--no-filter", action="store_true", help="Disable relevance filter")
    ap.add_argument("--debug", action="store_true", help="Debug logging")
    ap.add_argument(
        "--filter-mode",
        choices=["strict", "balanced", "loose"],
        default="balanced",
        help="Relevance gate aggressiveness",
    )
    ap.add_argument(
        "--source",
        choices=["google", "yahoo", "bing", "profile", "all"],
        default="google",
        help="News source backend to use",
    )
    ap.add_argument(
        "--profile-json",
        type=str,
        default=None,
        help="JSON file path for profile data (for --source profile)",
    )

    args = ap.parse_args()

    run_ingestion(
        people=normalize_people(args.people),
        per_person_limit=args.limit,
        delay_s=args.delay,
        no_filter=args.no_filter,
        debug=args.debug,
        filter_mode=args.filter_mode,
        source=args.source,
    )


if __name__ == "__main__":
    main()
