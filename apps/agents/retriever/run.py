from __future__ import annotations

import argparse
import hashlib
import time
import logging
from typing import Dict, List, Optional

from agents.retriever import config as ingest_config
from agents.retriever.fetch.fetch_article import fetch_and_parse
from agents.retriever.nlp.person_filter import is_relevant_person_mention
from agents.retriever.sources import bing_news, google_news, wiki_profile
from agents.retriever.store.csv_sink import write_csv
from agents.retriever.store.excel_sink import write_excel_by_person
from agents.retriever.store.json_sink import write_json, write_jsonl
from agents.retriever.store.sqlite_sink import SQLiteSink
from dateutil import parser as dtp

__all__ = ["run_retriever"]

# -------------------------
# Logging
# -------------------------
logger = logging.getLogger(__name__)
# run_retriever param: debug=True, controls debug mode
logging.basicConfig(level=logging.INFO)
logging.getLogger("azure.core.pipeline.policies.http_logging_policy").setLevel(logging.WARNING)


# -------------------------
# Utilities
# -------------------------
def sha1(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8")).hexdigest()


def normalize_people(s: str) -> List[str]:
    return [p.strip() for p in s.split(",") if p.strip()]


def _sort_key_publish_date(rec: Dict):
    """Sort by publish_date (latest first)."""
    try:
        return dtp.parse(rec.get("publish_date") or "1900-01-01T00:00:00Z")
    except Exception:
        return dtp.parse("1900-01-01T00:00:00Z")


# -------------------------
# Main Ingestion
# -------------------------
def run_retriever(
    people: List[str],
    per_person_limit: int = ingest_config.MAX_PER_PERSON,
    delay_s: float = ingest_config.DEFAULT_DELAY_S,
    out_csv: Optional[str] = None,
    out_json: Optional[str] = None,
    out_jsonl: Optional[str] = None,
    sqlite_db: Optional[str] = None,
    excel_path: Optional[str] = None,
    no_filter: bool = False,
    debug: bool = False,
    filter_mode: str = "balanced",
    source: str = "google",
    profile_json: Optional[str] = None,
) -> List[Dict]:
    """
    Programmatic entry point. Returns a list[dict] of articles with fields:
      person, title, publish_date, url, source, content
    """
    logger.setLevel(logging.DEBUG if debug else logging.INFO)
    seen = set()
    results: List[Dict] = []
    db = SQLiteSink(sqlite_db) if sqlite_db else None

    for person in people:
        kept, dropped = 0, 0

        # ---- Select News Source ----
        if source == "google":
            items = google_news.query_person_feed(person, limit=per_person_limit)
        elif source == "bing":
            items = bing_news.query_person_feed(person, limit=per_person_limit)
        elif source == "profile":
            items = []
            profile = wiki_profile.get_profile(person)
            if profile:
                results.append({"person": person, **profile})
                if out_json:
                    write_json(out_json, [profile])
                if profile_json:
                    write_json(profile_json, [profile])
            continue
        elif source == "all":
            g_items = google_news.query_person_feed(person, limit=per_person_limit)
            b_items = bing_news.query_person_feed(person, limit=per_person_limit)
            items = g_items + b_items

            profile = wiki_profile.get_profile(person)
            if profile:
                items.append(profile)
                if profile_json:
                    write_json(profile_json, [profile])
        else:
            raise ValueError(f"Unsupported source: {source}")

        logger.debug("[Retriever] RSS items for %s: %d", person, len(items))

        # ---- Process Each Item ----
        for idx, item in enumerate(items, 1):
            # ----- Standard RSS flow (Google/Bing/etc.) -----
            url = item.get("link") or item.get("id")
            if not url:
                dropped += 1
                logger.debug("[Retriever] (%s) item#%d: missing URL", person, idx)
                continue

            # Resolve Bing redirect
            if "bing.com/news/apiclick" in url:
                from urllib.parse import parse_qs, urlparse

                qs = parse_qs(urlparse(url).query)
                real = qs.get("url", [None])[0]
                if real:
                    logger.debug("[Retriever] (%s) resolved Bing redirect -> %s", person, real)
                    url = real

            # Fetch and parse article
            art = fetch_and_parse(
                url,
                user_agent=ingest_config.USER_AGENT,
                timeout=ingest_config.REQUEST_TIMEOUT_S,
            )
            if not art or not art.get("content"):
                dropped += 1
                logger.debug("[Retriever] (%s) item#%d: fetch/parse failed -> %s", person, idx, url)
                time.sleep(delay_s)
                continue

            title = art["title"]
            content = art["content"]
            publish_date = art["publish_date"] or item.get("published", "")
            src = art["source"]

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
                logger.debug("[Retriever] (%s) filtered: %s", person, (title or "")[:100])
                time.sleep(delay_s)
                continue

            # ---- Deduplication ----
            key = sha1(f"{person}|{url}")
            if key in seen:
                dropped += 1
                logger.debug("[Retriever] (%s) dup -> %s", person, url)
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

            if db:
                db.upsert(rec)

            logger.debug("[Retriever] (%s) ✅ kept: %s", person, (title or "")[:100])
            time.sleep(delay_s)

        logger.info("[Retriever] - SUMMARY %s: %d kept, %d dropped", person, kept, dropped)

    # ---- Sort by date ----
    results.sort(key=_sort_key_publish_date, reverse=True)

    # ---- Output sinks ----
    if out_csv:
        write_csv(out_csv, results)
    if out_json:
        write_json(out_json, results)
    if out_jsonl:
        write_jsonl(out_jsonl, results)
    if excel_path:
        write_excel_by_person(excel_path, results)

    return results

def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for the retriever."""
    parser = argparse.ArgumentParser(description="HNWI News Retriever Pipeline")

    # Core options
    parser.add_argument(
        "--people",
        required=True,
        type=str,
        help="Comma-separated list of names",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=ingest_config.MAX_PER_PERSON,
        help="Max number of articles per person",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=ingest_config.DEFAULT_DELAY_S,
        help="Delay in seconds between requests",
    )
    parser.add_argument(
        "--source",
        choices=["google", "yahoo", "bing", "profile", "all"],
        default="google",
        help="News source backend to use",
    )
    parser.add_argument(
        "--filter-mode",
        choices=["strict", "balanced", "loose"],
        default="balanced",
        help="Relevance gate aggressiveness",
    )
    parser.add_argument(
        "--no-filter",
        action="store_true",
        help="Disable relevance filter",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable debug logging",
    )

    # Output options
    parser.add_argument(
        "--out",
        dest="out_csv",
        type=str,
        default=None,
        help="CSV file path",
    )
    parser.add_argument(
        "--json",
        dest="out_json",
        type=str,
        default=None,
        help="JSON file path (array format)",
    )
    parser.add_argument(
        "--jsonl",
        dest="out_jsonl",
        type=str,
        default=None,
        help="JSONL file path (one object per line)",
    )
    parser.add_argument(
        "--sqlite",
        dest="sqlite_db",
        type=str,
        default=None,
        help="SQLite DB path",
    )
    parser.add_argument(
        "--excel",
        dest="excel_path",
        type=str,
        default=None,
        help="Excel .xlsx path (one sheet per person)",
    )
    parser.add_argument(
        "--profile-json",
        type=str,
        default=None,
        help="JSON file path for profile data (for --source profile)",
    )

    return parser


# -------------------------
#  CLI Wrapper 
# -------------------------
def main():
    args = build_parser().parse_args()

    run_retriever(
        people=normalize_people(args.people),
        per_person_limit=args.limit,
        delay_s=args.delay,
        out_csv=args.out,
        out_json=args.json_path,
        out_jsonl=args.jsonl_path,
        sqlite_db=args.sqlite,
        excel_path=args.excel_path,
        no_filter=args.no_filter,
        debug=args.debug,
        filter_mode=args.filter_mode,
        source=args.source,
        profile_json=args.profile_json,
    )


if __name__ == "__main__":
    main()
