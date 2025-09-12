from __future__ import annotations

import argparse
import hashlib
import time
from typing import Dict, List, Optional

from dateutil import parser as dtp

from apps.ingestion import config as ingest_config
from apps.ingestion.fetch.fetch_article import fetch_and_parse
from apps.ingestion.nlp.person_filter import is_relevant_person_mention
from apps.ingestion.sources import bing_news, google_news, reddit, yahoo_news
from apps.ingestion.store.csv_sink import write_csv
from apps.ingestion.store.excel_sink import write_excel_by_person
from apps.ingestion.store.json_sink import write_json, write_jsonl
from apps.ingestion.store.sqlite_sink import SQLiteSink

__all__ = ["run_ingestion"]


def sha1(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8")).hexdigest()


def normalize_people(s: str) -> List[str]:
    return [p.strip() for p in s.split(",") if p.strip()]


def _sort_key_publish_date(rec: Dict):
    # missing/invalid dates go last
    try:
        return dtp.parse(rec.get("publish_date") or "1900-01-01T00:00:00Z")
    except Exception:
        return dtp.parse("1900-01-01T00:00:00Z")


def run_ingestion(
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
    fuzzy_threshold: int = 78,
    require_two_tokens: bool = False,
    source: str = "google",
    reddit_mode: str = "both",
    reddit_time: str = "month",
    reddit_max_comments: int = 20,
) -> List[Dict]:
    """
    Programmatic entry point. Returns a list[dict] of articles with fields:
      person, title, publish_date, url, source, content

    Optional side effects:
      - Writes CSV/JSON/JSONL/Excel if corresponding paths are provided.
      - Upserts into SQLite if sqlite_db is provided.
    """
    seen = set()
    results: List[Dict] = []
    db = SQLiteSink(sqlite_db) if sqlite_db else None

    for person in people:
        kept, dropped = 0, 0

        if source == "google":
            items = google_news.query_person_feed(person, limit=per_person_limit)
        elif source == "yahoo":
            items = yahoo_news.query_person_feed(person, limit=per_person_limit)
        elif source == "bing":
            items = bing_news.query_person_feed(person, limit=per_person_limit)
        elif source == "reddit":
            items = reddit.query_person_feed(
                person,
                limit=per_person_limit,
                mode=reddit_mode,
                time_filter=reddit_time,
                max_comments=reddit_max_comments,
                debug=debug,
            )
        elif source == "all":
            g_items = google_news.query_person_feed(person, limit=per_person_limit)
            b_items = bing_news.query_person_feed(person, limit=per_person_limit)
            r_items = reddit.query_person_feed(
                person,
                limit=per_person_limit,
                mode=reddit_mode,
                time_filter=reddit_time,
                max_comments=reddit_max_comments,
                debug=debug,
            )
            items = g_items + b_items + r_items
        else:
            raise ValueError(f"Unsupported source: {source}")

        if debug:
            print(f"[DEBUG] RSS items for {person}: {len(items)}")

        for idx, item in enumerate(items, 1):
            # --- Branch: items from reddit vs items from RSS backends ---
            if source == "reddit" or (
                "source" in item and item.get("source") == "reddit"
            ):
                # reddit dict schema
                url = item.get("url") or item.get("permalink")
                title = item.get("title") or ""
                content = item.get("content") or ""
                publish_date = item.get("publish_date") or ""
                src = item.get("source") or "reddit"
                comments = item.get("comments")

                if not url:
                    dropped += 1
                    if debug:
                        print(f"[DEBUG] ({person}) item#{idx}: reddit item missing URL")
                    continue

                # If it's an external link and we have no content, try to fetch full article text
                if "reddit.com" not in (url or "") and not content.strip():
                    if url.lower().endswith(
                        (".jpg", ".jpeg", ".png", ".gif", ".mp4", ".webm")
                    ):
                        if debug:
                            print(
                                f"[DEBUG] ({person}) item#{idx}: media-only post, keeping title+comments"
                            )
                    else:
                        if debug:
                            print(
                                f"[DEBUG] ({person}) item#{idx}: fetching external article for reddit link: {url}"
                            )
                        art = fetch_and_parse(
                            url,
                            user_agent=ingest_config.USER_AGENT,
                            timeout=ingest_config.REQUEST_TIMEOUT_S,
                        )
                        if art and art.get("content"):
                            # enrich reddit record with fetched article content/title/source
                            title = art.get("title") or title
                            content = art.get("content") or content
                            publish_date = art.get("publish_date") or publish_date
                            src = art.get("source") or src
                            comments = item.get("comments")
                        else:
                            if debug:
                                print(
                                    f"[DEBUG] ({person}) item#{idx}: external fetch failed; keeping selftext only"
                                )

                # Drop if still empty content (optional)
                if not content.strip() and not (comments and len(comments) > 0):
                    dropped += 1
                    if debug:
                        print(
                            f"[DEBUG] ({person}) item#{idx}: empty post (no text, no comments) -> {url}"
                        )
                    time.sleep(delay_s)
                    continue

            else:
                # --- normal RSS backends path (google/bing/yahoo) ---
                url = item.get("link") or item.get("id")
                if not url:
                    dropped += 1
                    if debug:
                        print(f"[DEBUG] ({person}) item#{idx}: missing URL")
                    continue

                # Resolve Bing redirect in-place (you already had this)
                if "bing.com/news/apiclick" in url:
                    from urllib.parse import parse_qs, urlparse

                    qs = parse_qs(urlparse(url).query)
                    real = qs.get("url", [None])[0]
                    if real:
                        if debug:
                            print(
                                f"[DEBUG] ({person}) resolved Bing redirect -> {real}"
                            )
                        url = real

                art = fetch_and_parse(
                    url,
                    user_agent=ingest_config.USER_AGENT,
                    timeout=ingest_config.REQUEST_TIMEOUT_S,
                )
                if not art or not art.get("content"):
                    dropped += 1
                    if debug:
                        print(
                            f"[DEBUG] ({person}) item#{idx}: fetch/parse failed -> {url}"
                        )
                    time.sleep(delay_s)
                    continue

                title = art["title"]
                content = art["content"]
                publish_date = art["publish_date"] or (item.get("published") or "")
                src = art["source"]

            # --- common filter & dedupe for both branches ---
            passes = (
                True
                if no_filter
                else is_relevant_person_mention(
                    person,
                    title,
                    content,
                    mode=filter_mode,
                    fuzzy_threshold=fuzzy_threshold,
                    require_two_tokens=require_two_tokens,
                )
            )
            if not passes:
                dropped += 1
                if debug:
                    print(f"[DEBUG] ({person}) filtered: {title[:100]}")
                time.sleep(delay_s)
                continue

            key = sha1(f"{person}|{url}")
            if key in seen:
                dropped += 1
                if debug:
                    print(f"[DEBUG] ({person}) dup -> {url}")
                time.sleep(delay_s)
                continue
            seen.add(key)

            rec = {
                "person": person,
                "title": title,
                "publish_date": publish_date,
                "url": url,
                "source": src,
                "content": content,
                "comments": comments,
            }
            results.append(rec)
            kept += 1

            if db:
                db.upsert(rec)

            if debug:
                print(f"[DEBUG] ({person}) ✅ kept: {title[:100]}")
            time.sleep(delay_s)

        if debug:
            print(f"[SUMMARY] {person}: {kept} kept, {dropped} dropped")

    # Sort latest-first
    results.sort(key=_sort_key_publish_date, reverse=True)

    # Optional sinks
    if out_csv:
        write_csv(out_csv, results)
    if out_json:
        write_json(out_json, results)
    if out_jsonl:
        write_jsonl(out_jsonl, results)
    if excel_path:
        write_excel_by_person(excel_path, results)

    return results


# --- CLI wrapper keeps backward compatibility ---
def main():
    ap = argparse.ArgumentParser(description="HNWI News Ingestion Pipeline")
    ap.add_argument(
        "--people", required=True, type=str, help="Comma-separated list of names"
    )
    ap.add_argument("--limit", type=int, default=ingest_config.MAX_PER_PERSON)
    ap.add_argument("--delay", type=float, default=ingest_config.DEFAULT_DELAY_S)
    ap.add_argument("--out", type=str, default=None, help="CSV file path")
    ap.add_argument(
        "--json",
        dest="json_path",
        type=str,
        default=None,
        help="JSON file path (array)",
    )
    ap.add_argument(
        "--jsonl",
        dest="jsonl_path",
        type=str,
        default=None,
        help="JSONL file path (one object per line)",
    )
    ap.add_argument("--sqlite", type=str, default=None, help="SQLite DB path")
    ap.add_argument(
        "--excel",
        dest="excel_path",
        type=str,
        default=None,
        help="Excel .xlsx path (one sheet per person)",
    )
    ap.add_argument("--no-filter", action="store_true", help="Disable relevance filter")
    ap.add_argument("--debug", action="store_true", help="Debug logging")
    ap.add_argument(
        "--filter-mode",
        choices=["strict", "balanced", "loose"],
        default="balanced",
        help="Relevance gate aggressiveness",
    )
    ap.add_argument(
        "--fuzzy-threshold", type=int, default=78, help="Fuzzy match threshold"
    )
    ap.add_argument(
        "--require-two-tokens",
        action="store_true",
        help="Require first+last tokens to match (disambiguates single-word names)",
    )
    ap.add_argument(
        "--source",
        choices=["google", "yahoo", "bing", "reddit", "all"],
        default="google",
        help="News source backend to use",
    )
    ap.add_argument(
        "--reddit-mode",
        choices=["new", "top", "both"],
        default="both",
        help="For --source reddit/all: which Reddit ranking to use",
    )
    ap.add_argument(
        "--reddit-time",
        choices=["hour", "day", "week", "month", "year", "all"],
        default="month",
        help="For --source reddit/all with mode=top/both: time window for top search",
    )
    ap.add_argument(
        "--reddit-max-comments",
        type=int,
        default=20,
        help="Max comments to collect per reddit post",
    )

    args = ap.parse_args()

    run_ingestion(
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
        fuzzy_threshold=args.fuzzy_threshold,
        require_two_tokens=args.require_two_tokens,
        source=args.source,
        reddit_mode=args.reddit_mode,
        reddit_time=args.reddit_time,
        reddit_max_comments=args.reddit_max_comments,
    )


if __name__ == "__main__":
    main()
