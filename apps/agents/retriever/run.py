from __future__ import annotations

import argparse
import hashlib
import sys
import time
from typing import Any, Dict, List, Optional, TypedDict

from agents.retriever import config as ingest_config
from agents.retriever.fetch.fetch_article import fetch_and_parse
from agents.retriever.nlp.person_filter import is_relevant_person_mention
from agents.retriever.sources import bing_news, google_news, wiki_profile

# from agents.retriever.store.csv_sink import write_csv
# from agents.retriever.store.excel_sink import write_excel_by_person
# from agents.retriever.store.json_sink import write_json, write_jsonl
# from agents.retriever.store.sqlite_sink import SQLiteSink
from dateutil import parser as dtp

__all__ = ["run_ingestion"]

# def test_financials_to_file():
#     """Fetch financial data and save it as a JSON file for inspection."""
#     symbol = "AAPL"  # Example: Apple
#     try:
#         # Fetch the data
#         data = fetch_financials(symbol)

#         # Save the raw JSON to a file
#         output_path = "financials_output.json"
#         with open(output_path, "w") as f:
#             json.dump(data, f, indent=2)

#         print(f"Financial data saved to {output_path}")

#     except Exception as e:
#         print(f"Error fetching financials: {e}")


# ---------------------- Utilities ----------------------
def sha1(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8")).hexdigest()


class IngestionResult(TypedDict):
    articles: List[Dict[str, Any]]
    profiles: List[Dict[str, Any]]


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
) -> IngestionResult:
    """
    Programmatic entry point. Returns a list[dict] of articles with fields:
      person, title, publish_date, url, source, content
    """
    seen = set()
    results: List[Dict] = []
    # articles: List[Dict] = []
    profiles: List[Dict] = []
    # db = SQLiteSink(sqlite_db) if sqlite_db else None

    for person in people:
        kept, dropped = 0, 0

        # ---- Select News Source ----
        if source == "google":
            items = google_news.query_person_feed(person, limit=per_person_limit)
        elif source == "bing":
            items = bing_news.query_person_feed(person, limit=per_person_limit)
        elif source == "profile":
            profile = wiki_profile.get_profile(person)
            if profile:
                profiles.append({"person": person.lower(), **profile})
                # if out_json:
                #     write_json(out_json, [profile])
                # if profile_json:
                #     write_json(profile_json, [profile])
            continue
        elif source == "all":
            g_items = google_news.query_person_feed(person, limit=per_person_limit)
            b_items = bing_news.query_person_feed(person, limit=per_person_limit)
            items = g_items + b_items

            profile = wiki_profile.get_profile(person)
            if profile:
                profiles.append({"person": person.lower(), **profile})
                # if profile_json:
                #     write_json(profile_json, [profile])
        else:
            raise ValueError(f"Unsupported source: {source}")

        if debug:
            print(f"[DEBUG] RSS items for {person}: {len(items)}", file=sys.stderr)

        # ---- Process Each Item ----
        for idx, item in enumerate(items, 1):
            # ----- Standard RSS flow (Google/Bing/etc.) -----
            url = item.get("link") or item.get("id")
            if not url:
                dropped += 1
                if debug:
                    print(
                        f"[DEBUG] ({person}) item#{idx}: missing URL", file=sys.stderr
                    )
                continue

            # Resolve Bing redirect
            if "bing.com/news/apiclick" in url:
                from urllib.parse import parse_qs, urlparse

                qs = parse_qs(urlparse(url).query)
                real = qs.get("url", [None])[0]
                if real:
                    if debug:
                        print(
                            f"[DEBUG] ({person}) resolved Bing redirect -> {real}",
                            file=sys.stderr,
                        )
                    url = real

            # Fetch and parse article
            art = fetch_and_parse(
                url,
                user_agent=ingest_config.USER_AGENT,
                timeout=ingest_config.REQUEST_TIMEOUT_S,
            )
            if not art or not art.get("content"):
                dropped += 1
                if debug:
                    print(
                        f"[DEBUG] ({person}) item#{idx}: fetch/parse failed -> {url}",
                        file=sys.stderr,
                    )
                time.sleep(delay_s)
                continue

            title = art["title"]
            content = art["content"]

            # Convert publish_date to timestamp
            publish_date = art["publish_date"] or item.get("published", "")
            if publish_date:
                try:
                    dt = dtp.parse(publish_date)
                    publish_date = dt.timestamp()
                except Exception:
                    publish_date = 0.0  # Use 0.0 for invalid dates
            else:
                publish_date = 0.0  # Default to Unix epoch if no date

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
                if debug:
                    print(
                        f"[DEBUG] ({person}) filtered: {title[:100]}", file=sys.stderr
                    )
                time.sleep(delay_s)
                continue

            # ---- Deduplication ----
            key = sha1(f"{person}|{url}")
            if key in seen:
                dropped += 1
                if debug:
                    print(f"[DEBUG] ({person}) dup -> {url}", file=sys.stderr)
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

            # if db:
            #     db.upsert(rec)

            if debug:
                print(f"[DEBUG] ({person}) ✅ kept: {title[:100]}", file=sys.stderr)
            time.sleep(delay_s)

        if debug:
            print(
                f"[SUMMARY] {person}: {kept} kept, {dropped} dropped", file=sys.stderr
            )

    # ---- Sort by date ----
    results.sort(key=_sort_key_publish_date, reverse=True)

    # ---- Output sinks ----
    # if out_csv:
    #     write_csv(out_csv, results)
    # if out_json:
    #     write_json(out_json, results)
    # if out_jsonl:
    #     write_jsonl(out_jsonl, results)
    # if excel_path:
    #     write_excel_by_person(excel_path, results)

    return {"articles": results, "profiles": profiles}


# ---------------------- CLI Wrapper ----------------------
def main():
    ap = argparse.ArgumentParser(description="HNWI News Ingestion Pipeline")
    ap.add_argument(
        "--people", required=True, type=str, help="Comma-separated list of names"
    )
    ap.add_argument("--limit", type=int, default=ingest_config.MAX_PER_PERSON)
    ap.add_argument("--delay", type=float, default=ingest_config.DEFAULT_DELAY_S)
    # ap.add_argument("--out", type=str, default=None, help="CSV file path")
    # ap.add_argument(
    #     "--json",
    #     dest="json_path",
    #     type=str,
    #     default=None,
    #     help="JSON file path (array)",
    # )
    # ap.add_argument(
    #     "--jsonl",
    #     dest="jsonl_path",
    #     type=str,
    #     default=None,
    #     help="JSONL file path (one object per line)",
    # )
    # ap.add_argument("--sqlite", type=str, default=None, help="SQLite DB path")
    # ap.add_argument(
    #     "--excel",
    #     dest="excel_path",
    #     type=str,
    #     default=None,
    #     help="Excel .xlsx path (one sheet per person)",
    # )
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
    # test_financials_to_file()
    main()
