# app/workers/ingest_news.py
from apps.ingestion.run import run_ingestion


def run_hnwi_ingest(people_csv: str, limit: int = 25) -> list[dict]:
    people = [p.strip() for p in people_csv.split(",") if p.strip()]
    results = run_ingestion(
        people=people,
        per_person_limit=limit,
        out_csv=None,
        out_json=None,
        out_jsonl=None,
        excel_path=None,
        no_filter=False,
        debug=False,
        filter_mode="balanced",
        fuzzy_threshold=78,
    )
    # TODO: upsert into your DB via your ORM here if needed
    return results
