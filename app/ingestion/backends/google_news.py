import re

import feedparser

from app.ingestion import config as ingest_config


def build_query(person: str) -> str:
    q = re.sub(r"\s+", "+", person.strip())
    return f'"{q}"'


def query_person_feed(person: str, limit: int = 30):
    url = ingest_config.GOOGLE_NEWS_RSS.format(
        query=build_query(person),
        hl=ingest_config.HL,
        gl=ingest_config.GL,
        lang=ingest_config.LANG,
    )
    d = feedparser.parse(url)
    return list(d.get("entries", []))[:limit]
