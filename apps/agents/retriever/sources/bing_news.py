import re

import feedparser


def build_query(person: str) -> str:
    q = re.sub(r"\s+", "+", person.strip())
    return q


def query_person_feed(person: str, limit: int | None = 30):
    use_limit = int(limit) if limit is not None else 30
    url = f"https://www.bing.com/news/search?q={build_query(person)}&format=RSS"
    d = feedparser.parse(url)
    return list(d.get("entries", []))[:use_limit]
