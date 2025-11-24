import re

import feedparser
from apps.config_loader import get_google_news_cfg

_cfg = get_google_news_cfg()


def build_query(person: str) -> str:
    q = re.sub(r"\s+", "+", person.strip())
    return f'"{q}"'


def query_person_feed(
    person: str, hitl_search_terms: str = "", limit: int | None = None
):
    # allow caller override; else fall back to YAML
    use_limit = int(limit) if limit is not None else _cfg["default_limit"]

    raw_query = person

    if hitl_search_terms:
        raw_query = person + ' "' + hitl_search_terms + '"'

    url = _cfg["rss_template"].format(
        query=build_query(raw_query),
        hl=_cfg["hl"],
        gl=_cfg["gl"],
        lang=_cfg["lang"],
    )
    d = feedparser.parse(url)
    return list(d.get("entries", []))[:use_limit]
