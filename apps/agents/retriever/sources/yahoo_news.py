"""
Yahoo News RSS backend (UNRELIABLE).

Note: As of 2025, Yahoo RSS feeds often return 0 entries even for common queries.
Kept here for completeness and comparison, but not recommended as a primary source.
"""

# import re

# import feedparser

# from apps.config_loader import get_yahoo_news_cfg

# _cfg = get_yahoo_news_cfg()

# # def build_query(person: str) -> str:
# #     q = re.sub(r"\s+", "+", person.strip())
# #     return f'"{q}"'


# def build_query(person: str) -> str:
#     q = re.sub(r"\s+", "+", person.strip())
#     return q


# def query_person_feed(person: str, limit: int | None = None):
#     use_limit = int(limit) if limit is not None else _cfg["default_limit"]

#     url = _cfg["rss_template"].format(query=build_query(person))
#     print(f"[DEBUG] Yahoo RSS URL = {url}")  # <--- add this
#     d = feedparser.parse(url)
#     print(
#         f"[DEBUG] Feed status = {getattr(d, 'status', 'n/a')}, entries = {len(d.entries)}"
#     )
#     return list(d.get("entries", []))[:use_limit]
