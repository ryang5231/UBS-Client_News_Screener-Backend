# apps/retriever/config.py
import os

from dotenv import load_dotenv

load_dotenv()

ALPHA_VANTAGE_KEY = os.getenv("ALPHA_VANTAGE_KEY")

USER_AGENT = os.getenv(
    "INGEST_USER_AGENT",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36",
)
DEFAULT_DELAY_S = float(os.getenv("INGEST_DEFAULT_DELAY_S", "1.0"))
REQUEST_TIMEOUT_S = int(os.getenv("INGEST_REQUEST_TIMEOUT_S", "15"))
MAX_PER_PERSON = int(os.getenv("INGEST_MAX_PER_PERSON", "30"))
LANG = os.getenv("INGEST_LANG", "en")
HL = os.getenv("INGEST_HL", "en-US")
GL = os.getenv("INGEST_GL", "US")

GOOGLE_NEWS_RSS = (
    "https://news.google.com/rss/search?q={query}&hl={hl}&gl={gl}&ceid={gl}:{lang}"
)

# # Yahoo News RSS template
# YAHOO_NEWS_RSS = os.getenv(
#     "INGEST_YAHOO_NEWS_RSS",
#     "https://news.search.yahoo.com/rss?p={query}&ei=UTF-8",
# )
