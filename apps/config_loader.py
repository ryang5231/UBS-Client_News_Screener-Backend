from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict

import yaml  # pip install pyyaml

DEFAULT_CONFIG_PATHS = (
    # 1) explicit env var
    lambda: os.environ.get("APP_CONFIG_PATH"),
    # 2) repo root default (…/configs/google_news.yaml)
    lambda: str(Path(__file__).resolve().parents[2] / "configs" / "news_sources.yaml"),
)


@lru_cache(maxsize=1)
def load_config() -> Dict[str, Any]:
    for candidate in DEFAULT_CONFIG_PATHS:
        p = candidate()
        if not p:
            continue
        path = Path(p)
        if path.is_file():
            with path.open("r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
            return data
    # Fallback to empty if nothing found; callers should handle defaults
    return {}


def get_google_news_cfg() -> Dict[str, Any]:
    cfg = load_config().get("google_news", {})
    # sensible defaults if keys missing
    return {
        "rss_template": cfg.get(
            "rss_template",
            "https://news.google.com/rss/search?q={query}&hl={hl}&gl={gl}&ceid={gl}:{lang}",
        ),
        "hl": cfg.get("hl", "en"),
        "gl": cfg.get("gl", "US"),
        "lang": cfg.get("lang", "en"),
        "default_limit": int(cfg.get("default_limit", 30)),
    }


def get_yahoo_news_cfg() -> Dict[str, Any]:
    cfg = load_config().get("yahoo_news", {})
    # sensible defaults if keys missing
    return {
        "rss_template": cfg.get(
            "rss_template",
            "https://news.search.yahoo.com/rss?p={query}&ei=UTF-8",
        ),
        "default_limit": int(cfg.get("default_limit", 30)),
    }


def get_blog_sources_cfg() -> Dict[str, Any]:
    cfg = load_config().get("blog_sources", {})
    return {
        "feeds": cfg.get("feeds", []),
        "default_limit": int(cfg.get("default_limit", 30)),
    }
