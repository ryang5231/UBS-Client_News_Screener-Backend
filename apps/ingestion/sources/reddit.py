# apps/ingestion/sources/reddit.py
from __future__ import annotations

import os
import time
from typing import Dict, Iterable, List, Set

import praw
from dotenv import load_dotenv
from praw.models import Submission
from prawcore.exceptions import OAuthException, ResponseException

load_dotenv()


def _env(name: str) -> str:
    v = os.getenv(name, "").strip()
    if not v:
        raise RuntimeError(f"Missing env var: {name}")
    return v


def get_reddit_client() -> praw.Reddit:
    """Password grant for a script app."""
    reddit = praw.Reddit(
        client_id=_env("REDDIT_CLIENT_ID"),
        client_secret=_env("REDDIT_CLIENT_SECRET"),
        username=_env("REDDIT_USERNAME"),
        password=_env("REDDIT_PASSWORD"),
        user_agent=_env("REDDIT_USER_AGENT"),
        ratelimit_seconds=5,
    )
    # sanity check: raises quickly if bad creds
    try:
        _ = reddit.auth.scopes()
    except (ResponseException, OAuthException) as e:
        raise RuntimeError(f"Reddit auth failed: {e}") from e
    reddit.read_only = False
    return reddit


def _submission_to_record(sub: Submission, max_comments: int) -> Dict:
    """Normalize a Submission to a dict the pipeline understands."""
    # flatten comments (cap to avoid huge payloads)
    comments: List[str] = []
    try:
        sub.comments.replace_more(limit=0)
        for c in sub.comments.list()[: max_comments or 0]:
            comments.append(c.body or "")
    except Exception:
        # comments are best-effort; ignore failures
        pass

    return {
        "title": sub.title or "",
        "url": f"https://www.reddit.com{sub.permalink}",
        "content": sub.selftext or sub.url or "",
        "publish_date": time.strftime(
            "%Y-%m-%dT%H:%M:%SZ", time.gmtime(sub.created_utc)
        ),
        "source": "reddit",
        # "permalink": f"https://www.reddit.com{sub.permalink}",
        # "subreddit": str(sub.subreddit),
        # "score": int(sub.score or 0),
        # "upvote_ratio": float(getattr(sub, "upvote_ratio", 0.0) or 0.0),
        "num_comments": int(sub.num_comments or 0),
        # "author": str(sub.author) if sub.author else "",
        "comments": comments,
        # "id": sub.id,
    }


def _search_generators(
    reddit: praw.Reddit,
    query: str,
    mode: str,
    limit: int,
    time_filter: str,
) -> List[Iterable[Submission]]:
    """
    Return a list of PRAW generators based on mode.
    mode: 'new' | 'top' | 'both'
    time_filter for 'top': 'hour' | 'day' | 'week' | 'month' | 'year' | 'all'
    """
    subr = reddit.subreddit("all")
    gens: List[Iterable[Submission]] = []

    if mode in ("new", "both"):
        gens.append(subr.search(query, sort="new", limit=limit))
    if mode in ("top", "both"):
        gens.append(
            subr.search(query, sort="top", time_filter=time_filter, limit=limit)
        )

    return gens


def query_person_feed(
    person: str,
    limit: int = 20,
    mode: str = "both",  # 'new' | 'top' | 'both'
    time_filter: str = "month",  # for 'top': hour/day/week/month/year/all
    max_comments: int = 20,
    debug: bool = False,
) -> List[Dict]:
    """
    Search r/all for posts mentioning `person`. Pull latest (new) and/or top posts.
    For each post, include body (selftext) and up to `max_comments` flattened comments.

    Returns list of dicts with:
        title, url, content, publish_date, source='reddit',
        permalink, subreddit, score, upvote_ratio, num_comments, author, comments[], id
    """
    reddit = get_reddit_client()
    q = person.strip()
    if debug:
        print(
            f"[reddit] query='{q}', mode={mode}, time_filter={time_filter}, limit={limit}"
        )

    out: List[Dict] = []
    seen_ids: Set[str] = set()

    for gen in _search_generators(reddit, q, mode, limit, time_filter):
        for sub in gen:
            if not isinstance(sub, Submission):
                continue
            if sub.id in seen_ids:
                continue
            seen_ids.add(sub.id)

            rec = _submission_to_record(sub, max_comments=max_comments)
            # print(rec)
            out.append(rec)

            if debug:
                print(
                    f"[reddit] kept: {rec['title'][:80]} "
                    f"(comments={rec['num_comments']})"
                )

    # newest first
    out.sort(key=lambda r: r["publish_date"], reverse=True)
    if debug:
        print(f"[reddit] total posts returned: {len(out)}")
    return out
