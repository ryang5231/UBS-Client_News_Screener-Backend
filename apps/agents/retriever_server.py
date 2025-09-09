import json
import sys
from datetime import datetime, timedelta


# TODO: integrate your real scraper here.
# For example:
# from my_scraper import search_news
def _fake_search(entity: str, since_days: int, limit: int):
    now = datetime.utcnow()
    return [
        {
            "url": f"https://news.example.com/{entity.replace(' ','_').lower()}/{i}",
            "canonicalUrl": f"https://news.example.com/{entity.replace(' ','_').lower()}/{i}",
            "title": f"{entity} headline {i}",
            "text": f"Body text {i} about {entity}.",
            "publishedAt": (now - timedelta(days=i)).isoformat() + "Z",
            "entities": [entity],
            "sourceRank": 0.9 - 0.1 * i,
            "hash": f"fakehash{i}",
        }
        for i in range(min(limit, 5))
    ]


def search(params):
    entity = params.get("entity", "Unknown")
    since_days = int(params.get("since_days", 7))
    limit = int(params.get("limit", 20))
    # Replace this with: docs = search_news(entity, since_days, limit)
    docs = _fake_search(entity, since_days, limit)
    return {"result": docs}


DISPATCH = {"search": search}


def main():
    for line in sys.stdin:
        if not line.strip():
            continue
        try:
            msg = json.loads(line)
            m = msg.get("method")
            p = msg.get("params", {})
            fn = DISPATCH.get(m)
            if not fn:
                sys.stdout.write(json.dumps({"error": f"unknown method {m}"}) + "\n")
            else:
                sys.stdout.write(json.dumps(fn(p)) + "\n")
            sys.stdout.flush()
        except Exception as e:
            sys.stdout.write(json.dumps({"error": str(e)}) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
