import json
import sys
from datetime import datetime, timedelta

# TODO: THIS SECTION IS MOCKED
FAKE_NEWS = {
    "elon musk": [
        {
            "url": "https://news.example.com/elon/0",
            "canonicalUrl": "https://news.example.com/elon/0",
            "title": "Elon Musk announces satellite expansion",
            "text": "Expansion of satellite constellation with new funding.",
            "publishedAt": (datetime.utcnow() - timedelta(hours=6)).isoformat() + "Z",
            "entities": ["Elon Musk", "SpaceX"],
            "sourceRank": 0.92,
            "hash": "h0",
        },
        {
            "url": "https://news.example.com/elon/1",
            "canonicalUrl": "https://news.example.com/elon/1",
            "title": "xAI releases research note",
            "text": "xAI publishes findings on multimodal alignment.",
            "publishedAt": (datetime.utcnow() - timedelta(days=1)).isoformat() + "Z",
            "entities": ["Elon Musk", "xAI"],
            "sourceRank": 0.85,
            "hash": "h1",
        },
        {
            "url": "https://news.example.com/elon/2",
            "canonicalUrl": "https://news.example.com/elon/2",
            "title": "Tesla updates factory roadmap",
            "text": "Roadmap hints at next-gen battery pilots.",
            "publishedAt": (datetime.utcnow() - timedelta(days=3)).isoformat() + "Z",
            "entities": ["Elon Musk", "Tesla"],
            "sourceRank": 0.88,
            "hash": "h2",
        },
    ]
}

JH_NEWS = [
    {
        "url": "https://news.example.com/jensen/0",
        "canonicalUrl": "https://news.example.com/jensen/0",
        "title": "NVIDIA details Blackwell platform rollout",
        "text": "Huang outlines Blackwell shipping timeline and early customer adoption.",
        "publishedAt": (datetime.utcnow() - timedelta(hours=4)).isoformat() + "Z",
        "entities": ["Jensen Huang", "NVIDIA"],
        "sourceRank": 0.91,
        "hash": "jh0",
    },
    {
        "url": "https://news.example.com/jensen/1",
        "canonicalUrl": "https://news.example.com/jensen/1",
        "title": "Jensen Huang meets key foundry partners",
        "text": "Discussions focus on advanced packaging capacity and next-gen AI demand.",
        "publishedAt": (datetime.utcnow() - timedelta(days=1)).isoformat() + "Z",
        "entities": ["Jensen Huang", "NVIDIA", "TSMC"],
        "sourceRank": 0.86,
        "hash": "jh1",
    },
    {
        "url": "https://news.example.com/jensen/2",
        "canonicalUrl": "https://news.example.com/jensen/2",
        "title": "NVIDIA expands AI cloud partnerships",
        "text": "New collaborations to accelerate enterprise gen-AI workloads.",
        "publishedAt": (datetime.utcnow() - timedelta(days=2)).isoformat() + "Z",
        "entities": ["Jensen Huang", "NVIDIA", "AI"],
        "sourceRank": 0.84,
        "hash": "jh2",
    },
]

FAKE_NEWS.update(
    {
        "jensen huang": JH_NEWS,
        "jenson huang": JH_NEWS,
    }
)


def search(params):
    entity = (params.get("entity", "") or "").lower().strip()
    limit = int(params.get("limit", 5))
    docs = FAKE_NEWS.get(entity, [])
    return {"result": docs[:limit]}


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
