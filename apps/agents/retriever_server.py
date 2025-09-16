import json
import sys

# Mocked articles
ARTICLES = [
    {
        "id": "1",
        "title": "Tesla Stock Drops. Musk Now Has India to Worry About.",
        "url": "https://www.barrons.com/articles/tesla-stock-price-musk-india-sales-6fac6a8a",
        "content": "This copy is for your personal, non-commercial use only. Distribution and use of this material are governed by our Subscriber Agreement and by copyright law...",
        "author": "Elon Musk",
        "published_date": "2025-09-02T13:46:00Z",
        "language": "en",
        "tags": [],
        "is_processed": False,
        "created_at": "2025-09-02T14:00:00Z",
        "updated_at": "2025-09-15T14:39:50.312696Z",
    },
    {
        "id": "2",
        "title": "Opinion: Dr. Oz is saving the government more money than Elon Musk and ‘DOGE’ ever did",
        "url": "https://www.marketwatch.com/story/dr-oz-is-saving-the-government-more-money-than-elon-musk-and-doge-ever-did-385f9a59",
        "content": "Elon Musk’s leadership of the temporary “Department of Government Efficiency” dominated the beginning of President Donald Trump’s second term...",
        "author": "Elon Musk",
        "published_date": "2025-09-02T12:48:00Z",
        "language": "en",
        "summary": {
            "summary_text": "The article discusses Dr. Oz's role in government efficiency, comparing his impact to Elon Musk's during Trump's second term.",
            "model_type": "Helpful Summarizer",
            "is_relevant": True,
            "created_at": "2024-06-14T12:34:56.789Z",
            "business_area": "Politics/Opinion",
            "is_fact": False,
        },
        "tags": [],
        "is_processed": False,
        "created_at": "2025-09-02T13:00:00Z",
        "updated_at": "2025-09-15T14:40:53.422703Z",
    },
    {
        "id": "3",
        "title": "Elon Musk ‘broadens’ anti-immigrant agenda with a show of support for Japan protest",
        "url": "https://www.hindustantimes.com/world-news/elon-musk-broadens-anti-immigrant-agenda-with-a-show-of-support-for-japan-protest-101756786035766.html",
        "content": "Billionaire Elon Musk on Monday voiced his support for an anti-immigration demonstration in Japan...",
        "author": "Elon Musk",
        "published_date": "2025-09-02T04:58:17Z",
        "language": "en",
        "tags": [],
        "is_processed": False,
        "created_at": "2025-09-02T05:30:00Z",
        "updated_at": "2025-09-15T14:41:04.032224Z",
    },
]


def search(params):
    """
    Return all articles. Optional filtering by 'entity' is ignored.
    """
    # Always return all articles
    return {"result": ARTICLES}


DISPATCH = {"search": search}


def main():
    for line in sys.stdin:
        if not line.strip():
            continue
        try:
            msg = json.loads(line)
            method = msg.get("method")
            params = msg.get("params", {})
            fn = DISPATCH.get(method)
            if not fn:
                sys.stdout.write(
                    json.dumps({"error": f"unknown method {method}"}) + "\n"
                )
            else:
                sys.stdout.write(json.dumps(fn(params)) + "\n")
            sys.stdout.flush()
        except Exception as e:
            sys.stdout.write(json.dumps({"error": str(e)}) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
