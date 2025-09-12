import json
import sys

# TODO: THIS SECTION IS MOCKED


def summarize(params):
    docs = params.get("docs", [])
    bullets, cits = [], []
    for d in docs[:5]:
        title = d.get("title", "(untitled)")
        bullets.append(f"{title}: key development summarized.")
        cits.append(
            {"title": title, "url": d.get("url"), "publishedAt": d.get("publishedAt")}
        )
    return {
        "result": {
            "bullets": bullets,
            "citations": cits,
            "contradictions": [],
            "confidence": 0.9,
        }
    }


DISPATCH = {"summarize": summarize}


def main():
    for line in sys.stdin:
        if not line.strip():
            continue
        try:
            msg = json.loads(line)
            fn = DISPATCH.get(msg.get("method"))
            if not fn:
                sys.stdout.write(json.dumps({"error": "unknown method"}) + "\n")
            else:
                sys.stdout.write(json.dumps(fn(msg.get("params", {}))) + "\n")
            sys.stdout.flush()
        except Exception as e:
            sys.stdout.write(json.dumps({"error": str(e)}) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
