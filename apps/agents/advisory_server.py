import json
import re
import sys

KEYWORDS = {
    "ai": "AI",
    "chip": "Semiconductors",
    "gpu": "Semiconductors",
    "space": "Space",
    "satellite": "Space",
    "ev": "EVs",
    "battery": "EVs",
    "green": "Sustainability",
}


def extract_signals(params):
    summary = params.get("summary", {})
    text = " ".join(summary.get("bullets", [])).lower()
    tags = set()
    for k, label in KEYWORDS.items():
        if re.search(rf"\\b{k}\\w*\\b", text):
            tags.add(label)
    signals = [{"kind": "INTEREST", "tag": t, "confidence": 0.7} for t in sorted(tags)]
    return {"result": signals}


DISPATCH = {"extract_signals": extract_signals}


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
