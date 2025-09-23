# apps/agents/retriever_server.py
import json
import sys
from datetime import datetime, timezone

from agents.retriever import config as ingest_config
from agents.retriever.run import normalize_people, run_ingestion

# ROOT = Path(__file__).resolve().parents[2]  # Go up two levels
# if str(ROOT) not in sys.path:
#     sys.path.insert(0, str(ROOT))


def retrieve(params):
    """
    Retrieve raw news articles or HNWI profiles for given people.
    """
    # print("[DEBUG] retrieve() called with params:", params, file=sys.stderr)

    people = normalize_people(params.get("people", ""))
    source = params.get("source", "all")
    limit = params.get("limit", ingest_config.MAX_PER_PERSON)
    debug = params.get("debug", False)

    try:
        results = run_ingestion(
            people=people,
            per_person_limit=limit,
            delay_s=ingest_config.DEFAULT_DELAY_S,
            source=source,
            debug=debug,
            no_filter=params.get("no_filter", False),
        )
        # print("[DEBUG] run_ingestion results:", results, file=sys.stderr)
    except Exception as e:
        # print("[DEBUG] retrieval failed:", str(e), file=sys.stderr)
        return {"error": f"retrieval failed: {e}"}

    return {
        "results": results,
        "source": source,
        "retrieved_at": datetime.now(timezone.utc).isoformat(),
    }


DISPATCH = {
    "retrieve": retrieve,
}


def main():
    # print("[DEBUG] retriever_server started!", file=sys.stderr)
    for line in sys.stdin:
        if not line.strip():
            continue
        # print("[DEBUG] retriever received line:", line, file=sys.stderr)
        try:
            msg = json.loads(line)
            fn = DISPATCH.get(msg.get("method"))
            if not fn:
                sys.stdout.write(json.dumps({"error": "unknown method"}) + "\n")
            else:
                response = fn(msg.get("params", {}))
                sys.stdout.write(json.dumps(response) + "\n")
            sys.stdout.flush()
        except Exception as e:
            sys.stdout.write(json.dumps({"error": str(e)}) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
