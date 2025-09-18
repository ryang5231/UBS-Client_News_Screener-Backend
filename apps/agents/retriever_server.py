# apps/agents/retriever_server.py

import json
import sys
from datetime import datetime

import apps.ingestion.config as ingest_config
from apps.ingestion.run import normalize_people, run_ingestion


def retrieve(params):
    """
    Retrieve raw news articles or HNWI profiles for given people.
    """
    people = normalize_people(params.get("people", ""))
    source = params.get("source", "google")  # google | bing | reddit | profile | all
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
    except Exception as e:
        return {"error": f"retrieval failed: {e}"}

    return {
        "results": results,
        "source": source,
        "retrieved_at": datetime.utcnow().isoformat() + "Z",
    }


DISPATCH = {
    "retrieve": retrieve,
}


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
