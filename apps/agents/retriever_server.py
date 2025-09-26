# apps/agents/retriever_server.py
import json
import sys
from datetime import datetime, timezone
import logging
from agents.retriever import config as ingest_config
from agents.retriever.run import normalize_people, run_retriever

# -------------------------
# Logging
# -------------------------
# Change to level=logging.DEBUG to see debug statements
logging.basicConfig(level=logging.INFO)
logging.getLogger("azure.core.pipeline.policies.http_logging_policy").setLevel(logging.WARNING)
logger = logging.getLogger(__name__)



def retrieve(params):
    """
    Retrieve raw news articles or HNWI profiles for given people.
    """
    logger.debug("[Retriever] retrieve() called with params:%s", params)

    people = normalize_people(params.get("people", ""))
    source = params.get("source", "google")
    limit = params.get("limit", ingest_config.MAX_PER_PERSON)
    debug = params.get("debug", False)

    try:
        results = run_retriever(
            people=people,
            per_person_limit=limit,
            delay_s=ingest_config.DEFAULT_DELAY_S,
            source=source,
            debug=debug,
            no_filter=params.get("no_filter", False),
        )
        logger.debug("[Retriever] run_retriever results:%s", results)
    except Exception as e:
        logger.debug("[Retriever] retrieve() failed:%s", e, exc_info=True)
        return {"error": f"retrieval failed: {e}"}

    return {
        "results": results,
        "source": source,
        "retrieved_at": datetime.now(timezone.utc).isoformat() + "Z",
    }


DISPATCH = {
    "retrieve": retrieve,
}


def main():
    logger.debug("[Retriever] retriever_server started!")
    for line in sys.stdin:
        if not line.strip():
            continue
        logger.debug("[Retriever] retriever received line:%s", line)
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
