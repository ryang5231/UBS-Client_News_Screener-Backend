# apps/agents/retriever_server.py
import json
import sys
from datetime import datetime, timezone

import agents.retriever.config as ingest_config
from agents.retriever.fetch.fetch_financials import fetch_financials
from agents.retriever.run import normalize_people, run_ingestion


def retrieve_news(params):
    """
    Retrieve raw news articles or HNWI profiles for given people.
    """
    people = normalize_people(params.get("people", ""))
    source = params.get("source", "all")
    hitl_search_terms = params.get("hitl_search_terms", "")
    limit = params.get("limit", ingest_config.MAX_PER_PERSON)
    debug = params.get("debug", False)

    try:
        results = run_ingestion(
            people=people,
            per_person_limit=limit,
            delay_s=ingest_config.DEFAULT_DELAY_S,
            hitl_search_terms=hitl_search_terms,
            source=source,
            debug=debug,
            no_filter=params.get("no_filter", False),
        )
    except Exception as e:
        return {"error": f"retrieval failed: {e}"}

    return {
        "results": results,
        "source": source,
        "retrieved_at": datetime.now(timezone.utc).isoformat(),
    }


def fetch_financials_cmd(params):
    """
    Fetch financial data for a given stock symbol.
    Example params: { "symbol": "AAPL" }
    """
    symbol = params.get("symbol")
    if not symbol:
        return {"error": "Missing required parameter: symbol"}

    try:
        data = fetch_financials(symbol)  # call your Alpha Vantage logic
        if data is None:
            data = {}  # fallback to empty dict
    except Exception as e:
        return {"error": f"financial fetch failed: {str(e)}"}

    return {
        "results": [
            {
                "symbol": symbol,
                "data": data,
                "retrieved_at": datetime.now(timezone.utc).isoformat(),
            }
        ]
    }


DISPATCH = {
    "retrieve_news": retrieve_news,
    "fetch_financials": fetch_financials_cmd,
}


def main():
    print("[DEBUG] retriever_server started!", file=sys.stderr)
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
