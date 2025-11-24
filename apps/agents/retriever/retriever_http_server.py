import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Optional, Union
from datetime import datetime, timezone

# Keep your existing imports
import apps.agents.retriever.config as ingest_config
from apps.agents.retriever.fetch.fetch_financials import fetch_financials
from apps.agents.retriever.run import normalize_people, run_ingestion

# Initialize FastAPI
app = FastAPI(title="Retriever Agent", version="1.0")

# --- Data Models (Input Validation) ---
# These replace the manual `params.get()` calls.
# FastAPI validates inputs automatically.


class NewsRequest(BaseModel):
    people: Union[str, list[str]]
    source: str = "all"
    hitl_search_terms: Optional[str] = ""
    limit: int = Field(default=ingest_config.MAX_PER_PERSON, ge=1, le=20)
    debug: bool = False
    no_filter: bool = False
    since_days: int = 7  # Added based on your previous context


class FinancialRequest(BaseModel):
    symbol: str


# --- Endpoints ---


@app.post("/retrieve_news")
def api_retrieve_news(req: NewsRequest):
    """
    Retrieve raw news articles or HNWI profiles.
    """
    try:
        # Normalize input (logic ported from your original script)
        people_list = normalize_people(req.people)

        hitl_st = req.hitl_search_terms

        if not hitl_st:
            hitl_st = ""

        # Call existing logic
        results = run_ingestion(
            people=people_list,
            per_person_limit=req.limit,
            delay_s=ingest_config.DEFAULT_DELAY_S,
            hitl_search_terms=hitl_st,
            source=req.source,
            debug=req.debug,
            no_filter=req.no_filter,
            # Pass since_days if your run_ingestion supports it,
            # otherwise remove this line
            # since_days=req.since_days
        )

        return {
            "result": {  # Standardizing on "result" wrapper for MCP compatibility
                "results": results,
                "source": req.source,
                "retrieved_at": datetime.now(timezone.utc).isoformat(),
            }
        }

    except Exception as e:
        # This returns a proper 500 Error to the client
        raise HTTPException(status_code=500, detail=f"Retrieval failed: {str(e)}")


@app.post("/fetch_financials")
def api_fetch_financials(req: FinancialRequest):
    """
    Fetch financial data for a given stock symbol.
    """
    try:
        data = fetch_financials(req.symbol)
        if data is None:
            data = {}

        return {
            "result": {
                "results": [
                    {
                        "symbol": req.symbol,
                        "data": data,
                        "retrieved_at": datetime.now(timezone.utc).isoformat(),
                    }
                ]
            }
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Financial fetch failed: {str(e)}")


# --- Entry Point ---
# This allows you to run it via: python apps/agents/retriever_server.py
if __name__ == "__main__":
    # Use port 8001 (or any port you prefer)
    print("Starting Retriever Agent on Port 8001...")
    uvicorn.run(app, host="0.0.0.0", port=8001)
