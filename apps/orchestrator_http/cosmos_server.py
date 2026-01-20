# cosmos_routes.py
from typing import Optional
from fastapi import APIRouter, HTTPException
from apps.orchestrator.mcp_storage import StorageMCP
import os
from dotenv import load_dotenv

router = APIRouter(prefix="/db", tags=["CosmosDB"])

# --- Load .env ---
load_dotenv()

# --- Cosmos DB setup ---
cosmos_url = os.getenv("COSMOS_ENDPOINT", "")
cosmos_key = os.getenv("COSMOS_KEY", "")
cosmos_db_name = os.getenv("COSMOSDB_NAME", "")

storage = StorageMCP(cosmos_url, cosmos_key, cosmos_db_name)


# Existing endpoints
@router.get("/articles/{person}")
def get_recent_articles(
    person: str, skip: int = 0, limit: int = 10, search: Optional[str] = None
):
    """
    Get paginated articles for a specific person, with optional title filtering.

    - **person**: Name of the person to get articles for
    - **skip**: Number of items to skip (for pagination)
    - **limit**: Maximum number of items to return (default: 10, max: 100)
    - **search**: Optional string to filter articles by title (case-insensitive)
    """
    # Validate limit to prevent excessive data retrieval
    limit = max(1, min(100, limit))  # Ensure limit is between 1 and 100

    result = storage.get_all_articles(
        person=person, skip=skip, limit=limit, title_contains=search
    )

    return {
        "total": result["total"],
        "skip": result["skip"],
        "limit": result["limit"],
        "has_more": result["has_more"],
        "items": result["items"],
    }


@router.post("/{container}")
def save_item(container: str, item: dict):
    try:
        storage.save_to_container(item, container_name=container, check_duplicate=True)
        return {"status": "success", "message": f"Item saved to {container}"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# --- New endpoints ---


@router.get("/hnwi/all")
def get_all_hnwi():
    """
    Return all HNWI entries from Cosmos DB
    """
    try:
        all_hnwi = storage.get_all_hnwi_info()
        if not all_hnwi:
            return {"message": "No HNWI data found"}
        return {"hnwi": all_hnwi}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/hnwi/{person}")
def get_hnwi_info(person: str):
    info = storage.get_hnwi_info(person)
    if not info:
        raise HTTPException(status_code=404, detail=f"No HNWI info for {person}")
    return info


@router.get("/financials/all")
def get_all_financials_symbol():
    """
    Return financial data for a given symbol
    """
    try:
        data = storage.get_all_financials_symbol()
        if not data:
            raise HTTPException(status_code=404, detail="No financial data found")
        return {"financial_data": data}
    except Exception as e:
        print("[cosmos_server] Failed to get all financials: " + str(e))
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/financials/{symbol}")
def get_financial_data(symbol: str):
    """
    Return financial data for a given symbol
    """
    try:
        data = storage.get_financial_data(symbol)
        if not data:
            raise HTTPException(
                status_code=404, detail=f"No financial data for symbol {symbol}"
            )
        return {"financial_data": data}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/insights")
def get_all_insights():
    try:
        insights = storage.get_all_insights()
        if not insights:
            raise HTTPException(status_code=404, detail="No insights found")
        return {"insights": insights}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
