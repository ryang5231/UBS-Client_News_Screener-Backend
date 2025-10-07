# cosmos_routes.py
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
def get_recent_articles(person: str):
    articles = storage.get_recent_articles(person, recent_days=2, last_scrape_hours=24)
    if not articles:
        return {"message": f"No recent articles found for {person}"}
    return {"articles": articles}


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
