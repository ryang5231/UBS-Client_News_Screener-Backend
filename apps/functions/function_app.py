import azure.functions as func
import logging
import os
import sys
import requests
from dotenv import load_dotenv

# --- Locate the project root and ensure it's in sys.path ---
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))  # /apps/functions
APPS_DIR = os.path.dirname(CURRENT_DIR)  # /apps
PROJECT_ROOT = os.path.dirname(APPS_DIR)  # /fyp-ubs-backend

if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# --- Load environment variables ---
dotenv_path = os.path.join(PROJECT_ROOT, ".env")
if os.path.exists(dotenv_path):
    load_dotenv(dotenv_path)

# --- Now we can import project modules ---
from apps.common.paths import ensure_apps_in_path  # noqa: E402

ensure_apps_in_path()

from apps.orchestrator.mcp_storage import StorageMCP  # noqa: E402

# --- Azure Function app ---
app = func.FunctionApp()


@app.timer_trigger(
    schedule="0 */1 * * * *",
    arg_name="myTimer",
    run_on_startup=False,
    use_monitor=False,
)
def NewsNotifier(myTimer: func.TimerRequest) -> None:
    """
    Timer-triggered Azure Function that connects to Cosmos DB,
    retrieves HNWI info, and calls the orchestrator for recent news.
    """
    if myTimer.past_due:
        logging.info("The timer is past due!")

    logging.info("🚀 FYP-19: Timer trigger executed")

    # --- Load configuration ---
    cosmos_url = str(os.getenv("COSMOS_ENDPOINT") or "")
    cosmos_key = str(os.getenv("COSMOS_KEY") or "")
    cosmos_db = str(os.getenv("COSMOSDB_NAME") or "")
    orchestrator_url = str(os.getenv("ORCHESTRATOR_URL") or "")

    if not all([cosmos_url, cosmos_key, cosmos_db, orchestrator_url]):
        logging.error("❌ Missing environment variables.")
        return

    # --- Connect to Cosmos DB ---
    try:
        storage = StorageMCP(cosmos_url, cosmos_key, cosmos_db)
        hnwi_list = storage.get_all_hnwi_info()
        logging.info(f"✅ Connected to Cosmos DB. Found {len(hnwi_list)} HNWI entries.")
    except Exception as e:
        logging.error(f"❌ Error connecting to Cosmos DB: {e}")
        return

    # --- Query orchestrator for each HNWI ---
    headers = {"Content-Type": "application/json"}
    for hnwi in hnwi_list:
        name = hnwi.get("person") or "unknown"
        prompt = f"recent news on {name}"
        payload = {"text": prompt}

        try:
            logging.info(f"🟦 Querying orchestrator for {name}...")
            response = requests.post(
                f"{orchestrator_url}/chat", json=payload, headers=headers, timeout=30
            )

            if response.status_code == 200:
                result = response.json()
                logging.info(f"🟩 Orchestrator response for {name}: {result}")
            else:
                logging.warning(
                    f"⚠️ Orchestrator returned {response.status_code} for {name}"
                )

        except Exception as e:
            logging.error(f"❌ Error querying orchestrator for {name}: {e}")

    logging.info("✅ FYP-19 orchestrator integration test completed.")
