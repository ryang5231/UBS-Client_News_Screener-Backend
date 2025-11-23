import azure.functions as func
import logging
import os
import sys
import requests
import time
from datetime import datetime
from dotenv import load_dotenv
from typing import Any

# --- Locate project root and ensure imports ---
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))  # /apps/functions
APPS_DIR = os.path.dirname(CURRENT_DIR)  # /apps
PROJECT_ROOT = os.path.dirname(APPS_DIR)  # /fyp-ubs-backend
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# --- Load environment variables ---
dotenv_path = os.path.join(PROJECT_ROOT, ".env")
if os.path.exists(dotenv_path):
    load_dotenv(dotenv_path)

# --- Import project modules ---
from apps.common.paths import ensure_apps_in_path  # noqa: E402

ensure_apps_in_path()
from apps.orchestrator.mcp_storage import StorageMCP  # noqa: E402

# --- Azure Function app ---
app = func.FunctionApp()


@app.route(route="health-check", methods=["GET"], auth_level=func.AuthLevel.ANONYMOUS)
def health_check(req: func.HttpRequest) -> func.HttpResponse:
    """Health check endpoint for Azure Load Balancer.
    Returns 200 OK if the function app is healthy.
    """
    logging.info("💚 Health check endpoint called")

    try:
        # Basic health check - verify environment variables are set
        required_vars = [
            "COSMOS_ENDPOINT",
            "COSMOS_KEY",
            "COSMOSDB_NAME",
            "ORCHESTRATOR_URL",
        ]
        missing_vars = [var for var in required_vars if not os.getenv(var)]

        if missing_vars:
            logging.warning(
                f"⚠️ Health check: Missing environment variables: {missing_vars}"
            )
            return func.HttpResponse(
                body=f"Unhealthy: Missing environment variables: {', '.join(missing_vars)}",
                status_code=503,
                mimetype="text/plain",
            )

        # All checks passed
        return func.HttpResponse(body="Healthy", status_code=200, mimetype="text/plain")
    except Exception as e:
        logging.error(f"❌ Health check failed: {e}")
        return func.HttpResponse(
            body=f"Unhealthy: {str(e)}", status_code=503, mimetype="text/plain"
        )


@app.timer_trigger(
    # schedule="0 */1 * * * *",  # every 1 minute for testing
    schedule="0 0 */5 * * *",  # every 5 hours
    arg_name="myTimer",
    run_on_startup=False,
    use_monitor=False,
)
def NewsNotifier(myTimer: func.TimerRequest) -> None:
    """Timer-triggered Azure Function that periodically queries the orchestrator
    for updates on each HNWI. If new articles are detected, it triggers UI notifications.
    """
    if myTimer.past_due:
        logging.info("⏰ Timer is past due!")

    logging.info("🚀 FYP-19: Timer trigger executed")

    # --- Load config ---
    cosmos_url: str = os.getenv("COSMOS_ENDPOINT") or ""
    cosmos_key: str = os.getenv("COSMOS_KEY") or ""
    cosmos_db: str = os.getenv("COSMOSDB_NAME") or ""
    orchestrator_url: str = os.getenv("ORCHESTRATOR_URL") or ""
    notify_url: str = os.getenv("NOTIFY_URL", f"{orchestrator_url}/notify")

    if not all([cosmos_url, cosmos_key, cosmos_db, orchestrator_url]):
        logging.error("❌ Missing required environment variables.")
        return

    # --- Connect to Cosmos DB (only to get HNWI list) ---
    try:
        storage: StorageMCP = StorageMCP(cosmos_url, cosmos_key, cosmos_db)
        hnwi_list: list[dict[str, Any]] = storage.get_all_hnwi_info()
        logging.info(f"✅ Connected to Cosmos DB. Found {len(hnwi_list)} HNWI entries.")
    except Exception as e:
        logging.error(f"❌ Error connecting to Cosmos DB: {e}")
        return

    headers = {"Content-Type": "application/json"}
    RETRY_LIMIT = 3
    RETRY_DELAY = 5  # seconds between retries
    INTERVAL_DELAY = 2  # seconds between each HNWI to avoid rate limiting

    # --- Iterate over HNWI entries ---
    for hnwi in hnwi_list:
        name = hnwi.get("person", "").strip()
        if not name:
            continue

        logging.info(f"🟦 Querying orchestrator for {name}...")

        payload = {"text": f"recent news on {name}"}
        success = False
        response: requests.Response | None = None

        # --- Retry loop for orchestrator call ---
        for attempt in range(1, RETRY_LIMIT + 1):
            try:
                response = requests.post(
                    f"{orchestrator_url}/chat",
                    json=payload,
                    headers=headers,
                    timeout=360,
                )

                if response.status_code == 200:
                    success = True
                    break

                logging.warning(
                    f"⚠️ Attempt {attempt}/{RETRY_LIMIT} failed for {name}: "
                    f"status {response.status_code}"
                )

                if response.status_code in [429, 500, 503]:
                    logging.info(
                        f"⏳ Rate-limited or transient error for {name}, retrying..."
                    )
                    time.sleep(RETRY_DELAY)
                else:
                    break  # non-retryable errors

            except requests.Timeout:
                logging.warning(
                    f"⏱️ Timeout on attempt {attempt}/{RETRY_LIMIT} for {name}"
                )
                time.sleep(RETRY_DELAY)
            except requests.RequestException as e:
                logging.warning(
                    f"⚠️ Attempt {attempt}/{RETRY_LIMIT} failed for {name}: {e}"
                )
                time.sleep(RETRY_DELAY)

        if not success or response is None:
            logging.error(f"❌ All {RETRY_LIMIT} attempts failed for {name}")
            time.sleep(INTERVAL_DELAY)
            continue

        # --- Parse orchestrator response ---
        try:
            result = response.json()
        except Exception as e:
            logging.error(f"❌ Failed to decode JSON for {name}: {e}")
            time.sleep(INTERVAL_DELAY)
            continue

        text = result.get("text", "")
        meta = result.get("meta", {})

        # --- Log orchestrator output ---
        logging.info(f"🧾 Raw orchestrator response for {name}: {str(text)[:250]}...")

        # --- Detect new articles from orchestrator meta ---
        if meta.get("new_articles"):
            logging.info(
                f"🔔 New articles detected for {name}! Triggering backend notification..."
            )

            # Optional: notify orchestrator / frontend
            if notify_url:
                try:
                    notify_payload = {
                        "person": name,
                        "message": f"New articles available for {name}",
                        "timestamp": datetime.utcnow().isoformat(),
                    }
                    notify_resp = requests.post(
                        notify_url,
                        json=notify_payload,
                        headers=headers,
                        timeout=10,
                    )
                    if notify_resp.status_code == 200:
                        logging.info(f"✅ Notification successfully sent for {name}.")
                    else:
                        logging.warning(
                            f"⚠️ Failed to notify for {name}: status {notify_resp.status_code}"
                        )
                except Exception as e:
                    logging.error(f"❌ Error notifying backend for {name}: {e}")
                time.sleep(1)
            else:
                logging.info(f"🧪 [Test Mode] Would notify backend for {name}.")
        else:
            logging.info(f"ℹ️ No new articles for {name}.")

        # --- Gentle pacing to avoid rate limiting ---
        time.sleep(INTERVAL_DELAY)

    logging.info("✅ FYP-19: NewsNotifier cycle completed successfully.")
