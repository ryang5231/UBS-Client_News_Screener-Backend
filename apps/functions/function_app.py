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


@app.timer_trigger(
    schedule="0 */1 * * * *",  # every 1 minute for testing
    # schedule="0 0 */5 * * *",  # every 5 hours
    arg_name="myTimer",
    run_on_startup=False,
    use_monitor=False,
)
def NewsNotifier(myTimer: func.TimerRequest) -> None:
    """Timer-triggered Azure Function to fetch and store HNWI news."""
    if myTimer.past_due:
        logging.info("⏰ Timer is past due!")

    logging.info("🚀 FYP-19: Timer trigger executed")

    # --- Load config ---
    cosmos_url: str = os.getenv("COSMOS_ENDPOINT") or ""
    cosmos_key: str = os.getenv("COSMOS_KEY") or ""
    cosmos_db: str = os.getenv("COSMOSDB_NAME") or ""
    orchestrator_url: str = os.getenv("ORCHESTRATOR_URL") or ""

    if not all([cosmos_url, cosmos_key, cosmos_db, orchestrator_url]):
        logging.error("❌ Missing required environment variables.")
        return

    # --- Connect to Cosmos DB ---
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

        for attempt in range(1, RETRY_LIMIT + 1):
            try:
                response = requests.post(
                    f"{orchestrator_url}/chat",
                    json=payload,
                    headers=headers,
                    timeout=60,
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
                    # Non-retryable (e.g., 400 or 404)
                    break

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

        result = response.json()
        text = result.get("text", "")
        meta = result.get("meta", {})

        # --- Parse article links ---
        new_articles: list[dict[str, Any]] = []
        if "docs" in meta and isinstance(meta["docs"], list):
            for doc in meta["docs"]:
                if isinstance(doc, dict) and "url" in doc:
                    new_articles.append(
                        {
                            "title": doc.get("title", ""),
                            "url": doc["url"],
                            "summary": doc.get("summary", text[:500]),
                            "person": name,
                            "source": "orchestrator",
                            "publish_date": datetime.utcnow().isoformat(),
                            "retrieved_at": datetime.utcnow().isoformat(),
                        }
                    )
        else:
            # fallback: detect URLs from text if docs missing
            for word in text.split():
                if word.startswith("http"):
                    new_articles.append(
                        {
                            "title": "",
                            "url": word.strip(),
                            "summary": text[:500],
                            "person": name,
                            "source": "orchestrator",
                            "publish_date": datetime.utcnow().isoformat(),
                            "retrieved_at": datetime.utcnow().isoformat(),
                        }
                    )

        if not new_articles:
            logging.info(f"ℹ️ No new articles detected for {name}.")
        else:
            try:
                before_count: int = getattr(storage, "count_items", lambda _: 0)(
                    "articles"
                )
                storage.save_to_container(
                    new_articles, "articles", check_duplicate=True
                )
                after_count: int = getattr(storage, "count_items", lambda _: 0)(
                    "articles"
                )

                saved_count = max(0, after_count - before_count)
                if saved_count > 0:
                    logging.info(
                        f"✅ Saved {saved_count} new articles for {name} (duplicates auto-skipped)."
                    )
                else:
                    logging.info(
                        f"ℹ️ No new articles detected for {name} (all were duplicates)."
                    )
            except Exception as e:
                logging.error(f"❌ Failed saving articles for {name}: {e}")

        # --- Gentle pacing to avoid rate limiting ---
        time.sleep(INTERVAL_DELAY)

    logging.info("✅ FYP-19: News retrieval + Cosmos update completed successfully.")
