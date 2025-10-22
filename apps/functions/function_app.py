import azure.functions as func
import logging
import sys
import os
from apps.orchestrator import app as orchestrator_app

# --- make both root and apps visible ---
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(CURRENT_DIR, "../.."))
APPS_DIR = os.path.join(ROOT_DIR, "apps")

for path in [ROOT_DIR, APPS_DIR]:
    if path not in sys.path:
        sys.path.insert(0, path)

# # optional: debug print paths
# print("🔍 sys.path =", sys.path)

app = func.FunctionApp()


@app.timer_trigger(
    schedule="0 */5 * * * *",
    arg_name="myTimer",
    run_on_startup=False,
    use_monitor=False,
)
def NewsNotifier(myTimer: func.TimerRequest) -> None:
    if myTimer.past_due:
        logging.info("The timer is past due!")

    logging.info("FYP-19 timer trigger executed ✅")
    logging.info(f"Orchestrator module imported: {orchestrator_app.__name__}")

    hnwi_list = ["Elon Musk", "Jensen Huang"]
    for name in hnwi_list:
        logging.info(f"Checking news for: {name}")
