import csv
import os
from typing import Dict, List
import logging

FIELDS = ["person", "title", "publish_date", "url", "source", "content", "comments"]

# -------------------------
# Logging
# -------------------------
logging.basicConfig(level=logging.INFO)
logging.getLogger("azure.core.pipeline.policies.http_logging_policy").setLevel(logging.WARNING)
logger = logging.getLogger(__name__)

def write_csv(path: str, rows: List[Dict]) -> None:
    if not rows:
        logger.warning("[Retriver-CSV-Sink] %s : No rows to write", path)
        return
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    logger.info("[Retriver-CSV-Sink] Wrote {%d} rows -> %s", len(rows), path)
