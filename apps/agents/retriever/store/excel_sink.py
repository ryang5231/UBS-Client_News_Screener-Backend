import os
from typing import Dict, List
import logging
import pandas as pd

FIELDS = ["person", "title", "publish_date", "url", "source", "content", "comments"]

# -------------------------
# Logging
# -------------------------
logging.basicConfig(level=logging.INFO)
logging.getLogger("azure.core.pipeline.policies.http_logging_policy").setLevel(logging.WARNING)
logger = logging.getLogger(__name__)


def _sheet_name(s: str) -> str:
    # Excel sheet names: max 31 chars, no []:*?/\
    name = "".join(ch for ch in s if ch not in "[]:*?/\\")
    return (name or "Sheet")[:31]


def write_excel_by_person(path: str, rows: List[Dict]) -> None:
    if not rows:
        logger.warning("[Retriver-Excel-Sink] No rows to write - %s", path)
        return
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    df = pd.DataFrame(rows, columns=FIELDS)
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        for person, sub in df.groupby("person"):
            sub.sort_values("publish_date", ascending=False, inplace=True)
            sub.to_excel(writer, sheet_name=_sheet_name(person), index=False)
    logger.info("[Retriver-Excel-Sink] Wrote Excel with %d sheets -> %s", df['person'].nunique(), path)
