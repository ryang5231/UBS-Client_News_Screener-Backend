# import csv
# import os
# from typing import Dict, List

# FIELDS = ["person", "title", "publish_date", "url", "source", "content", "comments"]


# def write_csv(path: str, rows: List[Dict]) -> None:
#     if not rows:
#         print("No rows to write")
#         return
#     os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
#     with open(path, "w", encoding="utf-8", newline="") as f:
#         w = csv.DictWriter(f, fieldnames=FIELDS)
#         w.writeheader()
#         for r in rows:
#             w.writerow(r)
#     print(f"Wrote {len(rows)} rows -> {path}")
