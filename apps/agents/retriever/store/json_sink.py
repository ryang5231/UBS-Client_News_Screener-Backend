# import json
# import os
# from typing import Dict, List


# def write_json(path: str, rows: List[Dict]) -> None:
#     os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
#     with open(path, "w", encoding="utf-8") as f:
#         json.dump(rows, f, ensure_ascii=False, indent=2)
#     print(f"Wrote {len(rows)} JSON records -> {path}")


# def write_jsonl(path: str, rows: List[Dict]) -> None:
#     os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
#     with open(path, "w", encoding="utf-8") as f:
#         for r in rows:
#             f.write(json.dumps(r, ensure_ascii=False) + "\n")
#     print(f"Wrote {len(rows)} JSONL records -> {path}")
