# import hashlib
# import os
# import sqlite3

# SCHEMA = """
# CREATE TABLE IF NOT EXISTS articles (
#   id INTEGER PRIMARY KEY AUTOINCREMENT,
#   person TEXT,
#   title TEXT,
#   publish_date TEXT,
#   url TEXT,
#   source TEXT,
#   content TEXT,
#   url_hash TEXT UNIQUE
# );
# CREATE INDEX IF NOT EXISTS idx_person ON articles(person);
# CREATE INDEX IF NOT EXISTS idx_publish_date ON articles(publish_date);
# """


# def sha1(s: str) -> str:
#     return hashlib.sha1(s.encode("utf-8")).hexdigest()


# class SQLiteSink:
#     def __init__(self, path: str):
#         os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
#         self.conn = sqlite3.connect(path)
#         self.conn.executescript(SCHEMA)
#         self.conn.commit()

#     def upsert(self, rec: dict):
#         h = sha1(f"{rec.get('person', '')}|{rec.get('url', '')}")
#         self.conn.execute(
#             """INSERT OR IGNORE INTO articles
#                (person,title,publish_date,url,source,content,url_hash)
#                VALUES (?,?,?,?,?,?,?)""",
#             (
#                 rec.get("person", ""),
#                 rec.get("title", ""),
#                 rec.get("publish_date", ""),
#                 rec.get("url", ""),
#                 rec.get("source", ""),
#                 rec.get("content", ""),
#                 h,
#             ),
#         )
#         self.conn.commit()
