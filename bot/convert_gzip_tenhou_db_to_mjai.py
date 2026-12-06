import gzip
import sqlite3
from pathlib import Path

import mjlog2json

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DB = ROOT / "db" / "10k_mjai.db"

db = sqlite3.connect(ROOT / "db" / "all_games_clean.db")
cursor = db.cursor()

cursor.execute("SELECT * FROM logs LIMIT 10000 OFFSET 100000")

# data = [mjlog2json.convert_xml_to_mjai(gzip.decompress(cursor.fetchone()[2]).decode("utf-8"))]

data = [mjlog2json.convert_xml_to_mjai(gzip.decompress(i[2]).decode("utf-8")) for i in cursor.fetchall()]

data2 = [gzip.compress(i.encode()) for i in data]

db2 = sqlite3.connect(OUTPUT_DB)
cursor2 = db2.cursor()

cursor2.execute("""
    CREATE TABLE IF NOT EXISTS logs (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        log_content BLOB NOT NULL
    )
""")

# Each item in data2 is one UTF-8 mjai JSON log, compressed independently.
cursor2.executemany(
    "INSERT INTO logs (log_content) VALUES (?)",
    ((compressed_log,) for compressed_log in data2),
)
db2.commit()

print(f"Inserted {len(data2)} gzipped mjai logs into {OUTPUT_DB}")

db2.close()
db.close()
