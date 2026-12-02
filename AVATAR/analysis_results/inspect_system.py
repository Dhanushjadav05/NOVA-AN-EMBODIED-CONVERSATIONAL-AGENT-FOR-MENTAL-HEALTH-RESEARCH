import sqlite3
import json
from pathlib import Path

def inspect_db():
    db_path = Path("backend/data/avatar.db")
    if not db_path.exists():
        print("avatar.db not found")
        return
    conn = sqlite3.connect(str(db_path))
    cursor = conn.cursor()
    cursor.execute("SELECT name FROM sqlite_master WHERE type='table'")
    tables = cursor.fetchall()
    print("Tables:", tables)
    for (tbl,) in tables:
        cursor.execute(f"SELECT COUNT(*) FROM {tbl}")
        count = cursor.fetchone()[0]
        print(f"Table {tbl}: {count} records")
        cursor.execute(f"PRAGMA table_info({tbl})")
        cols = [c[1] for c in cursor.fetchall()]
        print(f"  Columns: {cols}")
        if count > 0:
            cursor.execute(f"SELECT * FROM {tbl} LIMIT 3")
            rows = cursor.fetchall()
            for r in rows:
                print("  Sample row:", r[:6])
    conn.close()

if __name__ == "__main__":
    inspect_db()
