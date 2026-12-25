"""Persistent local memory, isolated by workspace."""
import sqlite3
import time
from pathlib import Path

class Memory:
    def __init__(self, path):
        self.path = Path(path).expanduser()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS memory (
                workspace TEXT NOT NULL, key TEXT NOT NULL, value TEXT NOT NULL,
                updated REAL NOT NULL, PRIMARY KEY(workspace,key))""")

    def connect(self):
        return sqlite3.connect(self.path, timeout=5)

    def put(self, workspace, key, value):
        if not workspace or not key or len(workspace)>128 or len(key)>256 or len(value)>16384:
            raise ValueError("Invalid memory record")
        with self.connect() as db:
            db.execute("""INSERT INTO memory VALUES (?,?,?,?)
                ON CONFLICT(workspace,key) DO UPDATE SET
                value=excluded.value, updated=excluded.updated""",
                (workspace,key,value,time.time()))

    def search(self, workspace, query="", limit=10):
        if not 1 <= limit <= 50 or len(query)>256:
            raise ValueError("Invalid search")
        with self.connect() as db:
            rows=db.execute("""SELECT key,value,updated FROM memory
                WHERE workspace=? AND (instr(lower(key),lower(?))>0
                OR instr(lower(value),lower(?))>0)
                ORDER BY updated DESC LIMIT ?""",
                (workspace,query,query,limit)).fetchall()
        return [{"key":k,"value":v,"updated":t} for k,v,t in rows]

    def delete(self, workspace, key):
        with self.connect() as db:
            return db.execute("DELETE FROM memory WHERE workspace=? AND key=?",
                (workspace,key)).rowcount > 0
