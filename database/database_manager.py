"""SQLite persistence for the trading journal, backtest runs and training runs (stdlib only)."""
from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Optional

import pandas as pd

from config import DB_PATH

SCHEMA = """
CREATE TABLE IF NOT EXISTS journal (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT, source TEXT NOT NULL, agent TEXT NOT NULL, symbol TEXT NOT NULL,
    entry_date TEXT, exit_date TEXT, qty REAL, entry_price REAL, exit_price REAL,
    pnl REAL, return_pct REAL, bars_held INTEGER, exit_reason TEXT, logged_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS orders (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT, source TEXT NOT NULL, agent TEXT NOT NULL, symbol TEXT NOT NULL,
    date TEXT, side TEXT, qty REAL, price REAL, notional REAL, commission REAL, slippage_cost REAL,
    reason TEXT, logged_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY, kind TEXT NOT NULL, agent TEXT, symbol TEXT, period TEXT,
    metrics_json TEXT, params_json TEXT, created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_journal_agent ON journal(agent, symbol);
"""


class DatabaseManager:
    def __init__(self, path: Path | str = DB_PATH):
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._mem = sqlite3.connect(":memory:") if self.path == ":memory:" else None
        with self._conn() as c:
            c.executescript(SCHEMA)

    @contextmanager
    def _conn(self):
        conn = self._mem or sqlite3.connect(self.path)
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            if self._mem is None:
                conn.close()

    # -- writes -------------------------------------------------------------
    def log_trades(self, trades: pd.DataFrame, agent: str, symbol: str, source: str = "backtest",
                   run_id: Optional[str] = None) -> int:
        if trades is None or trades.empty:
            return 0
        now = datetime.now().isoformat(timespec="seconds")
        rows = [(run_id, source, agent, symbol, str(r.entry_date), str(r.exit_date), float(r.qty), float(r.entry_price),
                 float(r.exit_price), float(r.pnl), float(r.return_pct), int(r.bars_held), r.exit_reason, now)
                for r in trades.itertuples()]
        with self._conn() as c:
            c.executemany("INSERT INTO journal (run_id,source,agent,symbol,entry_date,exit_date,qty,entry_price,exit_price,"
                          "pnl,return_pct,bars_held,exit_reason,logged_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)", rows)
        return len(rows)

    def log_orders(self, fills: pd.DataFrame, agent: str, symbol: str, source: str = "backtest",
                   run_id: Optional[str] = None) -> int:
        if fills is None or fills.empty:
            return 0
        now = datetime.now().isoformat(timespec="seconds")
        rows = [(run_id, source, agent, symbol, str(r.date), r.side, float(r.qty), float(r.price), float(r.notional),
                 float(r.commission), float(r.slippage_cost), r.reason, now) for r in fills.itertuples()]
        with self._conn() as c:
            c.executemany("INSERT INTO orders (run_id,source,agent,symbol,date,side,qty,price,notional,commission,"
                          "slippage_cost,reason,logged_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)", rows)
        return len(rows)

    def save_run(self, run_id: str, kind: str, agent: Optional[str], symbol: Optional[str], period: str,
                 metrics: dict, params: Optional[dict] = None) -> None:
        def clean(d):
            return {k: (None if isinstance(v, float) and (v != v or v in (float("inf"), float("-inf"))) else v)
                    for k, v in (d or {}).items()}
        with self._conn() as c:
            c.execute("INSERT OR REPLACE INTO runs VALUES (?,?,?,?,?,?,?,?)",
                      (run_id, kind, agent, symbol, period, json.dumps(clean(metrics), default=str),
                       json.dumps(params or {}, default=str), datetime.now().isoformat(timespec="seconds")))

    # -- reads --------------------------------------------------------------
    def journal(self, agent: Optional[str] = None, symbol: Optional[str] = None, source: Optional[str] = None) -> pd.DataFrame:
        q, args = "SELECT * FROM journal WHERE 1=1", []
        for col, val in (("agent", agent), ("symbol", symbol), ("source", source)):
            if val:
                q += f" AND {col}=?"; args.append(val)
        with self._conn() as c:
            return pd.read_sql_query(q + " ORDER BY id", c, params=args)

    def orders(self, agent: Optional[str] = None, symbol: Optional[str] = None) -> pd.DataFrame:
        q, args = "SELECT * FROM orders WHERE 1=1", []
        for col, val in (("agent", agent), ("symbol", symbol)):
            if val:
                q += f" AND {col}=?"; args.append(val)
        with self._conn() as c:
            return pd.read_sql_query(q + " ORDER BY id", c, params=args)

    def runs(self, kind: Optional[str] = None) -> pd.DataFrame:
        with self._conn() as c:
            q = "SELECT * FROM runs" + (" WHERE kind=?" if kind else "") + " ORDER BY created_at"
            return pd.read_sql_query(q, c, params=[kind] if kind else [])

    def clear_journal(self, source: Optional[str] = None) -> None:
        with self._conn() as c:
            if source:
                c.execute("DELETE FROM journal WHERE source=?", (source,)); c.execute("DELETE FROM orders WHERE source=?", (source,))
            else:
                c.execute("DELETE FROM journal"); c.execute("DELETE FROM orders")

    # -- exports ------------------------------------------------------------
    @staticmethod
    def to_csv_bytes(df: pd.DataFrame) -> bytes:
        return df.to_csv(index=False).encode("utf-8")

    @staticmethod
    def to_excel_bytes(df: pd.DataFrame, sheet: str = "Journal") -> bytes:
        import io
        buf = io.BytesIO()
        with pd.ExcelWriter(buf, engine="openpyxl") as xw:
            df.to_excel(xw, index=False, sheet_name=sheet[:31])
        return buf.getvalue()
