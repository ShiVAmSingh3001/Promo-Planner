"""Persistence helper for loading generated datasets into pandas and SQLite."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Dict

import pandas as pd


GENERATED_TABLES = [
    "products",
    "stores",
    "holidays",
    "sales_weekly",
    "shipments",
    "events_history",
    "planner_forecast",
]


def save_tables_to_csv_and_sqlite(
    tables: Dict[str, pd.DataFrame],
    output_dir: str | Path,
    sqlite_path: str | Path,
) -> None:
    """Write observable tables to CSV files and a SQLite database."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    db_file = Path(sqlite_path)
    db_file.parent.mkdir(parents=True, exist_ok=True)

    for name, df in tables.items():
        df.to_csv(out / f"{name}.csv", index=False)

    with sqlite3.connect(db_file) as conn:
        for name, df in tables.items():
            df.to_sql(name, conn, if_exists="replace", index=False)
        # Helpful read-only query indexes
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_sales_ret_sku_week "
            "ON sales_weekly (retailer, sku, week)"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_sales_store_week "
            "ON sales_weekly (store, week)"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_events_ret_week "
            "ON events_history (retailer, week)"
        )
        conn.commit()


def load_table(name: str, output_dir: str | Path = "data/generated") -> pd.DataFrame:
    """Load one observable table from CSV."""
    path = Path(output_dir) / f"{name}.csv"
    if not path.exists():
        raise FileNotFoundError(f"Generated table not found: {path}")
    return pd.read_csv(path)


def query_sqlite(sql: str, sqlite_path: str | Path = "data/generated/promo_planner.db") -> pd.DataFrame:
    """Run a read-only SQL query against the generated SQLite database."""
    db_file = Path(sqlite_path)
    if not db_file.exists():
        raise FileNotFoundError(f"SQLite database not found: {db_file}")
    uri = f"file:{db_file.resolve().as_posix()}?mode=ro"
    with sqlite3.connect(uri, uri=True) as conn:
        return pd.read_sql_query(sql, conn)
