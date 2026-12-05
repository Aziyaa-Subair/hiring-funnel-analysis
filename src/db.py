"""Run the .sql files in sql/ against data/hiring.db and return pandas DataFrames."""
import sqlite3

import pandas as pd

from src.config import DB_PATH, RAW_DIR, SQL_DIR


def ensure_db():
    """Build hiring.db from the CSVs in data/raw if it doesn't exist yet.

    The .db file is gitignored, so a fresh clone (or Streamlit Cloud) rebuilds it here.
    """
    if DB_PATH.exists():
        return
    with sqlite3.connect(DB_PATH) as conn:
        for table in ("candidates", "stage_events"):
            pd.read_csv(RAW_DIR / f"{table}.csv").to_sql(table, conn, index=False)


def query(sql, params=None):
    """Run a SQL string and return the result as a DataFrame."""
    ensure_db()
    with sqlite3.connect(DB_PATH) as conn:
        return pd.read_sql_query(sql, conn, params=params)


def run_sql_file(name):
    """Run sql/<name> (e.g. '01_funnel_overall.sql')."""
    return query((SQL_DIR / name).read_text(encoding="utf-8"))
