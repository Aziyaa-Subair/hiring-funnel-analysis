"""Run the .sql files in sql/ against data/hiring.db and return pandas DataFrames."""
import sqlite3

import pandas as pd

from src.config import DB_PATH, SQL_DIR


def query(sql, params=None):
    """Run a SQL string and return the result as a DataFrame."""
    with sqlite3.connect(DB_PATH) as conn:
        return pd.read_sql_query(sql, conn, params=params)


def run_sql_file(name):
    """Run sql/<name> (e.g. '01_funnel_overall.sql')."""
    return query((SQL_DIR / name).read_text(encoding="utf-8"))
