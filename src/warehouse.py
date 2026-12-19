"""Load the CSV files into DuckDB and run the SQL models."""
from pathlib import Path

import duckdb

from src.generate_data import DATA_DIR, generate

SQL_DIR = Path(__file__).resolve().parents[1] / "sql"
TABLES = ("customers", "subscription_months", "onboarding_experiment")


def connect(data_dir=DATA_DIR):
    data_dir = Path(data_dir)
    if not all((data_dir / f"{t}.csv").exists() for t in TABLES):
        generate(data_dir)
    con = duckdb.connect()
    for table in TABLES:
        path = (data_dir / f"{table}.csv").as_posix().replace("'", "''")
        con.execute(f"CREATE TABLE {table} AS SELECT * FROM read_csv('{path}')")
    return con


def run_model(con, name):
    """Run sql/<name>.sql and return a DataFrame."""
    return con.execute((SQL_DIR / f"{name}.sql").read_text(encoding="utf-8")).df()
