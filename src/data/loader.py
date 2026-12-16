import duckdb
from pathlib import Path

HOUR = 3600000000

def open_avito_dataset(raw_dir: Path) -> duckdb.DuckDBPyConnection:
    raw_dir = raw_dir.resolve()

    connection = duckdb.connect(":memory:")
    connection.execute("SET enable_progress_bar = true")
    connection.execute("SET progress_bar_time = 2000")

    connection.read_parquet(
        str(raw_dir / "history.parquet")
    ).create_view("history")

    connection.read_parquet(
        str(raw_dir / "catalog.parquet")
    ).create_view("catalog")

    return connection


def get_cutoff(cfg, split):
    return int(cfg.dataset.cutoff_us + cfg.split[split].cutoff_hours * HOUR)
