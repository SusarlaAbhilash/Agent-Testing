from __future__ import annotations

import sys
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from astra import config


def main() -> None:
    source = config.OPTIONS_FILE
    if not source.exists() or source.stat().st_size == 0 or config.is_git_lfs_pointer(source):
        raise SystemExit(f"Options CSV missing or still an LFS pointer: {source}. Run git lfs pull first.")
    config.CACHE_ROOT.mkdir(parents=True, exist_ok=True)
    config.OPTIONS_PARQUET_DIR.mkdir(parents=True, exist_ok=True)
    existing = list(config.OPTIONS_PARQUET_DIR.rglob("*.parquet"))
    if existing:
        print(f"Parquet index already exists ({len(existing)} files); remove {config.OPTIONS_PARQUET_DIR} to rebuild.")
        return

    con = duckdb.connect(str(config.CACHE_ROOT / "astra_options.duckdb"))
    source_path = str(source).replace("'", "''")
    output_path = str(config.OPTIONS_PARQUET_DIR).replace("'", "''")
    print("Inspecting the options CSV schema...")
    columns = {row[0].lower(): row[0] for row in con.execute(
        f"DESCRIBE SELECT * FROM read_csv_auto('{source_path}', header=true)"
    ).fetchall()}
    required = {"instrument_key", "timestamp", "open", "high", "low", "close", "volume"}
    missing = required - set(columns)
    if missing:
        raise SystemExit(f"Options schema missing {sorted(missing)}; found {sorted(columns)}")

    timestamp_col = '"' + columns["timestamp"].replace('"', '""') + '"'
    print("Building date-partitioned Zstandard Parquet. This is a one-time local operation.")
    con.execute("SET TimeZone='Asia/Kolkata'")
    con.execute(f"""
        COPY (
            SELECT *, CAST(SUBSTR(CAST({timestamp_col} AS VARCHAR), 1, 10) AS DATE) AS trade_date
            FROM read_csv_auto('{source_path}', header=true, union_by_name=true)
        )
        TO '{output_path}'
        (FORMAT PARQUET, COMPRESSION ZSTD, PARTITION_BY (trade_date))
    """)
    count = con.execute(
        f"SELECT COUNT(*) FROM read_parquet('{output_path}/**/*.parquet', hive_partitioning=true)"
    ).fetchone()[0]
    print(f"Index complete: {count:,} candles in date partitions under {config.OPTIONS_PARQUET_DIR}")
    con.close()


if __name__ == "__main__":
    main()
