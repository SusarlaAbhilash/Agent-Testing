from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from astra import config


def build_partitioned_index(source: Path, output_dir: Path) -> tuple[int, int]:
    """Convert the source options CSV into date-partitioned Zstandard Parquet."""
    source, output_dir = Path(source), Path(output_dir)
    if not source.exists() or source.stat().st_size == 0 or config.is_git_lfs_pointer(source):
        raise SystemExit(f"Options CSV missing or still an LFS pointer: {source}. Run git lfs pull first.")
    output_dir.mkdir(parents=True, exist_ok=True)
    if list(output_dir.rglob("*.parquet")):
        raise SystemExit(f"Parquet files already exist under {output_dir}; remove them before rebuilding.")
    con = duckdb.connect()
    source_path = str(source).replace("'", "''")
    target_path = str(output_dir).replace("'", "''")
    columns = {row[0].lower(): row[0] for row in con.execute(
        f"DESCRIBE SELECT * FROM read_csv_auto('{source_path}', header=true)"
    ).fetchall()}
    required = {"instrument_key", "timestamp", "open", "high", "low", "close", "volume"}
    missing = required - set(columns)
    if missing:
        con.close()
        raise SystemExit(f"Options schema missing {sorted(missing)}; found {sorted(columns)}")
    timestamp = '"' + columns["timestamp"].replace('"', '""') + '"'
    con.execute("SET TimeZone='Asia/Kolkata'")
    con.execute(f"""
        COPY (
            SELECT *, CAST(SUBSTR(CAST({timestamp} AS VARCHAR), 1, 10) AS DATE) AS trade_date
            FROM read_csv_auto('{source_path}', header=true, union_by_name=true)
        )
        TO '{target_path}'
        (FORMAT PARQUET, COMPRESSION ZSTD, PARTITION_BY (trade_date))
    """)
    count = con.execute(
        f"SELECT COUNT(*) FROM read_parquet('{target_path}/**/*.parquet', hive_partitioning=true)"
    ).fetchone()[0]
    con.close()
    partitions = len(list(output_dir.glob("trade_date=*")))
    source_stat = source.stat()
    marker = output_dir / "_index_manifest.json"
    metadata = {
        "source_file": source.name,
        "source_size": source_stat.st_size,
        "source_mtime_ns": source_stat.st_mtime_ns,
        "rows": int(count),
        "partitions": int(partitions),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "format": "parquet",
        "partition_column": "trade_date",
        "compression": "zstd",
    }
    temporary_marker = marker.with_suffix(".tmp")
    temporary_marker.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    temporary_marker.replace(marker)
    return int(count), partitions


def main() -> None:
    count, partitions = build_partitioned_index(config.OPTIONS_FILE, config.OPTIONS_PARQUET_DIR)
    print(f"Index complete: {count:,} option candles in {partitions} date partitions under {config.OPTIONS_PARQUET_DIR}")


if __name__ == "__main__":
    main()
