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
    output = config.OPTIONS_PARQUET_DIR / "options.parquet"
    if output.exists():
        print("Parquet index already exists; delete data/cache/options_parquet to rebuild.")
        return
    con = duckdb.connect(str(config.CACHE_ROOT / "astra_options.duckdb"))
    path = str(source).replace("'", "''")
    print("Inspecting options CSV schema...")
    columns = {r[0].lower(): r[0] for r in con.execute(
        f"DESCRIBE SELECT * FROM read_csv_auto('{path}', header=true)").fetchall()}
    required = {"instrument_key", "timestamp", "open", "high", "low", "close", "volume"}
    missing = required - set(columns)
    if missing: raise SystemExit(f"Options schema missing {sorted(missing)}; found {sorted(columns)}")
    print("Converting the large options CSV to compressed Parquet; this is a one-time local task.")
    con.execute("SET TimeZone='Asia/Kolkata'")
    target = str(output).replace("'", "''")
    con.execute(f"""COPY (SELECT *, CAST(SUBSTR(CAST({columns['timestamp']} AS VARCHAR),1,10) AS DATE) AS trade_date
        FROM read_csv_auto('{path}', header=true, union_by_name=true))
        TO '{target}' (FORMAT PARQUET, COMPRESSION ZSTD)""")
    count = con.execute(f"SELECT COUNT(*) FROM read_parquet('{target}')").fetchone()[0]
    print(f"Parquet index ready: {count:,} option candles at {output}")
    con.close()

if __name__ == "__main__":
    main()
