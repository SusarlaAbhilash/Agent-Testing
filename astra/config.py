from __future__ import annotations
import os
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(os.getenv("ASTRA_DATA_DIR", str(REPOSITORY_ROOT / "historical_data" / "output_1m"))).expanduser()
CACHE_ROOT = Path(os.getenv("ASTRA_CACHE_DIR", str(REPOSITORY_ROOT / "data" / "cache"))).expanduser()
SPOT_FILE = DATA_ROOT / "NIFTY_spot_1m.csv"
OPTIONS_FILE = DATA_ROOT / "NIFTY_options_ATM10_1m.csv"
FUTURES_FILE = DATA_ROOT / "NIFTY_fut_1m.csv"
MANIFEST_FILE = DATA_ROOT / "contract_manifest 1 min.csv"
DAILY_MAPPING_FILE = DATA_ROOT / "daily_atm_mapping 1 min.csv"
OPTIONS_PARQUET_DIR = CACHE_ROOT / "options_parquet"
OPTIONS_PARQUET_GLOB = str(OPTIONS_PARQUET_DIR / "**" / "*.parquet")
OPTIONS_INDEX_MANIFEST = OPTIONS_PARQUET_DIR / "_index_manifest.json"
LIVE_ORDER_ROUTING_ENABLED = False

def is_git_lfs_pointer(path: Path) -> bool:
    """Detect Git LFS pointer content; valid pointers can be larger than 100 bytes."""
    try:
        with path.open("rb") as handle:
            first_line = handle.readline(256).strip()
        return first_line == b"version https://git-lfs.github.com/spec/v1"
    except OSError:
        return False
