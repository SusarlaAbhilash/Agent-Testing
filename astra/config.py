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
LIVE_ORDER_ROUTING_ENABLED = False
