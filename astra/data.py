from __future__ import annotations
from functools import lru_cache
from pathlib import Path
import duckdb
import pandas as pd
from . import config

class DataUnavailable(RuntimeError):
    pass

class DataCatalog:
    """Reads actual candles; the selector excludes manifest-only contracts with no rows."""
    def __init__(self):
        self._spot = self._futures = self._manifest = self._mapping = self._conn = None

    @staticmethod
    def _require(path: Path, label: str) -> None:
        if not path.exists():
            raise DataUnavailable(f"{label} not found: {path}. Check ASTRA_DATA_DIR and Git LFS checkout.")
        if path.suffix.lower() == ".csv" and (path.stat().st_size == 0 or config.is_git_lfs_pointer(path)):
            raise DataUnavailable(f"{label} is empty or is still a Git LFS pointer: {path}. Run git lfs pull.")

    @property
    def spot(self):
        if self._spot is None:
            self._require(config.SPOT_FILE, "NIFTY spot data")
            frame = pd.read_csv(config.SPOT_FILE)
            required = {"timestamp", "open", "high", "low", "close", "volume"}
            missing = required - set(frame.columns)
            if missing: raise DataUnavailable(f"Spot CSV is missing columns: {sorted(missing)}")
            frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True, errors="coerce")
            frame = frame.dropna(subset=["timestamp", "close"]).sort_values("timestamp")
            frame["trade_date"] = frame["timestamp"].dt.tz_convert("Asia/Kolkata").dt.strftime("%Y-%m-%d")
            self._spot = frame.reset_index(drop=True)
        return self._spot

    @property
    def futures(self):
        if self._futures is None:
            self._require(config.FUTURES_FILE, "NIFTY futures VWAP reference data")
            frame = pd.read_csv(config.FUTURES_FILE)
            required = {"timestamp", "close", "volume", "vwap_session", "expiry"}
            missing = required - set(frame.columns)
            if missing: raise DataUnavailable(f"Futures reference CSV is missing columns: {sorted(missing)}")
            frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True, errors="coerce")
            frame["expiry"] = pd.to_datetime(frame["expiry"], errors="coerce")
            frame = frame.dropna(subset=["timestamp", "expiry"]).copy()
            frame["trade_date"] = frame["timestamp"].dt.tz_convert("Asia/Kolkata").dt.strftime("%Y-%m-%d")
            for col in ("close", "volume", "vwap_session"): frame[col] = pd.to_numeric(frame[col], errors="coerce")
            self._futures = frame.sort_values(["timestamp", "expiry"]).drop_duplicates("timestamp").reset_index(drop=True)
        return self._futures

    @property
    def manifest(self):
        if self._manifest is None:
            self._require(config.MANIFEST_FILE, "Contract manifest")
            data = pd.read_csv(config.MANIFEST_FILE, dtype={"instrument_key": str, "option_type": str})
            required = {"instrument_key", "trading_symbol", "strike_price", "option_type", "expiry"}
            missing = required - set(data.columns)
            if missing: raise DataUnavailable(f"Contract manifest is missing columns: {sorted(missing)}")
            self._manifest = data.drop_duplicates("instrument_key").copy()
        return self._manifest

    @property
    def mapping(self):
        if self._mapping is None:
            self._require(config.DAILY_MAPPING_FILE, "Daily ATM mapping")
            self._mapping = pd.read_csv(config.DAILY_MAPPING_FILE, dtype={"trade_date": str})
        return self._mapping

    def dates(self):
        return sorted(self.spot["trade_date"].dropna().unique().tolist())

    def _db(self):
        self._require(config.OPTIONS_FILE, "NIFTY options data")
        if self._conn is None:
            self._conn = duckdb.connect(database=":memory:")
            self._conn.execute("SET TimeZone='Asia/Kolkata'")
            cached = list(config.OPTIONS_PARQUET_DIR.rglob("*.parquet")) if config.OPTIONS_PARQUET_DIR.exists() else []
            if cached:
                path = str(config.OPTIONS_PARQUET_DIR / "**" / "*.parquet").replace("'", "''")
                self._conn.execute(f"CREATE VIEW option_source AS SELECT * FROM read_parquet('{path}', hive_partitioning=true)")
            else:
                path = str(config.OPTIONS_FILE).replace("'", "''")
                self._conn.execute(f"CREATE VIEW option_source AS SELECT * FROM read_csv_auto('{path}', header=true, union_by_name=true)")
        return self._conn

    @staticmethod
    def _ident(name: str):
        return '"' + name.replace('"', '""') + '"'

    @lru_cache(maxsize=1)
    def _columns(self):
        rows = self._db().execute("DESCRIBE SELECT * FROM option_source").fetchall()
        existing = {str(row[0]).lower(): str(row[0]) for row in rows}
        aliases = {"instrument_key": ("instrument_key", "instrumentkey", "contract_key"),
                   "timestamp": ("timestamp", "datetime", "date_time", "ts"),
                   "open": ("open", "o"), "high": ("high", "h"), "low": ("low", "l"),
                   "close": ("close", "ltp", "c"), "volume": ("volume", "vol", "v"),
                   "oi": ("oi", "open_interest", "openinterest"), "trade_date": ("trade_date",)}
        result = {}
        for target, variants in aliases.items():
            for name in variants:
                if name in existing: result[target] = existing[name]; break
        missing = {"instrument_key", "timestamp", "open", "high", "low", "close", "volume"} - set(result)
        if missing: raise DataUnavailable(f"Options CSV schema missing {sorted(missing)}; found {sorted(existing)}")
        return result

    def available_contracts(self, trade_date: str, option_type: str | None = None):
        if trade_date not in self.dates(): return []
        cols = self._columns()
        key, ts = self._ident(cols["instrument_key"]), self._ident(cols["timestamp"])
        date_expr = self._ident(cols["trade_date"]) if "trade_date" in cols else f"SUBSTR(CAST({ts} AS VARCHAR),1,10)"
        sql = f"""SELECT CAST({key} AS VARCHAR) AS instrument_key, COUNT(*) AS candle_count,
                  MIN(CAST({ts} AS VARCHAR)) AS first_timestamp, MAX(CAST({ts} AS VARCHAR)) AS last_timestamp
                  FROM option_source WHERE CAST({date_expr} AS VARCHAR)=?
                  GROUP BY CAST({key} AS VARCHAR)"""
        actual = self._db().execute(sql, [trade_date]).fetchdf()
        if actual.empty: return []
        contracts = self.manifest.merge(actual, on="instrument_key", how="inner")
        if option_type: contracts = contracts[contracts["option_type"].str.upper() == option_type.upper()]
        output = []
        for row in contracts.sort_values(["strike_price", "option_type"]).to_dict("records"):
            output.append({"instrument_key": str(row["instrument_key"]), "trading_symbol": str(row["trading_symbol"]),
                "strike": float(row["strike_price"]), "option_type": str(row["option_type"]).upper(),
                "expiry": str(row["expiry"]), "lot_size": int(row["lot_size"]) if "lot_size" in row and pd.notna(row["lot_size"]) else None,
                "candle_count": int(row["candle_count"]), "first_timestamp": str(row["first_timestamp"]),
                "last_timestamp": str(row["last_timestamp"])})
        return output

    def spot_candles(self, trade_date: str):
        frame = self.spot[self.spot["trade_date"] == trade_date].copy()
        future = self.futures[self.futures["trade_date"] == trade_date][["timestamp", "close", "volume", "vwap_session"]].copy()
        if not future.empty:
            future = future.rename(columns={"close": "future_close", "volume": "future_volume", "vwap_session": "future_vwap"})
            frame = frame.merge(future, on="timestamp", how="left")
            basis = pd.to_numeric(frame["close"], errors="coerce") - pd.to_numeric(frame["future_close"], errors="coerce")
            frame["vwap_proxy"] = pd.to_numeric(frame["future_vwap"], errors="coerce") + basis
            frame.loc[pd.to_numeric(frame["future_volume"], errors="coerce").fillna(0) <= 0, "vwap_proxy"] = float("nan")
            frame["vwap_proxy"] = frame["vwap_proxy"].ffill()
        else:
            frame["vwap_proxy"] = float("nan")
        frame["timestamp"] = frame["timestamp"].dt.tz_convert("Asia/Kolkata").astype(str)
        out = frame[["timestamp", "open", "high", "low", "close", "volume", "vwap_proxy"]].copy()
        return out.astype(object).where(pd.notna(out), None).to_dict("records")

    def option_candles(self, trade_date: str, instrument_key: str):
        cols = self._columns()
        key, ts = self._ident(cols["instrument_key"]), self._ident(cols["timestamp"])
        select = [f"CAST({ts} AS VARCHAR) AS timestamp"]
        for name in ("open", "high", "low", "close", "volume", "oi"):
            select.append(f"TRY_CAST({self._ident(cols[name])} AS DOUBLE) AS {name}" if name in cols else f"NULL::DOUBLE AS {name}")
        date_expr = self._ident(cols["trade_date"]) if "trade_date" in cols else f"SUBSTR(CAST({ts} AS VARCHAR),1,10)"
        sql = f"SELECT {', '.join(select)} FROM option_source WHERE CAST({key} AS VARCHAR)=? AND CAST({date_expr} AS VARCHAR)=? ORDER BY {ts}"
        frame = self._db().execute(sql, [instrument_key, trade_date]).fetchdf()
        return frame.astype(object).where(pd.notna(frame), None).to_dict("records")

    def health(self):
        return {"spot_file": config.SPOT_FILE.exists(), "futures_reference_file": config.FUTURES_FILE.exists(),
            "options_file": config.OPTIONS_FILE.exists(),
            "options_lfs_pointer": config.is_git_lfs_pointer(config.OPTIONS_FILE),
            "manifest_file": config.MANIFEST_FILE.exists(), "daily_mapping_file": config.DAILY_MAPPING_FILE.exists(),
            "options_parquet_indexed": config.OPTIONS_PARQUET_DIR.exists() and any(config.OPTIONS_PARQUET_DIR.rglob("*.parquet")),
            "live_order_routing_enabled": False}
