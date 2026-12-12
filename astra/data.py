from __future__ import annotations
from functools import lru_cache
import json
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
        self._option_history_cache: dict[str, pd.DataFrame] = {}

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

    @staticmethod
    def _valid_options_index() -> bool:
        """Trust the Parquet cache only when its complete-build marker matches the source CSV."""
        source = config.OPTIONS_FILE
        marker = config.OPTIONS_INDEX_MANIFEST
        if not source.exists() or config.is_git_lfs_pointer(source) or not marker.exists():
            return False
        if not any(config.OPTIONS_PARQUET_DIR.rglob("*.parquet")):
            return False
        try:
            metadata = json.loads(marker.read_text(encoding="utf-8"))
            stat = source.stat()
            return (
                int(metadata.get("source_size", -1)) == stat.st_size
                and int(metadata.get("source_mtime_ns", -1)) == stat.st_mtime_ns
                and int(metadata.get("rows", 0)) > 0
                and int(metadata.get("partitions", 0)) > 0
            )
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            return False

    def _db(self):
        self._require(config.OPTIONS_FILE, "NIFTY options data")
        if self._conn is None:
            self._conn = duckdb.connect(database=":memory:")
            self._conn.execute("SET TimeZone='Asia/Kolkata'")
            cached = self._valid_options_index()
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
        # Use distinct aliases because the contract manifest already contains
        # dataset-wide first_timestamp/last_timestamp metadata. Reusing those
        # names makes pandas add suffixes during merge and breaks date-specific
        # contract selection and both backtest endpoints.
        sql = f"""SELECT CAST({key} AS VARCHAR) AS instrument_key, COUNT(*) AS actual_candle_count,
                  MIN(CAST({ts} AS VARCHAR)) AS actual_first_timestamp,
                  MAX(CAST({ts} AS VARCHAR)) AS actual_last_timestamp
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
                "candle_count": int(row["actual_candle_count"]),
                "first_timestamp": str(row["actual_first_timestamp"]),
                "last_timestamp": str(row["actual_last_timestamp"])})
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


    def spot_history_candles(self, trade_date: str) -> pd.DataFrame:
        """Return spot candles through the selected date for continuous RSI warm-up."""
        frame = self.spot[self.spot["trade_date"] <= trade_date].copy()
        future = self.futures[self.futures["trade_date"] <= trade_date][
            ["timestamp", "close", "volume", "vwap_session"]
        ].copy()
        if not future.empty:
            future = future.rename(columns={
                "close": "future_close", "volume": "future_volume", "vwap_session": "future_vwap"
            })
            frame = frame.merge(future, on="timestamp", how="left")
            basis = pd.to_numeric(frame["close"], errors="coerce") - pd.to_numeric(frame["future_close"], errors="coerce")
            frame["vwap_proxy"] = pd.to_numeric(frame["future_vwap"], errors="coerce") + basis
            frame.loc[pd.to_numeric(frame["future_volume"], errors="coerce").fillna(0) <= 0, "vwap_proxy"] = float("nan")
            frame["vwap_proxy"] = frame["vwap_proxy"].ffill()
        else:
            frame["vwap_proxy"] = float("nan")
        frame["timestamp"] = frame["timestamp"].dt.tz_convert("Asia/Kolkata").astype(str)
        columns = ["timestamp", "open", "high", "low", "close", "volume", "vwap_proxy"]
        out = frame[columns].copy()
        return out.astype(object).where(pd.notna(out), None)

    def option_history_candles(self, trade_date: str, instrument_key: str) -> pd.DataFrame:
        """Return one contract's history up to trade_date, preserving RSI state across sessions."""
        key = str(instrument_key)
        if key not in self._option_history_cache:
            cols = self._columns()
            instrument = self._ident(cols["instrument_key"])
            timestamp = self._ident(cols["timestamp"])
            selected = [f"CAST({timestamp} AS VARCHAR) AS timestamp"]
            for name in ("open", "high", "low", "close", "volume", "oi"):
                selected.append(
                    f"TRY_CAST({self._ident(cols[name])} AS DOUBLE) AS {name}"
                    if name in cols else f"NULL::DOUBLE AS {name}"
                )
            sql = (
                f"SELECT {', '.join(selected)} FROM option_source "
                f"WHERE CAST({instrument} AS VARCHAR)=? ORDER BY {timestamp}"
            )
            history = self._db().execute(sql, [key]).fetchdf()
            history["timestamp"] = pd.to_datetime(history["timestamp"], utc=True, errors="coerce")
            history = history.dropna(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
            self._option_history_cache[key] = history

        history = self._option_history_cache[key]
        if history.empty:
            return history.copy()
        local_dates = history["timestamp"].dt.tz_convert("Asia/Kolkata").dt.strftime("%Y-%m-%d")
        return history.loc[local_dates.le(trade_date)].copy().reset_index(drop=True)

    def option_day_candles(self, trade_date: str) -> pd.DataFrame:
        """Load all actual option candles for one session from Parquet or CSV."""
        cols = self._columns()
        key, ts = self._ident(cols["instrument_key"]), self._ident(cols["timestamp"])
        date_expr = self._ident(cols["trade_date"]) if "trade_date" in cols else f"SUBSTR(CAST({ts} AS VARCHAR),1,10)"
        selected = [f"CAST({key} AS VARCHAR) AS instrument_key", f"CAST({ts} AS VARCHAR) AS timestamp"]
        for name in ("open", "high", "low", "close", "volume", "oi"):
            selected.append(
                f"TRY_CAST({self._ident(cols[name])} AS DOUBLE) AS {name}"
                if name in cols else f"NULL::DOUBLE AS {name}"
            )
        sql = f"SELECT {', '.join(selected)} FROM option_source WHERE CAST({date_expr} AS VARCHAR)=? ORDER BY {ts}"
        return self._db().execute(sql, [trade_date]).fetchdf()

    def option_chain_snapshot(self, trade_date: str, timestamp: str, expiry: str) -> dict:
        """Build an expiry-specific as-of chain from real candle OI and volume."""
        requested = pd.to_datetime(timestamp, utc=True, errors="coerce")
        if pd.isna(requested):
            raise ValueError("timestamp must be a valid ISO-8601 date/time")
        day = self.option_day_candles(trade_date)
        if day.empty:
            return {"trade_date": trade_date, "requested_timestamp": requested.isoformat(),
                    "expiry": expiry, "count": 0, "contracts": []}
        day["timestamp"] = pd.to_datetime(day["timestamp"], utc=True, errors="coerce")
        day = day.dropna(subset=["timestamp"])
        day = day[day["timestamp"] <= requested]
        if day.empty:
            return {"trade_date": trade_date, "requested_timestamp": requested.isoformat(),
                    "expiry": expiry, "count": 0, "contracts": []}

        meta_cols = ["instrument_key", "trading_symbol", "strike_price", "option_type", "expiry"]
        if "lot_size" in self.manifest.columns:
            meta_cols.append("lot_size")
        meta = self.manifest[meta_cols].drop_duplicates("instrument_key").copy()
        meta["expiry_date"] = pd.to_datetime(meta["expiry"], errors="coerce").dt.strftime("%Y-%m-%d")
        meta = meta[meta["expiry_date"] == expiry]
        day = day.merge(meta, on="instrument_key", how="inner")
        if day.empty:
            return {"trade_date": trade_date, "requested_timestamp": requested.isoformat(),
                    "expiry": expiry, "count": 0, "contracts": []}

        day = day.sort_values(["instrument_key", "timestamp"])
        day["oi_change"] = day.groupby("instrument_key")["oi"].diff()
        day["premium_change"] = day.groupby("instrument_key")["close"].diff()
        snapshot = day.groupby("instrument_key", sort=False).tail(1).copy()
        snapshot["age_seconds"] = (requested - snapshot["timestamp"]).dt.total_seconds().clip(lower=0)
        snapshot["option_type"] = snapshot["option_type"].astype(str).str.upper()
        ce = snapshot[snapshot["option_type"] == "CE"]
        pe = snapshot[snapshot["option_type"] == "PE"]

        def total(frame: pd.DataFrame, field: str):
            value = pd.to_numeric(frame[field], errors="coerce").sum(min_count=1)
            return None if pd.isna(value) else float(value)

        ce_oi, pe_oi = total(ce, "oi"), total(pe, "oi")
        ce_volume, pe_volume = total(ce, "volume"), total(pe, "volume")
        ce_change, pe_change = total(ce, "oi_change"), total(pe, "oi_change")
        ce_long = ce[(pd.to_numeric(ce["oi_change"], errors="coerce") > 0)
                     & (pd.to_numeric(ce["premium_change"], errors="coerce") > 0)]
        pe_long = pe[(pd.to_numeric(pe["oi_change"], errors="coerce") > 0)
                     & (pd.to_numeric(pe["premium_change"], errors="coerce") > 0)]
        pcr_oi = pe_oi / ce_oi if ce_oi is not None and ce_oi > 0 and pe_oi is not None else None
        pcr_volume = pe_volume / ce_volume if ce_volume is not None and ce_volume > 0 and pe_volume is not None else None

        def top_strikes(frame: pd.DataFrame):
            ranked = frame.groupby("strike_price").agg(
                oi=("oi", lambda values: values.sum(min_count=1)),
                oi_change=("oi_change", lambda values: values.sum(min_count=1)),
            ).reset_index()
            ranked = ranked.dropna(subset=["oi"]).sort_values("oi", ascending=False).head(5)
            return [{
                "strike": float(row["strike_price"]),
                "oi": float(row["oi"]),
                "oi_change": None if pd.isna(row["oi_change"]) else float(row["oi_change"]),
            } for row in ranked.to_dict("records")]

        contracts = []
        for row in snapshot.sort_values(["strike_price", "option_type"]).to_dict("records"):
            contracts.append({
                "instrument_key": str(row["instrument_key"]),
                "trading_symbol": str(row["trading_symbol"]),
                "strike": float(row["strike_price"]),
                "option_type": str(row["option_type"]),
                "expiry": str(row["expiry_date"]),
                "timestamp": row["timestamp"].isoformat(),
                "age_seconds": float(row["age_seconds"]),
                "close": None if pd.isna(row["close"]) else float(row["close"]),
                "volume": None if pd.isna(row["volume"]) else float(row["volume"]),
                "oi": None if pd.isna(row["oi"]) else float(row["oi"]),
                "oi_change": None if pd.isna(row["oi_change"]) else float(row["oi_change"]),
                "premium_change": None if pd.isna(row["premium_change"]) else float(row["premium_change"]),
                "lot_size": int(row["lot_size"]) if "lot_size" in row and pd.notna(row["lot_size"]) else None,
            })
        return {
            "trade_date": trade_date,
            "requested_timestamp": requested.isoformat(),
            "expiry": expiry,
            "latest_contract_timestamp": snapshot["timestamp"].max().isoformat(),
            "stale_contracts_over_60s": int((snapshot["age_seconds"] > 60).sum()),
            "count": len(contracts),
            "summary": {
                "ce_contracts": int(len(ce)), "pe_contracts": int(len(pe)),
                "ce_total_oi": ce_oi, "pe_total_oi": pe_oi, "pcr_oi": pcr_oi,
                "ce_oi_change": ce_change, "pe_oi_change": pe_change,
                "ce_long_buildup_contracts": int(len(ce_long)),
                "pe_long_buildup_contracts": int(len(pe_long)),
                "ce_long_buildup_oi_change": total(ce_long, "oi_change"),
                "pe_long_buildup_oi_change": total(pe_long, "oi_change"),
                "ce_total_volume": ce_volume, "pe_total_volume": pe_volume, "pcr_volume": pcr_volume,
                "top_ce_oi_strikes": top_strikes(ce), "top_pe_oi_strikes": top_strikes(pe),
            },
            "contracts": contracts,
            "limitations": [
                "Only actual contract candles at or before the requested timestamp are included.",
                "OI change is the difference from the previous available candle for that contract, not an exchange quote-feed snapshot.",
                "Historical bid/ask, implied volatility and Greeks are not present in the supplied candle files.",
            ],
        }

    def health(self):
        return {"spot_file": config.SPOT_FILE.exists(), "futures_reference_file": config.FUTURES_FILE.exists(),
            "options_file": config.OPTIONS_FILE.exists(),
            "options_lfs_pointer": config.is_git_lfs_pointer(config.OPTIONS_FILE),
            "manifest_file": config.MANIFEST_FILE.exists(), "daily_mapping_file": config.DAILY_MAPPING_FILE.exists(),
            "options_parquet_indexed": self._valid_options_index(),
            "live_order_routing_enabled": False}
