from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from astra import config
from astra.data import DataCatalog, DataUnavailable


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit ASTRA's NIFTY one-minute historical dataset.")
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON report path.")
    args = parser.parse_args()

    catalog = DataCatalog()
    health = catalog.health()
    if not health["spot_file"] or not health["manifest_file"] or not health["daily_mapping_file"]:
        raise SystemExit("Required spot, contract manifest or daily mapping file is missing.")
    if not health["options_file"] or health["options_lfs_pointer"]:
        raise SystemExit("The options dataset is missing or still a Git LFS pointer. Run git lfs pull first.")

    con = catalog._db()
    cols = catalog._columns()
    key = catalog._ident(cols["instrument_key"])
    ts = catalog._ident(cols["timestamp"])
    date_expr = catalog._ident(cols["trade_date"]) if "trade_date" in cols else f"SUBSTR(CAST({ts} AS VARCHAR), 1, 10)"
    open_col, high_col, low_col, close_col, volume_col = [
        catalog._ident(cols[name]) for name in ("open", "high", "low", "close", "volume")
    ]
    oi_expr = f"TRY_CAST({catalog._ident(cols['oi'])} AS DOUBLE)" if "oi" in cols else "NULL::DOUBLE"

    summary_sql = f"""
        SELECT COUNT(*) AS rows,
               COUNT(DISTINCT CAST({key} AS VARCHAR)) AS distinct_instruments,
               COUNT(DISTINCT CAST({date_expr} AS VARCHAR)) AS trading_dates,
               MIN(CAST({ts} AS VARCHAR)) AS first_timestamp,
               MAX(CAST({ts} AS VARCHAR)) AS last_timestamp,
               COUNT(*) FILTER (WHERE TRY_CAST({high_col} AS DOUBLE) < TRY_CAST({low_col} AS DOUBLE)) AS high_below_low,
               COUNT(*) FILTER (WHERE TRY_CAST({close_col} AS DOUBLE) <= 0 OR TRY_CAST({volume_col} AS DOUBLE) < 0 OR {oi_expr} < 0) AS negative_or_zero_values
        FROM option_source
    """
    raw_summary = con.execute(summary_sql).fetchdf().iloc[0].to_dict()
    duplicates = con.execute(f"""
        SELECT COUNT(*) FROM (
            SELECT CAST({key} AS VARCHAR), CAST({ts} AS VARCHAR)
            FROM option_source GROUP BY 1, 2 HAVING COUNT(*) > 1
        )
    """).fetchone()[0]

    manifest = catalog.manifest[["instrument_key", "option_type"]].drop_duplicates()
    con.register("astra_manifest", manifest)
    unknown_keys = con.execute(f"""
        SELECT COUNT(DISTINCT CAST(s.{key} AS VARCHAR))
        FROM option_source s LEFT JOIN astra_manifest m
        ON CAST(s.{key} AS VARCHAR)=CAST(m.instrument_key AS VARCHAR)
        WHERE m.instrument_key IS NULL
    """).fetchone()[0]
    type_counts = con.execute(f"""
        SELECT m.option_type, COUNT(DISTINCT CAST(s.{key} AS VARCHAR)) AS contracts
        FROM option_source s INNER JOIN astra_manifest m
        ON CAST(s.{key} AS VARCHAR)=CAST(m.instrument_key AS VARCHAR)
        GROUP BY m.option_type ORDER BY m.option_type
    """).fetchdf().to_dict("records")
    daily = con.execute(f"""
        SELECT CAST({date_expr} AS VARCHAR) AS trade_date,
               COUNT(*) AS candles, COUNT(DISTINCT CAST({key} AS VARCHAR)) AS actual_contracts
        FROM option_source GROUP BY 1 ORDER BY 1
    """).fetchdf()
    mapping = catalog.mapping.copy()
    mapping["trade_date"] = mapping["trade_date"].astype(str)
    if "contracts_expected" in mapping.columns:
        daily = daily.merge(mapping[["trade_date", "contracts_expected"]], on="trade_date", how="outer")
        daily["contracts_expected"] = pd.to_numeric(daily["contracts_expected"], errors="coerce")
        daily["contract_coverage_pct"] = (
            daily["actual_contracts"] / daily["contracts_expected"] * 100
        ).round(2)
    else:
        daily["contracts_expected"] = None
        daily["contract_coverage_pct"] = None

    spot = catalog.spot
    spot_metrics = {
        "rows": int(len(spot)),
        "trading_dates": int(spot["trade_date"].nunique()),
        "first_date": str(spot["trade_date"].min()),
        "last_date": str(spot["trade_date"].max()),
        "duplicate_timestamps": int(spot["timestamp"].duplicated().sum()),
        "zero_volume_rows": int((pd.to_numeric(spot["volume"], errors="coerce").fillna(0) == 0).sum()),
    }
    try:
        futures = catalog.futures
        futures_metrics = {"rows": int(len(futures)), "trading_dates": int(futures["trade_date"].nunique())}
    except DataUnavailable as exc:
        futures_metrics = {"error": str(exc)}

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source_files": {key: bool(value) for key, value in health.items() if key.endswith("_file")},
        "option_data": {key: (None if pd.isna(value) else value.item() if hasattr(value, "item") else value)
                        for key, value in raw_summary.items()},
        "option_duplicate_instrument_timestamp_pairs": int(duplicates),
        "option_instrument_keys_missing_from_manifest": int(unknown_keys),
        "distinct_contracts_by_type": type_counts,
        "spot_data": spot_metrics,
        "futures_reference": futures_metrics,
        "daily_contract_coverage": daily.where(pd.notna(daily), None).to_dict("records"),
        "limitations": [
            "The audit does not infer missing candles from exchange holidays or session schedules.",
            "OHLC and duplicate checks cover source records only; they do not establish strategy profitability.",
            "Bid/ask, implied volatility and Greeks are not validated because they are absent from the supplied candle files.",
        ],
    }
    out = args.output or (config.CACHE_ROOT / "audits" / "dataset_audit.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(json.dumps({"report": str(out), "option_rows": report["option_data"]["rows"],
                      "option_contracts": report["option_data"]["distinct_instruments"],
                      "option_dates": report["option_data"]["trading_dates"],
                      "duplicate_pairs": int(duplicates), "unknown_instruments": int(unknown_keys)}, indent=2))
    con.close()


if __name__ == "__main__":
    main()
