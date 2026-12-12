from __future__ import annotations
from datetime import date
from typing import Literal
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from .data import DataCatalog, DataUnavailable
from .strategy import analyze_latest
from . import config
from .indicators import add_option_indicators
from .backtest import run_date_range_backtest
from .research import run_walk_forward

app = FastAPI(title="ASTRA NIFTY Options Research", version="0.1.0",
              description="Historical NIFTY options analysis and paper backtesting. No live order routing.")
app.mount("/static", StaticFiles(directory=str(config.REPOSITORY_ROOT / "astra" / "static")), name="static")
catalog = DataCatalog()


def _require_option_index():
    if not catalog.health()["options_parquet_indexed"]:
        raise HTTPException(status_code=409, detail="Build the date-partitioned option index first: python scripts/build_option_index.py")

@app.exception_handler(DataUnavailable)
async def data_unavailable_handler(_, exc: DataUnavailable):
    return JSONResponse(status_code=503, content={"error": str(exc), "code": "DATA_UNAVAILABLE"})

@app.get("/", include_in_schema=False)
def home():
    return FileResponse(config.REPOSITORY_ROOT / "astra" / "static" / "index.html")

@app.get("/api/health")
def health():
    result = catalog.health()
    result["status"] = "ok" if result["spot_file"] and result["options_file"] and not result["options_lfs_pointer"] and result["manifest_file"] else "needs_data"
    if result["spot_file"]:
        ds = catalog.dates()
        result.update({"spot_dates": len(ds), "dataset_first_date": ds[0] if ds else None, "dataset_last_date": ds[-1] if ds else None})
    else:
        result["spot_dates"] = 0
    return result

@app.get("/api/dates")
def dates():
    return {"dates": catalog.dates()}

@app.get("/api/strikes")
def strikes(trade_date: date = Query(...), option_type: Literal["CE", "PE"] | None = None):
    _require_option_index()
    contracts = catalog.available_contracts(trade_date.isoformat(), option_type)
    return {"trade_date": trade_date.isoformat(), "contracts": contracts, "count": len(contracts),
            "source": "actual_option_candles_joined_to_contract_manifest"}

@app.get("/api/candles/spot")
def spot_candles(trade_date: date = Query(...)):
    candles = catalog.spot_candles(trade_date.isoformat())
    return {"trade_date": trade_date.isoformat(), "candles": candles, "count": len(candles)}

@app.get("/api/candles/option")
def option_candles(trade_date: date = Query(...), instrument_key: str = Query(..., min_length=1)):
    _require_option_index()
    candles = catalog.option_candles(trade_date.isoformat(), instrument_key)
    if not candles: raise HTTPException(status_code=404, detail="No actual option candles for this contract/date.")
    return {"trade_date": trade_date.isoformat(), "instrument_key": instrument_key, "candles": candles, "count": len(candles)}


@app.get("/api/chain/snapshot")
def chain_snapshot(
    trade_date: date = Query(...),
    timestamp: str = Query(..., min_length=10),
    expiry: date | None = Query(None),
):
    _require_option_index()
    if expiry is None:
        mapped = catalog.mapping
        rows = mapped[mapped["trade_date"].astype(str).str[:10] == trade_date.isoformat()]
        if rows.empty or pd.isna(rows.iloc[0].get("expiry")):
            raise HTTPException(status_code=404, detail="Exact daily expiry is missing from the ATM mapping.")
        expiry_value = pd.to_datetime(rows.iloc[0]["expiry"], errors="coerce")
        if pd.isna(expiry_value):
            raise HTTPException(status_code=404, detail="Daily mapped expiry is invalid.")
        expiry_text = expiry_value.date().isoformat()
    else:
        expiry_text = expiry.isoformat()
    try:
        return catalog.option_chain_snapshot(trade_date.isoformat(), timestamp, expiry_text)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

@app.get("/api/analyze")
def analyze(trade_date: date = Query(...), instrument_key: str = Query(..., min_length=1),
            side: Literal["CE", "PE"] = Query(...)):
    _require_option_index()
    spot = pd.DataFrame(catalog.spot_candles(trade_date.isoformat()))
    option = pd.DataFrame(catalog.option_candles(trade_date.isoformat(), instrument_key))
    if spot.empty or option.empty: raise HTTPException(status_code=404, detail="Spot or option candles are unavailable for this selection.")
    signal = analyze_latest(spot, option, side)
    return {"signal": signal.to_dict(), "data_capabilities": {"spot_1m": True, "option_ohlcv_oi": True,
        "basis_adjusted_futures_vwap_proxy": True, "historical_bid_ask": False, "historical_iv": False, "historical_greeks": False}}

@app.get("/api/backtest/contract")
def contract_backtest(trade_date: date = Query(...), instrument_key: str = Query(..., min_length=1),
                      side: Literal["CE", "PE"] = Query(...), stop_loss_pct: float = Query(20, gt=0, le=80),
                      target_pct: float = Query(30, gt=0, le=300)):
    """Single-contract paper replay. Costs and slippage are explicitly excluded."""
    _require_option_index()
    candles = pd.DataFrame(catalog.option_candles(trade_date.isoformat(), instrument_key))
    if candles.empty: raise HTTPException(status_code=404, detail="No actual option candles for this contract/date.")
    candles["close"] = pd.to_numeric(candles["close"], errors="coerce")
    candles = candles.dropna(subset=["close"]).reset_index(drop=True)
    if len(candles) < 25: return {"status": "INSUFFICIENT_DATA", "trades": [], "net_points": 0.0}
    candles = add_option_indicators(candles)
    valid = candles.dropna(subset=["ema_9", "rsi_option"])
    entry_idx = next((idx for idx, row in valid.iterrows() if row.close > row.ema_9 and row.rsi_option >= 50), None)
    if entry_idx is None: return {"status": "NO_TRADE", "trades": [], "net_points": 0.0, "reason": "No mechanical entry condition occurred."}
    entry = float(candles.loc[entry_idx, "close"])
    stop, target = entry * (1 - stop_loss_pct / 100), entry * (1 + target_pct / 100)
    exit_idx, exit_price, reason = len(candles) - 1, float(candles.iloc[-1].close), "SESSION_END"
    for idx in range(entry_idx + 1, len(candles)):
        row = candles.iloc[idx]
        if pd.notna(row.low) and float(row.low) <= stop:
            exit_idx, exit_price, reason = idx, stop, "STOP_LOSS"
            break
        if pd.notna(row.high) and float(row.high) >= target:
            exit_idx, exit_price, reason = idx, target, "TARGET"
            break
        if pd.notna(row.rsi_option) and row.rsi_option >= 65:
            exit_idx, exit_price, reason = idx, float(row.close), "OPTION_RSI_EXIT_65"
            break
    points = exit_price - entry
    return {"status": "COMPLETED", "trades": [{"side": side, "entry_time": str(candles.loc[entry_idx, "timestamp"]),
        "entry_price": entry, "exit_time": str(candles.loc[exit_idx, "timestamp"]), "exit_price": round(exit_price, 4),
        "exit_reason": reason, "pnl_points_per_unit": round(points, 4), "pnl_pct": round(points / entry * 100, 4)}],
        "net_points": round(points, 4), "lot_size": None, "charges_included": False, "slippage_included": False,
        "disclaimer": "Research replay only. Configure lot size, brokerage, statutory charges and realistic slippage before treating output as P&L."}


@app.get("/api/backtest/range")
def range_backtest(
    start_date: date = Query(...), end_date: date = Query(...),
    option_type: Literal["CE", "PE"] = Query(...),
    strike_offset: int = Query(0, ge=-10, le=10), lots: int = Query(2, ge=1, le=10),
    stop_loss_pct: float = Query(20, gt=0, le=80),
    first_target_points: float = Query(10, gt=0, le=500),
    second_target_points: float = Query(20, gt=0, le=1000),
    trail_step_points: float = Query(5, gt=0, le=500),
    trail_after_second_target: bool = Query(True),
    slippage_points_per_side: float = Query(0, ge=0, le=100),
    charges_per_lot_round_trip: float = Query(0, ge=0, le=100000),
):
    _require_option_index()
    try:
        return run_date_range_backtest(
            catalog, start_date=start_date, end_date=end_date, option_type=option_type,
            strike_offset=strike_offset, lots=lots, stop_loss_pct=stop_loss_pct,
            first_target_points=first_target_points, second_target_points=second_target_points,
            trail_step_points=trail_step_points, trail_after_second_target=trail_after_second_target,
            slippage_points_per_side=slippage_points_per_side,
            charges_per_lot_round_trip=charges_per_lot_round_trip,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.get("/api/research/walk-forward")
def walk_forward_research(
    start_date: date = Query(...), end_date: date = Query(...),
    option_type: Literal["CE", "PE"] = Query(...),
    train_months: int = Query(3, ge=1, le=12),
    test_months: int = Query(1, ge=1, le=6),
    step_months: int = Query(1, ge=1, le=6),
    strike_offset: int = Query(0, ge=-10, le=10),
    lots: int = Query(2, ge=1, le=10),
    minimum_training_trades: int = Query(5, ge=1, le=100),
    slippage_points_per_side: float = Query(0, ge=0, le=100),
    charges_per_lot_round_trip: float = Query(0, ge=0, le=100000),
):
    _require_option_index()
    try:
        return run_walk_forward(
            catalog, start_date=start_date, end_date=end_date, option_type=option_type,
            train_months=train_months, test_months=test_months, step_months=step_months,
            strike_offset=strike_offset, lots=lots, minimum_training_trades=minimum_training_trades,
            slippage_points_per_side=slippage_points_per_side,
            charges_per_lot_round_trip=charges_per_lot_round_trip,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

@app.get("/api/capabilities")
def capabilities():
    return {"implemented": ["NIFTY spot 1m", "NIFTY option 1m OHLCV/OI", "date-aware actual contract selector",
        "EMA/VWAP/RSI/ADX", "1m and completed 5m confirmation", "20-candle breakout filter", "sideways no-trade filter",
        "single-contract paper replay", "date-range ATM/expiry-aware paper backtest", "historical OI/volume option-chain snapshot", "MFE/MAE and trade journal output", "dataset integrity audit", "rolling out-of-sample walk-forward parameter validation"],
        "not_available_in_source_data": ["historical option bid/ask", "historical implied volatility", "historical Greeks"],
        "not_enabled": ["live orders", "broker credentials", "automated execution", "production-grade strategy learning"]}
