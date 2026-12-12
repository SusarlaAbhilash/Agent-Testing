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
from .backtest import build_signal_frame, run_automatic_date_range_backtest, run_date_range_backtest, simulate_trade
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
    selected = next(
        (item for item in catalog.available_contracts(trade_date.isoformat(), side)
         if item["instrument_key"] == instrument_key),
        None,
    )
    chain_context = None
    selected_pair = None
    opposite_option = None
    if selected is not None and not spot.empty:
        opposite_side = "PE" if side == "CE" else "CE"
        opposite_contract = next((
            item for item in catalog.available_contracts(trade_date.isoformat(), opposite_side)
            if abs(float(item["strike"]) - float(selected["strike"])) < 0.01
            and str(item["expiry"])[:10] == str(selected["expiry"])[:10]
        ), None)
        if opposite_contract is not None:
            opposite_option = pd.DataFrame(catalog.option_candles(
                trade_date.isoformat(), opposite_contract["instrument_key"]
            ))
        chain_context = catalog.option_chain_snapshot(
            trade_date.isoformat(),
            str(spot["timestamp"].iloc[-1]),
            str(selected["expiry"])[:10],
        )
        same_strike = [
            item for item in chain_context.get("contracts", [])
            if abs(float(item["strike"]) - float(selected["strike"])) < 0.01
        ]
        selected_pair = {
            "selected_contract": next((x for x in same_strike if x["instrument_key"] == instrument_key), None),
            "opposite_side_same_strike": next(
                (x for x in same_strike if x["option_type"] != side),
                None,
            ),
        }
    signal = analyze_latest(spot, option, side, opposite_option=opposite_option)
    return {
        "signal": signal.to_dict(),
        "option_chain_context": chain_context,
        "selected_strike_pair": selected_pair,
        "data_capabilities": {
            "spot_1m": True,
            "option_ohlcv_oi": True,
            "basis_adjusted_futures_vwap_proxy": True,
            "historical_bid_ask": False,
            "historical_iv": False,
            "historical_greeks": False,
        },
    }

@app.get("/api/backtest/contract")
def contract_backtest(
    trade_date: date = Query(...),
    instrument_key: str = Query(..., min_length=1),
    side: Literal["CE", "PE"] = Query(...),
    lots: int = Query(2, ge=1, le=10),
    stop_loss_pct: float = Query(20, gt=0, le=80),
    first_target_points: float = Query(10, gt=0, le=500),
    second_target_points: float = Query(20, gt=0, le=1000),
    trail_step_points: float = Query(5, gt=0, le=500),
    trail_after_second_target: bool = Query(True),
    min_option_premium: float = Query(130, ge=0, le=10000),
    opposite_rsi_block: float = Query(60, gt=0, le=100),
    breakeven_rsi: float = Query(50, gt=0, le=99),
    exit_rsi: float = Query(60, gt=0, le=100),
):
    _require_option_index()
    available = catalog.available_contracts(trade_date.isoformat(), side)
    contract = next((item for item in available if item["instrument_key"] == instrument_key), None)
    if contract is None:
        raise HTTPException(status_code=404, detail="Selected contract has no actual candles for this date and option side.")
    lot_size = contract.get("lot_size")
    if not lot_size or int(lot_size) <= 0:
        raise HTTPException(status_code=422, detail="Selected contract has no valid historical lot size in the manifest.")
    spot = pd.DataFrame(catalog.spot_candles(trade_date.isoformat()))
    option = pd.DataFrame(catalog.option_candles(trade_date.isoformat(), instrument_key))
    opposite_side = "PE" if side == "CE" else "CE"
    opposite_contract = next((
        item for item in catalog.available_contracts(trade_date.isoformat(), opposite_side)
        if abs(float(item["strike"]) - float(contract["strike"])) < 0.01
        and str(item["expiry"])[:10] == str(contract["expiry"])[:10]
    ), None)
    opposite_option = (
        pd.DataFrame(catalog.option_candles(trade_date.isoformat(), opposite_contract["instrument_key"]))
        if opposite_contract is not None else None
    )
    if spot.empty or option.empty:
        raise HTTPException(status_code=404, detail="Spot or option candles are unavailable for this selection.")
    try:
        scan = build_signal_frame(
            spot, option, side, opposite_option=opposite_option,
            min_option_premium=min_option_premium, opposite_rsi_block=opposite_rsi_block,
        )
        trade = simulate_trade(
            scan, lots=lots, lot_size=int(lot_size), stop_loss_pct=stop_loss_pct,
            first_target_points=first_target_points, second_target_points=second_target_points,
            trail_step_points=trail_step_points, trail_after_second_target=trail_after_second_target,
            min_entry_premium=min_option_premium, breakeven_rsi=breakeven_rsi, exit_rsi=exit_rsi,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    if trade is None:
        rejected = []
        if not scan.empty:
            for _, event in scan[scan["rsi_30_reclaim_blocked"]].head(20).iterrows():
                rejected.append({
                    "timestamp": str(event["timestamp"]), "side": side, "strike": contract["strike"],
                    "selected_option_rsi": float(event["option_rsi"]),
                    "opposite_option_rsi": float(event["opposite_option_rsi"]),
                    "reason_code": "RSI_30_RECLAIM_BLOCKED_OPPOSITE_RSI_60",
                    "reason": f"{side} RSI reclaimed 30 while {opposite_side} RSI was at/above {opposite_rsi_block}.",
                })
            for _, event in scan[scan["premium_rejected_signal"]].head(20).iterrows():
                rejected.append({
                    "timestamp": str(event["timestamp"]), "side": side, "strike": contract["strike"],
                    "option_premium": float(event["option_close"]), "minimum_option_premium": min_option_premium,
                    "reason_code": "OPTION_PREMIUM_BELOW_FLOOR",
                    "reason": f"Signal candle premium was below ₹{min_option_premium:.2f}. Entry price is checked at next open.",
                })
        return {
            "status": "NO_TRADE", "trade_date": trade_date.isoformat(), "instrument_key": instrument_key,
            "trading_symbol": contract["trading_symbol"], "strike": contract["strike"], "expiry": contract["expiry"],
            "signal_bars": int(scan["buy_signal"].sum()) if not scan.empty else 0,
            "rejected_scenarios": rejected,
            "reason": "No eligible next-open entry after RSI-30 reclaim, opposite-side RSI and premium-floor checks.",
        }
    trade.update({
        "trade_date": trade_date.isoformat(), "instrument_key": instrument_key,
        "trading_symbol": contract["trading_symbol"], "strike": contract["strike"], "expiry": contract["expiry"],
    })
    return {"status": "COMPLETED", "trade": trade,
            "disclaimer": "Research replay only. Historical performance is not predictive."}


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
    min_option_premium: float = Query(130, ge=0, le=10000),
    opposite_rsi_block: float = Query(60, gt=0, le=100),
    breakeven_rsi: float = Query(50, gt=0, le=99),
    exit_rsi: float = Query(60, gt=0, le=100),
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
            min_option_premium=min_option_premium, opposite_rsi_block=opposite_rsi_block,
            breakeven_rsi=breakeven_rsi, exit_rsi=exit_rsi,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc



@app.get("/api/backtest/auto-range")
def automatic_range_backtest(
    start_date: date = Query(...), end_date: date = Query(...),
    option_type: Literal["CE", "PE", "BOTH"] = Query("BOTH"),
    lots: int = Query(2, ge=1, le=10),
    stop_loss_pct: float = Query(20, gt=0, le=80),
    first_target_points: float = Query(10, gt=0, le=500),
    second_target_points: float = Query(20, gt=0, le=1000),
    trail_step_points: float = Query(5, gt=0, le=500),
    trail_after_second_target: bool = Query(True),
    min_option_premium: float = Query(130, ge=0, le=10000),
    opposite_rsi_block: float = Query(60, gt=0, le=100),
    breakeven_rsi: float = Query(50, gt=0, le=99),
    exit_rsi: float = Query(60, gt=0, le=100),
    slippage_points_per_side: float = Query(0, ge=0, le=100),
    charges_per_lot_round_trip: float = Query(0, ge=0, le=100000),
):
    _require_option_index()
    try:
        return run_automatic_date_range_backtest(
            catalog, start_date=start_date, end_date=end_date, option_type=option_type,
            lots=lots, stop_loss_pct=stop_loss_pct,
            first_target_points=first_target_points, second_target_points=second_target_points,
            trail_step_points=trail_step_points, trail_after_second_target=trail_after_second_target,
            min_option_premium=min_option_premium, opposite_rsi_block=opposite_rsi_block,
            breakeven_rsi=breakeven_rsi, exit_rsi=exit_rsi,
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
        "single-contract and date-range paper backtests", "RSI 30 reclaim entry trigger", "RSI 50 cost-to-cost stop management", "RSI 60 remaining-position exit", "same-strike CE/PE opposite RSI veto", "automatic mapped-strike scanner and rejection journal", "minimum option premium filter", "historical OI/volume option-chain snapshot", "MFE/MAE and trade journal output", "dataset integrity audit", "rolling out-of-sample walk-forward parameter validation"],
        "not_available_in_source_data": ["historical option bid/ask", "historical implied volatility", "historical Greeks"],
        "not_enabled": ["live orders", "broker credentials", "automated execution", "production-grade strategy learning"]}
