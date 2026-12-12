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
from .backtest import build_signal_frame, collect_rejected_scenarios, run_automatic_date_range_backtest, run_date_range_backtest, simulate_trade
from .research import run_walk_forward
from .manual_testing import build_manual_testing_session
from .indexing import get_index_status, start_index_build

app = FastAPI(title="ASTRA NIFTY Options Research", version="0.1.0",
              description="Historical NIFTY options analysis and paper backtesting. No live order routing.")
app.mount("/static", StaticFiles(directory=str(config.REPOSITORY_ROOT / "astra" / "static")), name="static")
catalog = DataCatalog()


@app.on_event("startup")
def _start_missing_option_index():
    """Prepare the local Parquet cache automatically without blocking page rendering."""
    if (config.OPTIONS_FILE.exists()
            and not config.is_git_lfs_pointer(config.OPTIONS_FILE)
            and not catalog.health()["options_parquet_indexed"]):
        start_index_build()


def _require_option_index():
    if not catalog.health()["options_parquet_indexed"]:
        raise HTTPException(status_code=409, detail="Historical option index is not ready. Check GET /api/index/status and retry with POST /api/index/build.")

@app.exception_handler(DataUnavailable)
async def data_unavailable_handler(_, exc: DataUnavailable):
    return JSONResponse(status_code=503, content={"error": str(exc), "code": "DATA_UNAVAILABLE"})

@app.get("/", include_in_schema=False)
def home():
    return FileResponse(config.REPOSITORY_ROOT / "astra" / "static" / "index.html")

@app.get("/testing", include_in_schema=False)
def manual_testing_page():
    return FileResponse(config.REPOSITORY_ROOT / "astra" / "static" / "testing.html")

@app.get("/api/health")
def health():
    result = catalog.health()
    result["option_index"] = get_index_status()
    result["status"] = "ok" if result["spot_file"] and result["options_file"] and not result["options_lfs_pointer"] and result["manifest_file"] else "needs_data"
    if result["spot_file"]:
        ds = catalog.dates()
        result.update({"spot_dates": len(ds), "dataset_first_date": ds[0] if ds else None, "dataset_last_date": ds[-1] if ds else None})
    else:
        result["spot_dates"] = 0
    return result

@app.get("/api/index/status")
def option_index_status():
    return get_index_status()


@app.post("/api/index/build")
def build_option_index():
    return start_index_build()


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



@app.get("/api/testing/session")
def manual_testing_session(
    trade_date: date = Query(...),
    ce_instrument_key: str = Query(..., min_length=1),
    pe_instrument_key: str = Query(..., min_length=1),
):
    """Return date-specific NIFTY, paired CE and PE one-minute candles with Pine-style signals."""
    _require_option_index()
    day = trade_date.isoformat()
    ce_contract = next(
        (item for item in catalog.available_contracts(day, "CE")
         if item["instrument_key"] == ce_instrument_key),
        None,
    )
    pe_contract = next(
        (item for item in catalog.available_contracts(day, "PE")
         if item["instrument_key"] == pe_instrument_key),
        None,
    )
    if ce_contract is None or pe_contract is None:
        raise HTTPException(
            status_code=404,
            detail="The selected CE or PE has no actual one-minute candles on this date.",
        )
    if abs(float(ce_contract["strike"]) - float(pe_contract["strike"])) >= 0.01:
        raise HTTPException(status_code=422, detail="CE and PE must have the same strike.")
    if str(ce_contract["expiry"])[:10] != str(pe_contract["expiry"])[:10]:
        raise HTTPException(status_code=422, detail="CE and PE must have the same exact expiry.")
    spot_reader = getattr(catalog, "spot_history_candles", catalog.spot_candles)
    option_reader = getattr(catalog, "option_history_candles", catalog.option_candles)
    spot = pd.DataFrame(spot_reader(day))
    ce = pd.DataFrame(option_reader(day, ce_instrument_key))
    pe = pd.DataFrame(option_reader(day, pe_instrument_key))
    if spot.empty or ce.empty or pe.empty:
        raise HTTPException(status_code=404, detail="NIFTY, CE and PE candles must all be present for the selected date.")
    try:
        return build_manual_testing_session(
            spot, ce, pe, trade_date=day,
            ce_contract=ce_contract, pe_contract=pe_contract,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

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
    selected = next(
        (item for item in catalog.available_contracts(trade_date.isoformat(), side)
         if item["instrument_key"] == instrument_key),
        None,
    )
    if selected is None:
        raise HTTPException(status_code=404, detail="Selected instrument key does not match an actual contract of the requested option side on this date.")
    spot_reader = getattr(catalog, "spot_history_candles", catalog.spot_candles)
    option_reader = getattr(catalog, "option_history_candles", catalog.option_candles)
    spot = pd.DataFrame(spot_reader(trade_date.isoformat()))
    option = pd.DataFrame(option_reader(trade_date.isoformat(), instrument_key))
    if spot.empty or option.empty:
        raise HTTPException(status_code=404, detail="Spot or option candles are unavailable for this selection.")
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
            opposite_option = pd.DataFrame(option_reader(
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
            "built_in_strategy_indicators": "Option RSI(14) only",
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
    spot_reader = getattr(catalog, "spot_history_candles", catalog.spot_candles)
    option_reader = getattr(catalog, "option_history_candles", catalog.option_candles)
    spot = pd.DataFrame(spot_reader(trade_date.isoformat()))
    option = pd.DataFrame(option_reader(trade_date.isoformat(), instrument_key))
    opposite_side = "PE" if side == "CE" else "CE"
    opposite_contract = next((
        item for item in catalog.available_contracts(trade_date.isoformat(), opposite_side)
        if abs(float(item["strike"]) - float(contract["strike"])) < 0.01
        and str(item["expiry"])[:10] == str(contract["expiry"])[:10]
    ), None)
    opposite_option = (
        pd.DataFrame(option_reader(trade_date.isoformat(), opposite_contract["instrument_key"]))
        if opposite_contract is not None else None
    )
    if spot.empty or option.empty:
        raise HTTPException(status_code=404, detail="Spot or option candles are unavailable for this selection.")
    try:
        scan = build_signal_frame(
            spot, option, side, opposite_option=opposite_option,
            min_option_premium=min_option_premium, opposite_rsi_block=opposite_rsi_block,
            session_date=trade_date.isoformat(),
        )
        trade = simulate_trade(
            scan, lots=lots, lot_size=int(lot_size), stop_loss_pct=stop_loss_pct,
            min_entry_premium=min_option_premium, breakeven_rsi=breakeven_rsi, exit_rsi=exit_rsi,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    if trade is None:
        rejected = collect_rejected_scenarios(
            scan, side=side, strike=float(contract["strike"]), expiry=str(contract["expiry"]),
            min_option_premium=min_option_premium, opposite_rsi_block=opposite_rsi_block,
            max_samples=50,
        )
        return {
            "status": "NO_TRADE", "trade_date": trade_date.isoformat(), "instrument_key": instrument_key,
            "trading_symbol": contract["trading_symbol"], "strike": contract["strike"], "expiry": contract["expiry"],
            "signal_bars": int(scan["buy_signal"].sum()) if not scan.empty else 0,
            "rejected_scenarios": rejected,
            "reason": "No confirmed RSI-30 reclaim on a green option candle with an available opposite-side RSI <= 60.",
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
    return {
        "implemented": [
            "NIFTY spot 1m candlestick chart (visual context only)",
            "NIFTY option 1m OHLCV/OI history",
            "date-aware actual CE/PE contract selector",
            "Wilder RSI(14) with SMA initialization",
            "option RSI-30 reclaim entry (previous <=30, current >30)",
            "green option signal candle confirmation",
            "same-strike and same-expiry opposite-option RSI veto (>60 blocks; exactly 60 allowed)",
            "missing/stale opposite RSI blocks new entries",
            "RSI-50 full-position cost-to-cost stop",
            "RSI-60 full-position exit",
            "signal-candle-close historical entry and RSI-exit-candle-close fill",
            "single-contract and date-range paper backtests",
            "automatic mapped-strike scanner and RSI rejection journal",
            "historical OI/volume option-chain display (not used by strategy)",
            "MFE/MAE and trade journal output",
            "dataset integrity audit",
            "rolling out-of-sample research using the same RSI-only rules",
        ],
        "prohibited_from_builtin_strategy": [
            "EMA",
            "VWAP",
            "MACD",
            "Bollinger Bands",
            "ADX",
            "NIFTY trend or breakout filters",
            "volume or OI entry filters",
            "fixed profit targets",
            "partial profit booking",
            "additional candle patterns",
        ],
        "not_available_in_source_data": [
            "historical option bid/ask",
            "historical implied volatility",
            "historical Greeks",
        ],
        "not_enabled": [
            "live orders",
            "broker credentials",
            "automated execution",
            "production-grade strategy learning",
        ],
    }
