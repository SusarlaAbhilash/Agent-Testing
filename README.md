# ASTRA — NIFTY Options Intelligence

ASTRA is a research and paper-backtesting workbench for **NIFTY option buying only**. It includes a date-aware historical data explorer, an actual-candle-backed contract selector, technical/option indicators, a conservative no-trade-first filter, a daily ATM/expiry-aware date-range backtester, and an MFE/MAE trade journal. It does not place live orders.

## Historical data in this repository

The current run summary describes data from 2025-11-26 through 2026-11-25, with 247 NIFTY spot trading dates and 4,080,650 option candles over 3,210 downloaded contracts. These are summary-file counts; raw dataset validation is still required.

| File | Use |
|---|---|
| `historical_data/output_1m/NIFTY_spot_1m.csv` | NIFTY spot OHLCV, one minute (volume is zero in inspected sample) |
| `historical_data/output_1m/NIFTY_fut_1m.csv` | Futures volume and session VWAP reference only |
| `historical_data/output_1m/NIFTY_options_ATM10_1m.csv` | NIFTY option OHLCV/OI (Git LFS) |
| `historical_data/output_1m/contract_manifest 1 min.csv` | Contract key, strike, CE/PE, expiry and lot-size metadata |
| `historical_data/output_1m/daily_atm_mapping 1 min.csv` | Date-wise ATM/strike mapping and expected contract counts |

The strike selector queries the actual option candle source for the selected date, groups real rows by instrument key and joins them to the manifest. A contract is not shown merely because the daily mapping expected it.

## Run locally on Windows

Install Python 3.12, Git and Git LFS. From the repository root, run these commands in PowerShell:

1. `py -3.12 -m venv .venv`
2. `.\\.venv\\Scripts\\Activate.ps1`
3. `python -m pip install -r requirements.txt`
4. `git lfs pull`
5. `python -m uvicorn astra.api:app --host 127.0.0.1 --port 8000 --reload`

Open `http://127.0.0.1:8000` in your browser.

### Build a local options index

The options CSV is large. On the first server start, ASTRA automatically builds a date-partitioned, compressed Parquet cache in the background under `data/cache/options_parquet`. Both dashboards show the indexing state and automatically unlock their contract selectors when the build finishes; no separate manual command is required. You can inspect progress and errors at `http://127.0.0.1:8000/api/index/status`. To trigger or retry a build, send `POST /api/index/build`. The builder writes a completion manifest containing the source file size and modification fingerprint; ASTRA only trusts the cache when that manifest matches the current CSV. Incomplete/stale caches are removed and rebuilt automatically. The cache is ignored by Git and stays on your machine. Remove `data/cache/options_parquet` to force a rebuild. Set `ASTRA_DATA_DIR` when the historical CSV files are stored outside the repository. You can still run `python scripts/build_option_index.py` manually when needed.

## Initial analysis filters

**The built-in strategy is RSI-only.** For a CE or PE option, the previous option RSI(14) must be <=30, the current confirmed option RSI must be >30, and the current option candle must be green (close > open). The same-strike, same-expiry opposite option RSI must be available and <=60; exactly 60 is allowed, while >60 blocks the entry. Missing or stale opposite-side RSI blocks the entry. NIFTY spot candles and their RSI are displayed as context only and never gate option entries.

NIFTY spot and option prices are shown as historical chart context. EMA, VWAP, MACD, Bollinger Bands, ADX, NIFTY trend, breakout, volume and OI are not entry or exit conditions. Candle-derived volume and OI may still be shown in the historical option-chain view as descriptive market data only.

The supplied candle files do not contain historical bid/ask, IV or option Greeks. The automatic backtest uses paired CE/PE OI, volume and premium RSI from actual minute candles and records the opposing-side RSI veto as an explicit rejection scenario. These fields are labelled unavailable and are not fabricated. Build the date-partitioned local cache with `python scripts/build_option_index.py` before using contract selection, option charts or backtests. The app intentionally refuses repeated scans against the unindexed 586 MB CSV. The cache is generated locally and must not be committed.

## Backtest scope and limitations

The single-contract endpoint and date-range engine use the RSI-30 reclaim entry and post-entry RSI management. The full position starts with the configured protective stop (20% below entry by default). When the selected option RSI reaches 50 after entry, that stop moves to the entry price for the full quantity. If price later returns to the entry-price stop before RSI reaches 60, the full position exits at cost-to-cost (before configured slippage/charges). If RSI reaches 60 first, the full position exits at that candle's close. There are no fixed price targets, partial bookings, runner targets or target-based trailing stops. Entries occur at the next option candle open after a complete signal, not at the signal candle close. A same-strike, same-expiry opposite CE/PE RSI at/above 60 vetoes the entry; if that paired RSI cannot be loaded, the system blocks the entry and records the reason.

Minute OHLC cannot reveal intrabar event ordering; if the active stop is touched in a candle where option RSI also closes at or above 60, the backtester applies the stop first to avoid optimistic lookahead. Slippage and charges default to zero and must be configured; statutory charges are not automatically calculated. NIFTY futures, stock options and equity instruments are not tradable. Live order routing is hard-disabled. Research/paper mode only.

## Automatic strike scan and rejection journal

`GET /api/backtest/auto-range` scans every mapped strike that has actual candle rows and the exact mapped expiry. It can scan CE, PE or both sides. Entries are determined only by option RSI-30 reclaim, a green option candle, and same-strike/same-expiry opposite RSI <=60. At most one trade per day is selected from RSI-valid candidates by nearest distance to daily ATM; this is a portfolio selection rule, not an indicator filter. Missing paired RSI, opposite RSI >60, red/dōji RSI-30 reclaim candles and missing contracts are recorded as rejection scenarios.

The dashboard period presets use available trading sessions: 1, 2, 3, 5 sessions (one trading week) or 21 sessions (approximately one trading month), anchored on the selected end date. Both fixed ATM-offset backtesting and automatic all-mapped-strike backtesting use this date window.

## API

- `GET /api/health`
- `GET /api/index/status` and `POST /api/index/build` (background options-index status and retry)
- `GET /api/dates`
- `GET /api/strikes?trade_date=YYYY-MM-DD&option_type=CE|PE`
- `GET /api/candles/spot?trade_date=YYYY-MM-DD`
- `GET /api/candles/option?trade_date=YYYY-MM-DD&instrument_key=...`
- `GET /api/analyze?trade_date=YYYY-MM-DD&instrument_key=...&side=CE|PE`
- `GET /api/backtest/contract?trade_date=...&instrument_key=...&side=CE|PE`
- `GET /api/backtest/range?start_date=...&end_date=...&option_type=CE|PE&strike_offset=0&min_option_premium=130&breakeven_rsi=50&exit_rsi=60`
- `GET /api/backtest/auto-range?start_date=...&end_date=...&option_type=BOTH&min_option_premium=130`
- `GET /api/chain/snapshot?trade_date=...&timestamp=...`
- `GET /api/research/walk-forward?start_date=...&end_date=...&option_type=CE|PE&train_months=3&test_months=1`
- TradingView scripts: `pine/ASTRA_NIFTY_Option_Tester_v6.pine` (1m) and `pine/ASTRA_NIFTY_Option_Tester_5m_v6.pine` (5m)
- `GET /api/capabilities`

## Rolling walk-forward research

`GET /api/research/walk-forward` performs rolling training/test folds. By default, it uses three calendar months of training to choose among three initial protective-stop percentages (15%, 20%, and 25%), then tests the selected stop on the following month. RSI 50 breakeven and RSI 60 exit remain fixed. It requires a minimum number of training trades and positive training evidence; otherwise that test fold is explicitly marked `NO_TRADE`. The out-of-sample folds are reported separately from training results. This is controlled parameter selection, not an autonomous AI that learns unbounded rules, and must not be treated as a profitability guarantee.

## TradingView Pine Script tester

`pine/ASTRA_NIFTY_Option_Tester_v6.pine` and `pine/ASTRA_NIFTY_Option_Tester_5m_v6.pine` are RSI-only TradingView Pine v6 strategies for one-minute and five-minute option charts. Both use RSI(14) upward cross from <=30 to >30 on a green selected-option candle, with the exact paired opposite option RSI available and <=60. Entries are at the confirmed signal candle close. The initial protective stop is 20% below entry by default; when option RSI reaches 50, the full-position stop moves to entry; when option RSI crosses 60, the full position exits. There are no EMA, VWAP, ADX, breakout, volume or OI entry filters and no partial price targets. Configure the actual same-strike, same-expiry opposite option symbol in the Pine input.

## Historical option-chain snapshot

`GET /api/chain/snapshot?trade_date=YYYY-MM-DD&timestamp=ISO-8601&expiry=YYYY-MM-DD` builds an as-of snapshot for the requested expiry. When expiry is omitted, ASTRA uses the exact expiry in the daily mapping. The dashboard passes the selected contract's expiry. It summarizes CE/PE open interest, the OI change since each contract's previous available candle, traded volume, OI/volume PCR, largest OI strikes and stale contracts. These are candle-derived fields, not live quotes. Historical bid/ask, IV and Greeks are unavailable in the source files.

## Dataset integrity audit

After `git lfs pull`, run `python scripts/audit_dataset.py`. The script checks option row totals, instrument/date coverage, duplicate instrument-timestamp pairs, OHLC anomalies, unknown instrument keys and expected-vs-actual per-day contract coverage. It writes a JSON report under `data/cache/audits/` by default. The audit deliberately does not invent missing candles from weekday calendars or treat the run-summary JSON as raw-data proof.

Regimes reported by the current filter are `BULLISH`, `BEARISH`, `SIDEWAYS`, `VOLATILITY_EXPANSION`, `TRANSITION`, and `WARMING_UP`. Metrics and filter reasons are returned alongside the signal.

## Tests

Run `python -m compileall -q astra scripts` and `python -m pytest -q`.
