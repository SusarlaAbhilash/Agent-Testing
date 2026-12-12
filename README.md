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

The signal filter checks NIFTY EMA 5/20 direction, a basis-adjusted futures VWAP proxy, a close outside the previous 20-candle high/low, 1-minute and completed 5-minute RSI, selected-option EMA and a cross up through option RSI 30 from below, relative volume and positive OI change. A same-strike, same-expiry opposite-side option RSI at/above 60 vetoes the setup. Missing paired-option RSI data blocks the entry rather than assuming the check passed. A sideways/weak-trend regime blocks entries.

The NIFTY spot index CSV reports zero volume in the inspected sample, so its own volume-weighted VWAP is unavailable. The current implementation derives a **spot-equivalent VWAP proxy** by adjusting nearest-expiry futures session VWAP by the same-timestamp spot/futures basis. Futures are used only as an analytical input, never as a tradable ASTRA instrument. This proxy must be independently validated before relying on it in strategy research.

The supplied candle files do not contain historical bid/ask, IV or option Greeks. The automatic backtest uses paired CE/PE OI, volume and premium RSI from actual minute candles and records the opposing-side RSI veto as an explicit rejection scenario. These fields are labelled unavailable and are not fabricated. Build the date-partitioned local cache with `python scripts/build_option_index.py` before using contract selection, option charts or backtests. The app intentionally refuses repeated scans against the unindexed 586 MB CSV. The cache is generated locally and must not be committed.

## Backtest scope and limitations

The single-contract endpoint and date-range engine use the RSI-30 reclaim entry and post-entry RSI management. The full position starts with the configured protective stop (20% below entry by default). When the selected option RSI reaches 50 after entry, that stop moves to the entry price for the full quantity. If price later returns to the entry-price stop before RSI reaches 60, the full position exits at cost-to-cost (before configured slippage/charges). If RSI reaches 60 first, the full position exits at that candle's close. There are no fixed price targets, partial bookings, runner targets or target-based trailing stops. Entries occur at the next option candle open after a complete signal, not at the signal candle close. A same-strike, same-expiry opposite CE/PE RSI at/above 60 vetoes the entry; if that paired RSI cannot be loaded, the system blocks the entry and records the reason.

Minute OHLC cannot reveal intrabar event ordering; if the active stop is touched in a candle where option RSI also closes at or above 60, the backtester applies the stop first to avoid optimistic lookahead. Slippage and charges default to zero and must be configured; statutory charges are not automatically calculated. NIFTY futures, stock options and equity instruments are not tradable. Live order routing is hard-disabled. Research/paper mode only.

## Automatic strike scan and rejection journal

`GET /api/backtest/auto-range` scans every strike listed in the selected day's ATM mapping, restricted to contracts with actual candle rows and the exact mapped expiry. It can scan CE, PE or both sides. The app checks the opposite option at the same strike and expiry. By default, the option premium must be at least ₹130 at the next-candle entry open; this is a premium-price filter, not a NIFTY strike-price filter. At most one trade per trading day is selected: nearest to ATM, then highest relative volume, then highest OI. Rejected setups are reported with the date, timestamp, side, strike, selected and opposite RSI, premium and rejection reason where those values are available. The automatic scan does not fabricate strikes or missing candles.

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

`pine/ASTRA_NIFTY_Option_Tester_v6.pine` is a TradingView Pine v6 strategy for a one-minute NIFTY CE or PE option chart; `pine/ASTRA_NIFTY_Option_Tester_5m_v6.pine` is a separate version for a five-minute option chart. It checks NIFTY 1-minute direction plus the prior completed 5-minute context, option premium EMA/RSI and relative volume, breakout confirmation, sideways filtering, the RSI-50 cost-to-cost stop and RSI-60 full-position exit. Add the appropriate version through TradingView Pine Editor and apply it to the corresponding one-minute or five-minute option chart; select CE or PE to match that chart. Both Pine testers use RSI-30 reclaim entry, an initial protective stop that moves to entry when option RSI reaches 50, and a full-position exit when option RSI reaches 60. There are no price targets, partial exits or target-based trails. They allow a manual input for the opposite same-strike option symbol; select the correct opposite CE/PE contract in the strategy settings for the paired RSI veto. Pine cannot scan the Python app's full multi-strike Upstox dataset, so automatic mapped-strike scans and complete rejection journals are available in the Python dashboard. Use the ASTRA Python dataset engine for the candle-derived OI/volume chain research.

## Historical option-chain snapshot

`GET /api/chain/snapshot?trade_date=YYYY-MM-DD&timestamp=ISO-8601&expiry=YYYY-MM-DD` builds an as-of snapshot for the requested expiry. When expiry is omitted, ASTRA uses the exact expiry in the daily mapping. The dashboard passes the selected contract's expiry. It summarizes CE/PE open interest, the OI change since each contract's previous available candle, traded volume, OI/volume PCR, largest OI strikes and stale contracts. These are candle-derived fields, not live quotes. Historical bid/ask, IV and Greeks are unavailable in the source files.

## Dataset integrity audit

After `git lfs pull`, run `python scripts/audit_dataset.py`. The script checks option row totals, instrument/date coverage, duplicate instrument-timestamp pairs, OHLC anomalies, unknown instrument keys and expected-vs-actual per-day contract coverage. It writes a JSON report under `data/cache/audits/` by default. The audit deliberately does not invent missing candles from weekday calendars or treat the run-summary JSON as raw-data proof.

Regimes reported by the current filter are `BULLISH`, `BEARISH`, `SIDEWAYS`, `VOLATILITY_EXPANSION`, `TRANSITION`, and `WARMING_UP`. Metrics and filter reasons are returned alongside the signal.

## Tests

Run `python -m compileall -q astra scripts` and `python -m pytest -q`.
