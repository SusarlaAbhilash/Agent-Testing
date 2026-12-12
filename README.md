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

The options CSV is large. Run `python scripts/build_option_index.py` once after `git lfs pull`. This creates a date-partitioned, compressed Parquet cache under `data/cache/options_parquet`. The contract selector, option charts and backtest endpoints require this cache to avoid repeatedly scanning the 586 MB CSV. The builder writes a completion manifest containing the source file size and modification fingerprint; ASTRA only trusts the cache when that manifest matches the current CSV. The cache is ignored by Git and stays on your machine. Remove `data/cache/options_parquet` to rebuild. Set `ASTRA_DATA_DIR` when the historical CSV files are stored outside the repository.

## Initial analysis filters

The first signal filter checks NIFTY EMA 5/20 direction, a basis-adjusted futures VWAP proxy, a close outside the previous 20-candle high/low, 1-minute and completed 5-minute RSI, selected-option EMA/RSI momentum, relative volume and positive OI change. A sideways/weak-trend regime blocks entries. Missing checks result in `NO_TRADE`.

The NIFTY spot index CSV reports zero volume in the inspected sample, so its own volume-weighted VWAP is unavailable. The current implementation derives a **spot-equivalent VWAP proxy** by adjusting nearest-expiry futures session VWAP by the same-timestamp spot/futures basis. Futures are used only as an analytical input, never as a tradable ASTRA instrument. This proxy must be independently validated before relying on it in strategy research.

The supplied candle files do not contain historical bid/ask, IV or option Greeks. These fields are labelled unavailable and are not fabricated. Build the date-partitioned local cache with `python scripts/build_option_index.py` before using contract selection, option charts or backtests. The app intentionally refuses repeated scans against the unindexed 586 MB CSV. The cache is generated locally and must not be committed.

## Backtest scope and limitations

The single-contract endpoint and date-range engine share the same no-lookahead entry and exit logic. Both require full NIFTY/option confirmation, enter at the next candle open after a signal, and support two-lot scale-out (one lot at +10 option points), runner activation at +20 points, five-point trailing ratchets, configurable stop loss and MFE/MAE. The date-range endpoint resolves the daily ATM-relative strike and exact mapped expiry for each session, checks actual option candles and reads the historical lot size from the manifest. It permits at most one trade per day and uses the first complete signal. Costs/slippage are configurable on range replays; the single-contract quick replay is gross-only. If trailing is enabled, the second lot remains open after +20 points and the stop ratchets in five-point increments.

Minute OHLC cannot reveal intrabar event ordering; if a stop and target are both touched in the same one-minute candle, the backtester assumes the stop occurs first. Slippage and charges default to zero and must be configured; statutory charges are not automatically calculated. NIFTY futures, stock options and equity instruments are not tradable. Live order routing is hard-disabled. Research/paper mode only.

## API

- `GET /api/health`
- `GET /api/dates`
- `GET /api/strikes?trade_date=YYYY-MM-DD&option_type=CE|PE`
- `GET /api/candles/spot?trade_date=YYYY-MM-DD`
- `GET /api/candles/option?trade_date=YYYY-MM-DD&instrument_key=...`
- `GET /api/analyze?trade_date=YYYY-MM-DD&instrument_key=...&side=CE|PE`
- `GET /api/backtest/contract?trade_date=...&instrument_key=...&side=CE|PE`
- `GET /api/backtest/range?start_date=...&end_date=...&option_type=CE|PE&strike_offset=0`
- `GET /api/chain/snapshot?trade_date=...&timestamp=...`
- `GET /api/research/walk-forward?start_date=...&end_date=...&option_type=CE|PE&train_months=3&test_months=1`
- TradingView scripts: `pine/ASTRA_NIFTY_Option_Tester_v6.pine` (1m) and `pine/ASTRA_NIFTY_Option_Tester_5m_v6.pine` (5m)
- `GET /api/capabilities`

## Rolling walk-forward research

`GET /api/research/walk-forward` performs rolling training/test folds. By default, it uses three calendar months of training to choose among a small, fixed set of stop/target/trailing configurations, then tests the selected configuration on the following month. It requires a minimum number of training trades and positive training evidence; otherwise that test fold is explicitly marked `NO_TRADE`. The out-of-sample folds are reported separately from training results. This is controlled parameter selection, not an autonomous AI that learns unbounded rules, and must not be treated as a profitability guarantee.

## TradingView Pine Script tester

`pine/ASTRA_NIFTY_Option_Tester_v6.pine` is a TradingView Pine v6 strategy for a one-minute NIFTY CE or PE option chart; `pine/ASTRA_NIFTY_Option_Tester_5m_v6.pine` is a separate version for a five-minute option chart. It checks NIFTY 1-minute direction plus the prior completed 5-minute context, option premium EMA/RSI and relative volume, breakout confirmation, sideways filtering, two-stage exits and the runner trail. Add the appropriate version through TradingView Pine Editor and apply it to the corresponding one-minute or five-minute option chart; select CE or PE to match that chart. This standalone Pine tester cannot read the historical multi-strike Upstox dataset or reliably supply historical options-chain OI, bid/ask, IV or Greeks, so it explicitly does not include those chain filters. Use the ASTRA Python dataset engine for the candle-derived OI/volume chain research.

## Historical option-chain snapshot

`GET /api/chain/snapshot?trade_date=YYYY-MM-DD&timestamp=ISO-8601&expiry=YYYY-MM-DD` builds an as-of snapshot for the requested expiry. When expiry is omitted, ASTRA uses the exact expiry in the daily mapping. The dashboard passes the selected contract's expiry. It summarizes CE/PE open interest, the OI change since each contract's previous available candle, traded volume, OI/volume PCR, largest OI strikes and stale contracts. These are candle-derived fields, not live quotes. Historical bid/ask, IV and Greeks are unavailable in the source files.

## Dataset integrity audit

After `git lfs pull`, run `python scripts/audit_dataset.py`. The script checks option row totals, instrument/date coverage, duplicate instrument-timestamp pairs, OHLC anomalies, unknown instrument keys and expected-vs-actual per-day contract coverage. It writes a JSON report under `data/cache/audits/` by default. The audit deliberately does not invent missing candles from weekday calendars or treat the run-summary JSON as raw-data proof.

Regimes reported by the current filter are `BULLISH`, `BEARISH`, `SIDEWAYS`, `VOLATILITY_EXPANSION`, `TRANSITION`, and `WARMING_UP`. Metrics and filter reasons are returned alongside the signal.

## Tests

Run `python -m compileall -q astra scripts` and `python -m pytest -q`.
