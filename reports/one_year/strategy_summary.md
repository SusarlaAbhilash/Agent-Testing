# ASTRA NIFTY one-year exhaustive backtest

**Data period:** 2025-11-26 to 2026-11-25 (247 mapped sessions)
**Option candles:** 4,080,650 indexed rows; **contracts:** 3,210

## Results — all qualifying signals across mapped contracts

| Metric | Result |
|---|---:|
| Completed trades | 0 |
| Winning trades | 0 |
| Losing trades | 0 |
| Breakeven trades | 0 |
| Win rate (%) | None |
| Gross P&L (₹) | 0.0 |
| Net P&L (₹) | 0.0 |
| Profit factor | None |
| Average P&L / trade (₹) | None |
| Maximum drawdown (₹) | 0.0 |
| Maximum concurrent positions | 0 |
| Peak option premium deployed (₹) | 0.0 |

## Existing ASTRA one-trade-per-day selection rule

| Metric | Result |
|---|---:|
| Selected trades | 0 |
| Winning trades | 0 |
| Losing trades | 0 |
| Breakeven trades | 0 |
| Win rate (%) | None |
| Gross P&L (₹) | 0.0 |
| Net P&L (₹) | 0.0 |
| Profit factor | None |
| Maximum drawdown (₹) | 0.0 |

## Important methodology notes

- The exhaustive table evaluates every qualifying one-minute entry signal on every mapped strike with actual data. It keeps at most one open position per individual contract but permits trades on different strikes to overlap.
- The one-trade-per-day result is a separate constrained reference and uses the same daily ATM / relative-volume / OI ranking as ASTRA's existing automatic backtest.
- P&L uses actual historical lot sizes and the selected lot count. Unless otherwise stated, this run uses zero slippage and zero charges; therefore P&L is before brokerage, exchange charges, STT, GST and other statutory costs.
- A position is entered at the next option candle open. When an active stop and RSI exit are both possible in one candle, the stop is evaluated first because one-minute OHLC cannot establish intrabar event ordering.
- Win rate = winning trades divided by all completed trades; breakeven trades remain in the denominator.
- These are historical paper-replay results, not a forecast or a guarantee of future returns.

## Output files

- `trade_journal_all_signals.csv`: every executed trade with date, side, strike, expiry, signal, entry, exit, price and P&L.
- `trade_journal_one_trade_per_day.csv`: selected trade for the existing one-per-day rule.
- `daily_summary_all_signals.csv`: all 247 mapped sessions, including zero-trade days.
- `daily_trade_summary.csv`: trade results by date.
- `strike_summary.csv`: results by side, strike and expiry.
- `side_summary.csv` and `monthly_summary.csv`: CE/PE and month breakdown.
- `signal_audit_by_contract_day.csv`: every mapped contract/day scan counts and rejected signal categories.
- `skipped_days.csv`: sessions excluded due to missing source rows or mapping.
