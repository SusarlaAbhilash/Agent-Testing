# ASTRA — one-year RSI-only NIFTY option backtest

**Data period:** 2025-11-26 to 2026-11-25 (247 mapped sessions)
**Source option candles:** 4,080,650; **mapped contract sessions scanned:** 10,374

## RSI-only result

| Metric | Result |
|---|---:|
| Trades | 17759 |
| Wins | 4495 |
| Losses | 5483 |
| Breakeven | 7781 |
| Win rate | 25.31% |
| Gross P&L | ₹3,003,508.62 |
| Net P&L | ₹3,003,508.62 |
| Profit factor | 1.33 |
| Expectancy / trade | 169.13 |
| Max drawdown | ₹-439,911.94 |
| Max concurrent positions | 28 |
| Peak option premium deployed | ₹1,247,181.00 |

## Signal audit

- RSI-30 upward crosses: 56,421
- Green candle crosses: 52,478
- Entries passing opposite RSI <=60: 23,151
- Executed trades: 17,759
- Missing paired RSI: 12
- Opposite RSI >60 on green RSI-30 crosses: 29,315

## Rules

- Entry: option RSI(14) crosses from <=30 to >30; same option candle is green; same strike and expiry opposite CE/PE RSI is available and <=60.
- No EMA, VWAP, NIFTY trend, breakout, ADX, volume, OI or premium threshold is used.
- Entry at signal candle close; initial stop 20.0% below entry; RSI 50.0 moves stop to entry from next candle; RSI cross 60.0 exits at candle close.
- Wilder RSI state is carried across days for each instrument. Uses historical contract lot sizes.
- Slippage and charges are zero unless supplied; brokerage and statutory costs are not included.
- A touched active stop is prioritized over a close-based RSI exit in the same minute.

## Output files

- trade_journal_rsi_only.csv: entry/exit time, strike, side, expiry, price and P&L.
- daily_summary_rsi_only.csv: every mapped session, including no-trade days.
- strike_summary_rsi_only.csv: side/strike/expiry performance.
- side_summary_rsi_only.csv and monthly_summary_rsi_only.csv: side/month results.
- signal_audit_rsi_only.csv: RSI cross, green candle, opposite RSI, eligibility and execution counts.
