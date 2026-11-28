# SPY Fear-Reversion Trading Model

Quant Guild-inspired, long-only SPY trading model. Kalman-filtered latent
mean + VIX regime filter + half-Kelly sizing.

**This is not financial advice and not a live trading system.**
Paper-trade it first. Past backtest returns do not predict future returns.
The model files here are backtest-only — they do not place orders or
connect to a broker.

## Files

- `quant_guild_trading_model.py` — the model and backtest. Entry point: `main()`
- `signal_checker.py` — daily post-close signal checker (STAY FLAT / ENTER / HOLD / EXIT)
- `monte_carlo_sim.py` — Monte Carlo simulation of the strategy vs buy-and-hold SPY

## Model in brief

Trade SPY daily, long-only, cash otherwise. At each close, compute a
Kalman-filtered latent log-price and its z-score, plus the VIX regime.

Enter long the next day if:
- VIX >= 25 (fear regime), or
- z <= -1.5 (SPY oversold vs its Kalman mean)

Do not enter if VIX >= 45. Exit the next day after z >= 0, 10 trading days,
or VIX >= 45.

Position sizing: volatility target clipped to [0.5, 1.0], capped by a
half-Kelly estimate from the last 50 past trades only, floored at 0.5.

## Backtest (2015-03-31 to 2026-10-27, 2,912 trading days)

- Tactical alone: 2.0% ann, Sharpe 0.36, maxDD -8.2%, 218 trades, 70% win rate, invested 17% of days
- Buy-and-hold SPY: 14.6% ann, Sharpe 0.83, maxDD -33.7%
- Core + overlay (1.0x SPY always + tactical): 16.6% ann, vol 21.2%, maxDD -38.4%, Sharpe 0.78

Buy-and-hold beat the tactical sleeve outright. Use this as a tactical
sleeve, not a buy-hold replacement.

Honesty notes: signals use only data available at that close and are
applied to the next day's return. 3 bps charged per unit of position
change. The backtest credits the full next-day close-to-close return;
real execution after a close signal would buy at the next morning's
open and miss the overnight gap, so real returns will likely be
somewhat lower.

## Monte Carlo

`monte_carlo_sim.py` runs 10,000 random paths from the recorded backtest
stats (GBM mode, no download needed) and can also bootstrap real daily
returns from `quant_guild_backtest_equity.csv`.

Example, $10, 1 year, 10,000 paths:
- Tactical: median $10.19, 5th $9.30, 95th $11.17, P(loss) 37%
- Buy-and-hold SPY: median $11.45, 5th $8.53, 95th $15.35, P(loss) 23%

Monte Carlo is not a prediction — it shows the spread if the future
looked statistically like the past.

## Usage

```bash
pip install yfinance pandas numpy
python quant_guild_trading_model.py
python monte_carlo_sim.py --capital 10 --years 1 --sims 10000
python monte_carlo_sim.py --mode bootstrap --returns-csv quant_guild_backtest_equity.csv --capital 1000 --years 1
```

Run the signal checker after the close — intraday rows are not final closes:

```bash
python signal_checker.py
```

## Inspiration

Inspired by (not a copy of) romanmichaelpaolucci/Quant-Guild-Library:
Module 34 SPY + VIX edge, Modules 21/24 Kalman filters, Kelly sizing
modules, and the backtesting-pitfalls module.
