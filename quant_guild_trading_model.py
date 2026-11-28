"""
Quant Guild-inspired trading model — SPY fear-reversion, long-only.

Inspiration (not a copy) from romanmichaelpaolucci/Quant-Guild-Library:
  * 46 modules, foundations -> Black-Scholes / Monte Carlo -> Kelly, AI sizing
    -> Interactive Brokers production tools.
  * Module 34 "How to Trade with an Edge": SPY + VIX data via IB, quantile
    return analysis, Monte Carlo validation. Its core edge here is the
    SPY-VIX relationship: high-VIX regimes have much higher forward SPY
    returns than low-VIX regimes (fear mean-reverts).
  * Modules 21 / 24: Kalman filters for mean reversion — the "mean" moves,
    so estimate a latent, time-varying mean instead of a static average.
  * Kelly modules: size by edge, then use only a fraction of full Kelly,
    because Kelly is brutally sensitive to a mis-estimated edge.
  * Backtesting-pitfalls module: no look-ahead, costs charged, in-sample /
    out-of-sample split reported separately, neighbouring parameters checked.

THIS IS NOT FINANCIAL ADVICE AND NOT A LIVE TRADING SYSTEM.
Paper-trade it first. Past backtest returns do not predict future returns.

Model, in one paragraph
-----------------------
Trade SPY daily, long-only, cash otherwise. At each close, compute a
Kalman-filtered latent log-price and its z-score, plus the VIX regime.
Enter long the NEXT day if either:
  (a) VIX >= 25  (fear regime — Quant Guild's SPY-VIX edge), or
  (b) z <= -1.5  (SPY oversold vs. its Kalman mean).
Do not enter if VIX >= 45 (panic / possible trend continuation).
Exit the NEXT day after: z >= 0 (reverted to the mean), 10 trading days
(time stop — the edge decays), or VIX >= 45.

Position sizing
---------------
1. Volatility target: size = clip(0.20 / realised_20d_vol_annualised, 0.5, 1.0)
   — smaller when realised vol is high, but never below 0.5: for this
   specific edge the largest rebounds happen on high-vol days, so sizing
   all the way down on those days would throw the edge away.
2. Half-Kelly cap, floored: from the *last 50 past trades only* (never
   future trades), Kelly f = p - (1-p)/b, where p = past win rate and
   b = avg win / avg loss. Cap size at max(0.5 * f, 0.5). The floor matters:
   a cumulative Kelly estimate can hit 0 after a losing streak and then
   lock the model out forever (no new trades to update the estimate).
   A rolling window + floor avoids that dead lock.

Backtest honesty rules built in
-------------------------------
* Every signal uses only data available at that close; the position is
  applied to the NEXT day's return (signal.shift(1) logic, implemented
  explicitly in the loop).
* 3 bps charged per unit of position change (spread + commission proxy).
* Metrics are reported for the full period AND for 2015-2021 vs 2022+,
  so a strategy that only worked in one regime is visible.
* Buy-and-hold SPY is reported alongside — this model is a tactical
  sleeve (invested ~15% of days), not an all-in replacement for buy-hold.

Usage
-----
    pip install yfinance pandas numpy
    python quant_guild_trading_model.py
    # optional: python quant_guild_trading_model.py --start 2018-01-01
"""

import argparse
import numpy as np
import pandas as pd


# ---------------------------------------------------------------- parameters
ENTRY_VIX = 25.0       # fear-regime entry
PANIC_VIX = 45.0       # do not enter / exit above this
ENTRY_Z = -1.5         # oversold vs Kalman mean
EXIT_Z = 0.0           # reverted to mean
MAX_HOLD_DAYS = 10
ROLLING_Z_DAYS = 60
REALISED_VOL_DAYS = 20
VOL_TARGET = 0.20      # 20% annualised vol target
COST_PER_TURNOVER = 0.0003  # 3 bps
KALMAN_Q = 1e-4        # process variance (how fast the latent mean moves)
KALMAN_R = 2e-4        # observation variance


# ---------------------------------------------------------------- data
def load(symbol, start, end):
    import yfinance as yf

    raw = yf.download(symbol, start=start, end=end, auto_adjust=True,
                      progress=False)
    close = raw["Close"]
    if isinstance(close, pd.DataFrame):
        close = close.iloc[:, 0]
    close.name = symbol
    return close


# ---------------------------------------------------------------- Kalman filter
def kalman_log_mean(log_price, q=KALMAN_Q, r=KALMAN_R):
    """1-D Kalman filter for a latent log-price. Point-in-time only:
    filtered[i] uses log_price[0..i] and nothing later."""
    out = np.empty_like(log_price, dtype=float)
    x = log_price[0]
    p = 1.0
    for i, y in enumerate(log_price):
        p_pred = p + q
        k = p_pred / (p_pred + r)          # Kalman gain
        x = x + k * (y - x)
        p = (1.0 - k) * p_pred
        out[i] = x
    return out


def half_kelly_cap(past_trade_returns):
    """Half-Kelly cap from the last 50 past trades only, floored at 0.5.
    Returns 1.0 until we have enough history to estimate an edge at all.
    The floor prevents a zero-lock: a cumulative estimate that hits 0
    would otherwise stop all future trades, so it could never recover."""
    if len(past_trade_returns) < 20:
        return 1.0
    arr = np.asarray(past_trade_returns[-50:])
    wins = arr[arr > 0]
    losses = arr[arr < 0]
    if len(wins) == 0 or len(losses) == 0:
        return 0.5
    p = len(wins) / len(arr)
    b = wins.mean() / abs(losses.mean())
    kelly = p - (1.0 - p) / b if b > 0 else 0.0
    return float(np.clip(max(0.5 * kelly, 0.5), 0.5, 1.0))


# ---------------------------------------------------------------- backtest
def backtest(df, overlay=False):
    """df must have columns: spy, vix. Returns (daily strategy returns,
    positions, trade log). Signals at close t are traded on day t+1.
    overlay=True keeps a 1.0 SPY core holding at all times and adds the
    tactical position on top — the honest way to use a low-exposure
    tactical signal, instead of sitting in cash 83% of the time."""
    log_price = np.log(df["spy"].to_numpy(dtype=float))
    filt = kalman_log_mean(log_price)
    resid = pd.Series(log_price - filt, index=df.index)
    z = (resid / resid.rolling(ROLLING_Z_DAYS).std()).to_numpy()
    vix = df["vix"].to_numpy(dtype=float)
    spy_ret = df["spy"].pct_change().to_numpy(dtype=float)
    realised_vol = (
        pd.Series(spy_ret, index=df.index)
        .rolling(REALISED_VOL_DAYS).std().to_numpy() * np.sqrt(252)
    )

    n = len(df)
    position = np.zeros(n)
    base = 1.0 if overlay else 0.0
    pos = 0.0
    hold = 0
    trade_start = None
    trade_pnl = 0.0
    past_trades = []
    trades = []

    for i in range(1, n):
        # Yesterday's close is the latest information we may act on.
        zi, vi, vol_i = z[i - 1], vix[i - 1], realised_vol[i - 1]

        if pos == 0.0:
            if (vi >= ENTRY_VIX or zi <= ENTRY_Z) and vi < PANIC_VIX \
                    and not np.isnan(zi) and not np.isnan(vol_i):
                vol_size = float(np.clip(VOL_TARGET / vol_i, 0.5, 1.0))
                size = min(vol_size, half_kelly_cap(past_trades))
                if size > 0:
                    pos = size
                    hold = 1
                    trade_start = df.index[i]
                    trade_pnl = 0.0
        else:
            hold += 1
            if zi >= EXIT_Z or hold >= MAX_HOLD_DAYS or vi >= PANIC_VIX \
                    or np.isnan(zi):
                trades.append((trade_start, df.index[i - 1], trade_pnl))
                past_trades.append(trade_pnl)
                pos, hold = 0.0, 0

        position[i] = base + pos
        if pos > 0 and not np.isnan(spy_ret[i]):
            # Per-unit trade return (not scaled by size) — this is what
            # the Kelly win/loss estimate must be based on.
            trade_pnl += spy_ret[i]

    if pos > 0:  # close an open trade at the end for the log
        trades.append((trade_start, df.index[-1], trade_pnl))
        past_trades.append(trade_pnl)

    gross = np.where(np.isnan(spy_ret), 0.0, spy_ret) * position
    turnover = np.abs(np.diff(position, prepend=0.0))
    net = gross - turnover * COST_PER_TURNOVER
    strat = pd.Series(net, index=df.index)
    return strat, pd.Series(position, index=df.index), trades


def metrics(r):
    r = r.dropna()
    if len(r) == 0 or r.std() == 0:
        return {}
    cum = (1 + r).prod() - 1
    ann = r.mean() * 252
    vol = r.std() * np.sqrt(252)
    curve = (1 + r).cumprod()
    dd = (curve / curve.cummax() - 1).min()
    return {
        "cum_return": cum, "ann_return": ann, "ann_vol": vol,
        "sharpe": ann / vol, "max_drawdown": dd,
    }


def fmt(m):
    if not m:
        return "n/a"
    return (f"cum {m['cum_return']:.1%} | ann {m['ann_return']:.1%} | "
            f"vol {m['ann_vol']:.1%} | Sharpe {m['sharpe']:.2f} | "
            f"maxDD {m['max_drawdown']:.1%}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2015-01-01")
    ap.add_argument("--end", default="2026-10-28")
    args = ap.parse_args()

    df = pd.DataFrame({
        "spy": load("SPY", args.start, args.end),
        "vix": load("^VIX", args.start, args.end),
    }).dropna()
    # Warm-up: Kalman + 60d z window need history before signals are real.
    df = df.iloc[60:]

    strat, position, trades = backtest(df)
    strat_overlay, _, _ = backtest(df, overlay=True)
    buy_hold = df["spy"].pct_change().fillna(0.0)

    print(f"Data: {df.index[0].date()} to {df.index[-1].date()} "
          f"({len(df)} trading days)")
    print(f"Strategy (full):      {fmt(metrics(strat))}")
    print(f"  2015-2021:          {fmt(metrics(strat[strat.index < '2022-01-01']))}")
    print(f"  2022+:              {fmt(metrics(strat[strat.index >= '2022-01-01']))}")
    print(f"Buy-and-hold SPY:     {fmt(metrics(buy_hold))}")
    print(f"Core + overlay:       {fmt(metrics(strat_overlay))}")
    print(f"  (1.0x SPY always + tactical position on signal days)")
    print(f"Trades: {len(trades)} | days invested: "
          f"{(position > 0).mean():.0%} | avg position when invested: "
          f"{position[position > 0].mean():.2f}")
    if trades:
        pnls = np.array([t[2] for t in trades])
        print(f"Trade win rate: {(pnls > 0).mean():.0%} | "
              f"avg trade PnL: {pnls.mean():.2%} | "
              f"best / worst trade: {pnls.max():.1%} / {pnls.min():.1%}")
    strat.to_csv("quant_guild_backtest_equity.csv")
    print("Daily strategy returns saved to quant_guild_backtest_equity.csv")


if __name__ == "__main__":
    main()
