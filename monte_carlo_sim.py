"""
Monte Carlo sim for trading — SPY fear-reversion model vs buy-and-hold SPY.

What this does
--------------
Runs many random future paths and shows the *distribution* of outcomes,
not a single prediction. For each path it compounds daily returns for
`years` x 252 trading days, starting from `capital`.

Two modes:
  1. gbm (default, no download needed):
     Daily returns drawn from a Normal distribution whose mean/vol are
     backed out from the recorded backtest:
       tactical:  ann 2.0%, Sharpe 0.36  -> vol ~5.6%
       buy-hold:  ann 14.6%, Sharpe 0.83 -> vol ~17.6%
       core+overlay: ann 16.6%, Sharpe 0.78 -> vol ~21.3%
     This is the Quant Guild Module 34 idea — Monte Carlo validation —
     applied to the strategy's own summary stats.

  2. bootstrap (--returns-csv quant_guild_backtest_equity.csv):
     Resamples the *actual* daily strategy returns from a real backtest
     run, with replacement. This is more honest than GBM because the
     tactical strategy is invested only ~17% of days, so most daily
     returns are exactly 0, and the rest are fat-tailed. Use this mode
     when you have the CSV — run the main model first on a machine
     with yfinance installed:
         python quant_guild_trading_model.py
     That writes quant_guild_backtest_equity.csv in the same folder.

THIS IS NOT FINANCIAL ADVICE AND NOT A LIVE TRADING SYSTEM.
Monte Carlo does NOT predict the future. It shows what *could* happen
if the future looked statistically like the past — same mean, same vol,
no crashes, no regime changes, no costs beyond what is already in the
backtest. Real returns have fat tails, volatility clustering, and
regime shifts that a Normal model understates. Past backtest returns
do not predict future returns.

Usage
-----
    python monte_carlo_sim.py
    python monte_carlo_sim.py --capital 10 --years 1 --sims 10000
    python monte_carlo_sim.py --capital 1000 --years 5 --sims 10000
    python monte_carlo_sim.py --mode bootstrap --returns-csv quant_guild_backtest_equity.csv --capital 1000 --years 1
    python monte_carlo_sim.py --seed 123 --save-curves monte_carlo_curves.csv
"""

import argparse
import numpy as np
import pandas as pd


# Recorded backtest stats, 2015-03-31 to 2026-10-27, from
# quant_guild_trading_model.py. See its docstring for the full backtest.
# ann_vol is backed out as ann_return / Sharpe.
STRATEGIES = {
    "tactical": {"ann_return": 0.020, "ann_vol": 0.020 / 0.36},
    "buy_hold": {"ann_return": 0.146, "ann_vol": 0.146 / 0.83},
    "core_overlay": {"ann_return": 0.166, "ann_vol": 0.166 / 0.78},
}

TRADING_DAYS = 252


def max_drawdown(equity_curve):
    """Max peak-to-trough drawdown for one equity curve (array, starting at 1.0)."""
    peak = np.maximum.accumulate(equity_curve)
    dd = equity_curve / peak - 1.0
    return dd.min()


def summarise(final_values, max_dds, capital, label):
    """Print percentiles, probability of loss, and drawdown stats."""
    final_values = np.asarray(final_values)
    max_dds = np.asarray(max_dds)
    total_ret = final_values / capital - 1.0
    p = np.percentile(final_values, [5, 25, 50, 75, 95])
    print(f"\n{label} — starting ${capital:,.2f}")
    print(f"  final value:  median ${p[2]:,.2f} | "
          f"5th ${p[0]:,.2f} | 25th ${p[1]:,.2f} | "
          f"75th ${p[3]:,.2f} | 95th ${p[4]:,.2f}")
    print(f"  mean final:   ${final_values.mean():,.2f} | "
          f"mean return: {total_ret.mean():.1%}")
    print(f"  P(loss):      {(final_values < capital).mean():.1%} "
          f"| P(down >20%): {(total_ret < -0.20).mean():.1%} "
          f"| P(up >20%): {(total_ret > 0.20).mean():.1%}")
    print(f"  max drawdown: median {np.median(max_dds):.1%} | "
          f"95th pct {np.percentile(max_dds, 5):.1%} "
          f"(95th pct = 5th percentile, i.e. worse than this only 5% of paths)")


def run_gbm(capital, days, sims, rng):
    """Vectorised Normal-return simulation for all three strategies."""
    results = {}
    for label, stats in STRATEGIES.items():
        mu_daily = stats["ann_return"] / TRADING_DAYS
        sigma_daily = stats["ann_vol"] / np.sqrt(TRADING_DAYS)
        # (sims, days) daily returns, then compound.
        rets = rng.normal(mu_daily, sigma_daily, size=(sims, days))
        curves = capital * np.cumprod(1.0 + rets, axis=1)
        # Prepend starting capital so drawdown includes day 0.
        curves_full = np.concatenate(
            [np.full((sims, 1), capital), curves], axis=1
        )
        peak = np.maximum.accumulate(curves_full, axis=1)
        dd = (curves_full / peak - 1.0).min(axis=1)
        results[label] = (curves[:, -1], dd, curves)
    return results


def run_bootstrap(capital, days, sims, rng, daily_returns):
    """Resample actual daily returns with replacement.

    daily_returns: 1-D array of realised daily strategy returns.
    Only the tactical strategy can be bootstrapped this way — buy-hold
    needs its own return series, so in bootstrap mode we report
    tactical only and note that in the output.
    """
    daily_returns = np.asarray(daily_returns, dtype=float)
    daily_returns = daily_returns[np.isfinite(daily_returns)]
    if len(daily_returns) < 100:
        raise ValueError(
            f"need at least 100 daily returns for bootstrap, got {len(daily_returns)}"
        )
    idx = rng.integers(0, len(daily_returns), size=(sims, days))
    rets = daily_returns[idx]
    curves = capital * np.cumprod(1.0 + rets, axis=1)
    curves_full = np.concatenate([np.full((sims, 1), capital), curves], axis=1)
    peak = np.maximum.accumulate(curves_full, axis=1)
    dd = (curves_full / peak - 1.0).min(axis=1)
    return {"tactical (bootstrap)": (curves[:, -1], dd, curves)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--capital", type=float, default=1000.0,
                    help="starting capital in dollars (default 1000)")
    ap.add_argument("--years", type=float, default=1.0,
                    help="horizon in years, 252 trading days per year (default 1)")
    ap.add_argument("--sims", type=int, default=10000,
                    help="number of simulated paths (default 10000)")
    ap.add_argument("--seed", type=int, default=42,
                    help="random seed, for reproducible results (default 42)")
    ap.add_argument("--mode", choices=["gbm", "bootstrap"], default="gbm",
                    help="gbm = Normal returns from backtest stats (default); "
                         "bootstrap = resample a real daily-returns CSV")
    ap.add_argument("--returns-csv", default="quant_guild_backtest_equity.csv",
                    help="CSV with daily strategy returns (one column) for bootstrap mode")
    ap.add_argument("--save-curves", default=None,
                    help="optional: save first 100 simulated tactical equity curves to this CSV")
    args = ap.parse_args()

    if args.capital <= 0:
        raise ValueError("capital must be > 0")
    if args.years <= 0 or args.sims < 100:
        raise ValueError("years must be > 0 and sims must be >= 100")

    days = int(round(args.years * TRADING_DAYS))
    rng = np.random.default_rng(args.seed)

    print(f"Monte Carlo — {args.sims} paths, {days} trading days "
          f"({args.years:g} year(s)), start ${args.capital:,.2f}, "
          f"mode={args.mode}, seed={args.seed}")
    print("Not a prediction. Shows the spread of outcomes if the future "
          "looked statistically like the recorded backtest.")

    if args.mode == "bootstrap":
        try:
            df = pd.read_csv(args.returns_csv, header=None)
            daily = df.iloc[:, 0].to_numpy(dtype=float)
        except Exception as exc:
            raise SystemExit(
                f"Could not read returns CSV '{args.returns_csv}': {exc}\n"
                "Run quant_guild_trading_model.py first — it writes "
                "quant_guild_backtest_equity.csv — or use --mode gbm."
            )
        print(f"Bootstrapping {len(daily)} realised daily returns "
              f"(mean {daily.mean():.5f}/day, {np.mean(daily == 0):.0%} zero days).")
        results = run_bootstrap(args.capital, days, args.sims, rng, daily)
    else:
        results = run_gbm(args.capital, days, args.sims, rng)

    labels = {
        "tactical": "Tactical SPY fear-reversion (2.0% ann, vol ~5.6%)",
        "buy_hold": "Buy-and-hold SPY (14.6% ann, vol ~17.6%)",
        "core_overlay": "Core SPY + tactical overlay (16.6% ann, vol ~21.3%)",
        "tactical (bootstrap)": "Tactical SPY — bootstrap of real daily returns",
    }
    for key, (final_values, max_dds, curves) in results.items():
        summarise(final_values, max_dds, args.capital, labels.get(key, key))

    if args.save_curves:
        first_key = next(iter(results))
        curves = results[first_key][2][:100]
        pd.DataFrame(curves).to_csv(args.save_curves, index=False)
        print(f"\nSaved first 100 {first_key} equity curves to {args.save_curves}")

    print("\nRead it as: the median is the middle path, the 5th percentile "
          "is the bad-luck path. A wide 5th–95th spread means the outcome "
          "depends a lot on luck, not just on the average return.")


if __name__ == "__main__":
    main()
