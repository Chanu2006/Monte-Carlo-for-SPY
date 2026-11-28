"""
Signal-only checker for the Quant Guild-inspired SPY model.

This file does NOT place orders, does NOT connect to a broker, and does
NOT contain any trading-execution code. It only prints a signal.

It imports its parameters and functions from quant_guild_trading_model.py,
which must sit in the same folder as this file, so the checker can never
drift away from the backtested model:
    ENTRY_VIX, PANIC_VIX, ENTRY_Z, EXIT_Z, MAX_HOLD_DAYS,
    kalman_log_mean, half_kelly_cap, backtest, load

How to use it (after the market close, or before the next open)
---------------------------------------------------------------
    pip install yfinance pandas numpy
    python signal_checker.py
    python signal_checker.py --capital 10000     # translate size to dollars
    python signal_checker.py --record            # remember today's signal
                                                 # in signal_state.json

What it prints
--------------
Latest close in the data, SPY close, VIX, the Kalman mean price, the
z-score, realised volatility, and the suggested size as a fraction of
your tactical sleeve.

If you are flat, it prints ENTER LONG or STAY FLAT for the NEXT trading
session after that close. If you are already in a position (tracked only
when you use --record, or passed with --holding-days), it prints HOLD or
EXIT for that next session, using the model's exit rules:
z >= 0, 10 trading days, or VIX >= 45.

State handling
--------------
Without --record, nothing is written and no position is assumed.
With --record, the checker writes signal_state.json next to this file.
Running it twice on the same latest-close date does not advance the
hold count twice: the state records the date it was last updated.
Delete signal_state.json at any time to reset to flat — it is only a
notebook, not a broker position. Always check your actual broker
position before acting on a HOLD / EXIT printout.

Timing caveat (same as the backtest note)
-----------------------------------------
The backtest credited a signal with the full next-day close-to-close
return. In real life you trade at the next open, so you miss the
overnight gap. This checker does not fix that gap — it reports the
model's signal, and live results will differ from the backtest.

THIS IS NOT FINANCIAL ADVICE. Paper-trade first.
"""

import argparse
import json
import os
import sys
from datetime import date

import numpy as np
import pandas as pd

# The model file must be in this same folder.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

try:
    from quant_guild_trading_model import (
        ENTRY_VIX,
        ENTRY_Z,
        EXIT_Z,
        MAX_HOLD_DAYS,
        PANIC_VIX,
        REALISED_VOL_DAYS,
        ROLLING_Z_DAYS,
        VOL_TARGET,
        backtest,
        half_kelly_cap,
        kalman_log_mean,
        load,
    )
except ImportError as exc:  # pragma: no cover - only if files are separated
    raise SystemExit(
        "signal_checker.py must sit in the same folder as "
        "quant_guild_trading_model.py (missing import: %s)" % exc
    )


def compute_latest(df):
    """Return the model's inputs for the latest close in df."""
    log_price = np.log(df["spy"].to_numpy(dtype=float))
    filt = kalman_log_mean(log_price)
    resid = pd.Series(log_price - filt, index=df.index)
    z_series = resid / resid.rolling(ROLLING_Z_DAYS).std()
    spy_ret = df["spy"].pct_change()
    realised_vol = spy_ret.rolling(REALISED_VOL_DAYS).std().iloc[-1] * np.sqrt(252)

    # Kelly cap from the model's own backtest trades (past trades only).
    # This is a small extra run of the backtest loop, not a new estimate
    # from future data.
    _, _, trades = backtest(df)
    past_pnls = [t[2] for t in trades]
    kelly_cap = half_kelly_cap(past_pnls)

    vol_size = float(np.clip(VOL_TARGET / realised_vol, 0.5, 1.0))
    size = min(vol_size, kelly_cap)
    return {
        "date": df.index[-1].date(),
        "spy": float(df["spy"].iloc[-1]),
        "vix": float(df["vix"].iloc[-1]),
        "kalman_price": float(np.exp(filt[-1])),
        "z": float(z_series.iloc[-1]),
        "realised_vol": float(realised_vol),
        "vol_size": vol_size,
        "kelly_cap": kelly_cap,
        "size": size,
        "n_backtest_trades": len(trades),
    }


def load_state(path):
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return {"position": 0.0, "entry_date": None, "hold_days": 0,
            "last_updated": None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2015-01-01",
                    help="History start for the Kalman warm-up.")
    ap.add_argument("--capital", type=float, default=None,
                    help="Optional tactical-sleeve capital, e.g. 10000, "
                         "to translate size into dollars/shares.")
    ap.add_argument("--record", action="store_true",
                    help="Write the recommended position to signal_state.json.")
    ap.add_argument("--holding-days", type=int, default=None,
                    help="Override: days already held, including the "
                         "latest close, if you are in a position but "
                         "did not use --record before.")
    ap.add_argument("--state", default=None,
                    help="Path to signal_state.json (default: next to "
                         "this file).")
    args = ap.parse_args()

    script_dir = os.path.dirname(os.path.abspath(__file__))
    state_path = args.state or os.path.join(script_dir, "signal_state.json")
    state = load_state(state_path)

    df = pd.DataFrame({
        "spy": load("SPY", args.start, None),
        "vix": load("^VIX", args.start, None),
    }).dropna()
    df = df.iloc[60:]  # same warm-up trim as the model backtest
    info = compute_latest(df)

    if args.holding_days is not None:
        in_position = args.holding_days > 0
        hold_days = args.holding_days
        position = info["size"] if in_position else 0.0
    else:
        in_position = float(state.get("position", 0.0)) > 0
        hold_days = int(state.get("hold_days", 0))
        position = float(state.get("position", 0.0))

    latest_str = info["date"].isoformat()
    already_recorded = state.get("last_updated") == latest_str
    # Hold only advances on a new close, not on a repeat run today.
    effective_hold = hold_days if already_recorded else hold_days + 1 \
        if in_position else 0

    print(f"Latest close in data: {latest_str}")
    print(f"SPY close: ${info['spy']:.2f}  |  VIX: {info['vix']:.2f}  |  "
          f"Kalman mean price: ${info['kalman_price']:.2f}")
    print(f"z-score: {info['z']:.2f}  |  realised vol (20d, ann.): "
          f"{info['realised_vol']:.1%}")
    print(f"Suggested size if entering: {info['size']:.2f} of tactical "
          f"sleeve (vol size {info['vol_size']:.2f}, half-Kelly cap "
          f"{info['kelly_cap']:.2f}, from {info['n_backtest_trades']} "
          f"backtest trades)")
    if args.capital is not None and info["size"] > 0:
        dollars = info["size"] * args.capital
        print(f"On ${args.capital:,.0f}: about ${dollars:,.0f} of SPY, "
              f"~{dollars / info['spy']:.2f} shares, "
              f"or {int(dollars // info['spy'])} whole shares")

    if not in_position:
        entry = (info["vix"] >= ENTRY_VIX or info["z"] <= ENTRY_Z) \
            and info["vix"] < PANIC_VIX and not np.isnan(info["z"])
        if entry:
            action = "ENTER LONG for the next trading session"
            print(f"ACTION: {action} at size {info['size']:.2f}")
            new_state = {"position": info["size"], "entry_date": latest_str,
                         "hold_days": 1, "last_updated": latest_str}
        else:
            action = "STAY FLAT for the next trading session"
            print(f"ACTION: {action}")
            if info["vix"] >= PANIC_VIX:
                print("Reason: VIX at/above panic level "
                      f"{PANIC_VIX:.0f} — model does not enter.")
            new_state = {"position": 0.0, "entry_date": None,
                         "hold_days": 0, "last_updated": latest_str}
    else:
        exit_now = info["z"] >= EXIT_Z or effective_hold >= MAX_HOLD_DAYS \
            or info["vix"] >= PANIC_VIX or np.isnan(info["z"])
        print(f"Currently in position: size {position:.2f}, "
              f"hold days (incl. this close): {effective_hold}")
        if exit_now:
            print("ACTION: EXIT for the next trading session")
            if info["z"] >= EXIT_Z:
                print("Reason: z back to/above 0 (reverted to Kalman mean).")
            elif effective_hold >= MAX_HOLD_DAYS:
                print("Reason: 10-day time stop reached.")
            elif info["vix"] >= PANIC_VIX:
                print("Reason: VIX at/above panic level.")
            new_state = {"position": 0.0, "entry_date": None,
                         "hold_days": 0, "last_updated": latest_str}
        else:
            print("ACTION: HOLD for the next trading session")
            new_state = {"position": position,
                         "entry_date": state.get("entry_date"),
                         "hold_days": effective_hold,
                         "last_updated": latest_str}

    if info["date"] == date.today():
        print("WARNING: latest row is today and the market may still be "
              "open — that row is not a final close yet, so this signal "
              "can change by the close. Re-run after the close.")
    stale_days = (date.today() - info["date"]).days
    if stale_days > 5:
        print(f"WARNING: latest close is {stale_days} days old — "
              "data may be stale, do not trade on this signal.")

    if args.record:
        if already_recorded and args.holding_days is None:
            print(f"State already recorded for {latest_str}; "
                  "not advancing hold count again.")
        else:
            with open(state_path, "w", encoding="utf-8") as f:
                json.dump(new_state, f, indent=2)
            print(f"State recorded in {state_path}")
    else:
        print("No state written (run with --record to remember this signal).")
        print("This checker places NO orders. Check your actual broker "
              "position before acting.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
