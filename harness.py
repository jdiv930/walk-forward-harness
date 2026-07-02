#!/usr/bin/env python3
"""Walk-forward validation harness for signal-based US equity strategies.

Given a boolean signal panel (see signals.py), this answers the only question
that matters before risking money: would the signal have made money OUT OF
SAMPLE, net of costs — and does it beat doing almost nothing?

What runs, in order:
  1. No lookahead      signals on completed bars only; entry at next bar's open
  2. Per-trade table   net returns for several hold lengths, split H1 | H2
                       (H1 is where you tune; a rule ships only if H2 confirms)
  3. Drift baseline    the signal must beat "any liquid stock above its MA200"
  4. Portfolio sim     position slots, sector cap, ATR stop with gap-aware
                       fills, mark-to-market equity — vs SPY buy-and-hold
  5. H2-only replay    the portfolio sim restricted to the untouched half

Usage:
    python harness.py [--tickers FILE] [--cost 0.30] [--period 2y]

    --tickers FILE   newline-separated symbols (default: built-in Dow 30 demo)
    --cost PCT       round-trip trading cost in percent (default 0.30)
    --period P       yfinance history window (default 2y)

Free data via yfinance. Bring your own signal: edit signals.py.
"""

import argparse
import math
import sys
import warnings
from datetime import date

warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import yfinance as yf

import universe
from signals import build_signals, rsi

HOLDS      = (3, 5, 10)   # hold lengths (trading days) for the per-trade table
HOLD_MAIN  = 10           # hold used by the baseline and portfolio sim
SLOTS      = 8            # max simultaneous positions
SECTOR_CAP = 2            # max positions per sector (skipped if sector unknown)
POS_FRAC   = 0.10         # fraction of current equity per position
ATR_STOP   = 3.0          # stop at entry − ATR_STOP × ATR(14)
START_CASH = 10_000.0
BURN_IN    = 210          # bars consumed by the 200-day MA before signals count


# ── data ───────────────────────────────────────────────────────────────────────

def load_panel(tickers, period):
    """OHLCV panels (dates × tickers), completed bars only.

    If run while the US market is open, yfinance's last daily row is today's
    UNFINISHED bar. A live scanner reading it computes different indicator
    values than the completed-bar history tested here — so today's row is
    always dropped. Signal on yesterday's close, act today.
    """
    if len(tickers) < 2:
        sys.exit("need at least 2 tickers (yfinance panel shape)")
    raw = yf.download(tickers, period=period, auto_adjust=True,
                      progress=False, threads=True)
    if raw.empty:
        sys.exit("no data returned — check tickers / network")
    if raw.index[-1].date() >= date.today():
        raw = raw.iloc[:-1]

    C, H, L, O, V = (raw["Close"], raw["High"], raw["Low"],
                     raw["Open"], raw["Volume"])
    need = BURN_IN + max(HOLDS) + 20
    valid = C.columns[C.notna().sum() > need]
    if len(valid) < 2:
        sys.exit(f"not enough history for a {BURN_IN}-bar burn-in — "
                 f"use a longer --period")

    spy = yf.download(["SPY"], period=period, auto_adjust=True,
                      progress=False)["Close"]["SPY"]
    spy = spy.reindex(C.index).ffill()
    return C[valid], H[valid], L[valid], O[valid], V[valid], spy


def atr(C, H, L, period=14):
    tr = np.maximum(H - L, np.maximum((H - C.shift(1)).abs(),
                                      (L - C.shift(1)).abs()))
    return tr.rolling(period).mean()


# ── reporting helpers ──────────────────────────────────────────────────────────

def stat(x, label):
    """Mean / win rate / t-stat for a set of per-trade returns.

    The t-stat is the honesty check: a nice-looking mean on 30 trades is a
    coin flip wearing a suit, and this line says so.
    """
    x = pd.Series(x).dropna()
    if len(x) < 3:
        print(f"  {label:<38} n={len(x)}  (too few trades to judge)")
        return
    t = x.mean() / (x.std(ddof=1) / math.sqrt(len(x)))
    print(f"  {label:<38} n={len(x):>4}  win {(x > 0).mean() * 100:5.1f}%  "
          f"mean {x.mean():+6.3f}%  t={t:5.2f}")


def curve_stats(eq):
    r = eq.pct_change().dropna()
    sharpe = r.mean() / r.std() * math.sqrt(252) if r.std() > 0 else 0.0
    max_dd = ((eq - eq.cummax()) / eq.cummax()).min() * 100
    total = (eq.iloc[-1] / eq.iloc[0] - 1) * 100
    return total, sharpe, max_dd


# ── portfolio simulator ────────────────────────────────────────────────────────

def port_sim(sig, C, O, L, atr14, rank, sectors, cost_side, ti_start, ti_end):
    """Mark-to-market portfolio walk: exits, then entries, one bar at a time.

    Per-trade averages say an edge exists; they don't say YOU can harvest it.
    Live you have finite slots and overlapping signals, and mean-reversion
    signals cluster — hence the slot limit and per-sector cap.
    """
    dates = C.index
    cash, curve, n_trades = START_CASH, [], 0
    positions = {}

    for ti in range(ti_start, ti_end):
        # 1) exits: stops first (gap-aware), then hold expiry
        for sym in list(positions):
            p = positions[sym]
            px = C.iloc[ti][sym]
            if np.isnan(px):
                px = p["last"]
            exit_now = False
            o, lo = O.iloc[ti][sym], L.iloc[ti][sym]
            if not np.isnan(o) and o <= p["stop"]:
                px, exit_now = o, True          # gapped through: you get the
            elif not np.isnan(lo) and lo <= p["stop"]:  # open, not your stop
                px, exit_now = p["stop"], True  # intraday touch: fill at stop
            if ti - p["eti"] + 1 >= HOLD_MAIN:
                exit_now = True
            if exit_now:
                cash += p["qty"] * px * (1 - cost_side)
                del positions[sym]

        # 2) entries: yesterday's signals, today's open, most-oversold first
        prev = ti - 1
        row = sig.iloc[prev].fillna(False)
        cands = []
        for sym in row.index[row]:
            if sym in positions:
                continue
            e = O.iloc[ti][sym]
            if not e or np.isnan(e):
                continue
            cands.append((rank.iloc[prev][sym], sym, e))
        cands.sort()

        for _, sym, e in cands:
            if len(positions) >= SLOTS:
                break
            sec = sectors.get(sym)
            if sec and sum(1 for p in positions.values()
                           if p["sec"] == sec) >= SECTOR_CAP:
                continue
            equity = cash + sum(p["qty"] * p["last"] for p in positions.values())
            stake = equity * POS_FRAC
            if stake * (1 + cost_side) > cash:
                continue
            cash -= stake * (1 + cost_side)
            a = atr14.iloc[prev][sym]
            stop = e - ATR_STOP * a if not np.isnan(a) else e * 0.95
            positions[sym] = {"eti": ti, "qty": stake / e, "sec": sec,
                              "last": e, "stop": stop}
            n_trades += 1

        # 3) mark to market
        for sym, p in positions.items():
            px = C.iloc[ti][sym]
            if not np.isnan(px):
                p["last"] = px
        curve.append(cash + sum(p["qty"] * p["last"] for p in positions.values()))

    eq = pd.Series(curve, index=dates[ti_start:ti_end])
    return (*curve_stats(eq), n_trades)


# ── main ───────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tickers", help="file with one symbol per line")
    ap.add_argument("--cost", type=float, default=0.30,
                    help="round-trip cost, percent (default 0.30)")
    ap.add_argument("--period", default="2y",
                    help="yfinance history window (default 2y)")
    args = ap.parse_args()

    tickers = ([t.strip().upper() for t in open(args.tickers)
                if t.strip() and not t.startswith("#")]
               if args.tickers else universe.DEMO)
    cost_side = args.cost / 200  # % round trip → fraction per side

    print(f"\n{'=' * 70}\n  WALK-FORWARD HARNESS   {len(tickers)} tickers   "
          f"round-trip cost {args.cost:.2f}%\n{'=' * 70}")

    C, H, L, O, V, spy = load_panel(tickers, args.period)
    sig = build_signals(C, H, L, O, V)
    atr14 = atr(C, H, L)
    rank = rsi(C, 2)   # entry priority when signals exceed slots

    dates = C.index
    start = BURN_IN
    end = len(dates) - max(HOLDS) - 1
    if end <= start + 40:
        sys.exit("window too short after burn-in — use a longer --period")
    mid = start + (end - start) // 2   # H1 | H2 boundary
    print(f"  window {dates[start].date()} → {dates[end - 1].date()}   "
          f"H1 ends {dates[mid].date()}   {C.shape[1]} tickers usable")

    # per-trade table: signal on bar ti → entry at open of ti+1
    recs = []
    for ti in range(start, end):
        row = sig.iloc[ti].fillna(False)
        for sym in row.index[row]:
            e = O.iloc[ti + 1][sym]
            if not e or np.isnan(e):
                continue
            r = {"ti": ti}
            for hd in HOLDS:
                x = C.iloc[ti + hd][sym]
                r[f"r{hd}"] = (x * (1 - cost_side) /
                               (e * (1 + cost_side)) - 1) * 100 \
                    if not np.isnan(x) else np.nan
            recs.append(r)
    if not recs:
        sys.exit("signal never fired on this universe/window — nothing to test")
    S = pd.DataFrame(recs)
    h1 = S.ti <= mid
    print(f"  signals: {len(S)}   (H1 {h1.sum()} | H2 {(~h1).sum()})")

    print("\n## PER-TRADE NET RETURNS — walk-forward split "
          "(H2 is the one that counts)")
    for hd in HOLDS:
        stat(S.loc[h1, f"r{hd}"], f"hold {hd:>2}d   H1 (in-sample)")
        stat(S.loc[~h1, f"r{hd}"], f"hold {hd:>2}d   H2 (out-of-sample)")

    # drift baseline: same hold applied to ANY liquid stock above its MA200.
    # If the signal can't beat this, the selection logic is decorative.
    ma200 = C.rolling(200).mean()
    up = (C > ma200) & (C >= 10) & (V.rolling(20).mean() > 1_000_000)
    base = ((C.shift(-HOLD_MAIN) / O.shift(-1) - 1) * 100 - args.cost)[up]
    b = base.iloc[start:end].values.flatten()
    b = b[~np.isnan(b)]
    print(f"\n## DRIFT BASELINE (any liquid above-MA200 stock, "
          f"{HOLD_MAIN}d hold, net)")
    stat(b, "baseline")

    print(f"\n## PORTFOLIO SIM ({SLOTS} slots, sector cap {SECTOR_CAP}, "
          f"{POS_FRAC:.0%}/position, {ATR_STOP}×ATR stop, net)")
    print(f"  {'':<38} {'return':>8} {'Sharpe':>7} {'maxDD':>7} {'trades':>7}")
    tot, sh, dd, n = port_sim(sig, C, O, L, atr14, rank, universe.SECTORS,
                              cost_side, start, end)
    print(f"  {'strategy, full window':<38} {tot:+7.1f}% {sh:7.2f} "
          f"{dd:6.1f}% {n:7d}")
    s = spy.iloc[start:end]
    tot, sh, dd = curve_stats(s)
    print(f"  {'SPY buy-and-hold, full window':<38} {tot:+7.1f}% {sh:7.2f} "
          f"{dd:6.1f}%")

    tot, sh, dd, n = port_sim(sig, C, O, L, atr14, rank, universe.SECTORS,
                              cost_side, mid, end)
    print(f"\n## H2-ONLY REPLAY (out-of-sample half)")
    print(f"  {'strategy, H2 only':<38} {tot:+7.1f}% {sh:7.2f} "
          f"{dd:6.1f}% {n:7d}")
    s = spy.iloc[mid:end]
    tot, sh, dd = curve_stats(s)
    print(f"  {'SPY buy-and-hold, H2 only':<38} {tot:+7.1f}% {sh:7.2f} "
          f"{dd:6.1f}%")
    print(f"\n{'=' * 70}\n")


if __name__ == "__main__":
    main()
