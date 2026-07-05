# walk-forward-harness

A ~250-line walk-forward validation harness for signal-based US equity
strategies. Free data via `yfinance`, no accounts, no API keys.

Backtests lie in three reliable ways: **lookahead** (the test sees data the
live system won't have), **overfitting** (parameters memorise the past), and
**free trading** (no costs). This harness is a fixed gauntlet that catches all
three — every strategy idea faces the same five checks, and ideas that fail
don't ship.

Companion write-up: [Your Backtest Is Lying to You](https://medium.com/@jdiv930/your-backtest-is-lying-to-you-building-a-walk-forward-validation-harness-in-python-1f9fe211ace8).

This project lives on [GitHub](https://github.com/jdiv930/walk-forward-harness) and is mirrored on [Codeberg](https://codeberg.org/jdiv930/walk-forward-harness).

## What it runs

1. **No lookahead** — signals are computed on completed bars only (today's
   partial bar is dropped), and every trade enters at the *next* bar's open.
2. **Walk-forward split** — the window is cut in half. H1 is where you tune;
   H2 stays untouched. A rule earns its place only if H2 confirms it, and
   every mean is printed with its t-statistic.
3. **Honest costs** — a round-trip cost (default 0.30%) is applied per side
   to every trade, winners and losers alike.
4. **Drift baseline** — the same hold applied to *any* liquid stock above its
   200-day MA. If your selection logic can't beat this two-line filter, it's
   decorative.
5. **Portfolio simulation** — position slots, a per-sector cap (mean-reversion
   signals cluster), ATR-based stops with gap-aware fills, mark-to-market
   equity — benchmarked against SPY buy-and-hold over the identical window,
   plus an H2-only replay.

## Quickstart

```bash
pip install -r requirements.txt
python harness.py                      # Dow 30 demo universe, 2y window
python harness.py --tickers my.txt     # your universe, one symbol per line
python harness.py --cost 0.10          # your broker's actual round trip
```

## Sample output — the harness doing its job

The bundled example signal is a textbook RSI(2)-pullback-in-an-uptrend. Watch
what happens to it:

```
## PER-TRADE NET RETURNS — walk-forward split (H2 is the one that counts)
  hold 10d   H1 (in-sample)              n= 737  win  60.1%  mean +1.035%  t= 6.78
  hold 10d   H2 (out-of-sample)          n= 657  win  49.8%  mean +0.349%  t= 1.73

## DRIFT BASELINE (any liquid above-MA200 stock, 10d hold, net)
  baseline                               n=5685  win  52.1%  mean +0.359%  t= 5.61

## PORTFOLIO SIM (8 slots, sector cap 2, 10%/position, 3.0×ATR stop, net)
                                           return  Sharpe   maxDD  trades
  strategy, full window                    +17.5%    1.38  -10.2%     257
  SPY buy-and-hold, full window            +36.6%    2.30   -8.9%
```

In-sample, the signal looks brilliant: 60% win rate, +1.0% per trade, t ≈ 6.8.
Out-of-sample it decays to +0.35% — **identical to the drift baseline** — and
the portfolio loses to buy-and-hold on return *and* Sharpe. Verdict: this
signal selects nothing; it was riding market drift. A naive single-window
backtest would have shipped it.

That's the tool. It doesn't find edges — it kills the fake ones before they
cost you money.

## Bring your own signal

Edit `signals.py`. A signal function takes OHLCV panels (DataFrames indexed
by date, one column per ticker) and returns a boolean panel: True = "this
stock, on this completed bar, meets my entry criteria."

```python
def build_signals(C, H, L, O, V):
    ma200 = C.rolling(200).mean()
    return liquidity_floor(C, V) & (C > ma200) & (rsi(C, 2) < 10)
```

Two honesty rules for anything you write there:

- Use only data up to and including the signal bar. Anything comparing
  against a rolling statistic of "now" needs an explicit `.shift(1)`.
- Never assume you can act on the signal bar itself — the harness enters at
  the next open, because live, so do you.

## Design decisions worth stealing

- **Panel-shaped data** (dates × tickers) makes every indicator one
  vectorised expression and makes time alignment — where lookahead bugs
  live — explicit.
- **Gap-aware stop fills**: if a stock opens below your stop you get the
  open, not your stop price. Backtests that always fill at the stop assume
  gaps don't exist; gaps cluster in exactly the conditions where stops fire.
- **t-stats on every line**: a +0.5% mean on 30 trades is a coin flip
  wearing a suit.
- **Sector caps in the simulator**: one bad sector day fires five correlated
  mean-reversion entries; per-trade tables hide this, portfolios don't.

## Not investment advice

This is testing infrastructure. The example signal is a deliberately generic
textbook setup included to demonstrate the harness — as the sample output
shows, it has no edge. Nothing here is a recommendation to trade anything.

## Featured on

[<img src="https://quantocracy.com/wp-content/uploads/2015/10/quantocracy-badge-130.png" alt="Quantocracy" width="130">](https://quantocracy.com)

## License

MIT — see [LICENSE](LICENSE).
