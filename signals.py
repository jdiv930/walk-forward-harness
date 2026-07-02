"""Example signals for the walk-forward harness.

This is the file you replace. A signal function takes OHLCV panels
(DataFrames indexed by date, one column per ticker) and returns a boolean
DataFrame of the same shape: True = "this stock, on this completed bar,
meets my entry criteria."

Two rules keep signals honest:

  1. Use only data up to and including the signal bar. Anything that peeks
     at "now" inside a rolling window needs an explicit .shift(1).
  2. The harness enters at the NEXT bar's open — never assume you can act
     on the same bar that generated the signal.

The signal below is a deliberately generic, textbook setup (a Connors-style
RSI-2 pullback within a long-term uptrend). It exists to demonstrate the
harness, not to be traded.
"""

import pandas as pd


def rsi(prices: pd.DataFrame, period: int) -> pd.DataFrame:
    """Wilder-style RSI via simple rolling means (vectorised across tickers)."""
    d = prices.diff()
    gain = d.clip(lower=0).rolling(period).mean()
    loss = (-d.clip(upper=0)).rolling(period).mean()
    return 100 - 100 / (1 + gain / loss)


def liquidity_floor(C: pd.DataFrame, V: pd.DataFrame,
                    min_price: float = 10.0,
                    min_avg_volume: float = 1_000_000) -> pd.DataFrame:
    """Tradeability gate: cheap illiquid names make backtests lie about fills."""
    return (C >= min_price) & (V.rolling(20).mean() > min_avg_volume)


def build_signals(C: pd.DataFrame, H: pd.DataFrame, L: pd.DataFrame,
                  O: pd.DataFrame, V: pd.DataFrame) -> pd.DataFrame:
    """Example: oversold short-term pullback inside a long-term uptrend.

    Long-only mean reversion — buy sharp 2-day weakness in stocks still
    above their 200-day moving average, liquid enough to actually trade.
    """
    ma200 = C.rolling(200).mean()
    return liquidity_floor(C, V) & (C > ma200) & (rsi(C, 2) < 10)
