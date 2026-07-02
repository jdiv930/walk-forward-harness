"""Demo universe: Dow 30 constituents with a static sector map.

Small on purpose — 30 liquid names download in seconds and are enough to
exercise every part of the harness. For real work, pass your own list with
--tickers file.txt (one symbol per line); the sector cap is skipped for
symbols not in SECTORS.
"""

SECTORS = {
    "AAPL": "Technology",        "AMGN": "Healthcare",
    "AMZN": "Consumer Cyclical", "AXP":  "Financial Services",
    "BA":   "Industrials",       "CAT":  "Industrials",
    "CRM":  "Technology",        "CSCO": "Technology",
    "CVX":  "Energy",            "DIS":  "Communication Services",
    "GS":   "Financial Services","HD":   "Consumer Cyclical",
    "HON":  "Industrials",       "IBM":  "Technology",
    "JNJ":  "Healthcare",        "JPM":  "Financial Services",
    "KO":   "Consumer Defensive","MCD":  "Consumer Cyclical",
    "MMM":  "Industrials",       "MRK":  "Healthcare",
    "MSFT": "Technology",        "NKE":  "Consumer Cyclical",
    "NVDA": "Technology",        "PG":   "Consumer Defensive",
    "SHW":  "Basic Materials",   "TRV":  "Financial Services",
    "UNH":  "Healthcare",        "V":    "Financial Services",
    "VZ":   "Communication Services", "WMT": "Consumer Defensive",
}

DEMO = sorted(SECTORS)
