"""
data/crypto_fetcher.py
=======================
Loads OHLCV candle data for a crypto pair from a local JSON cache
(as returned by the Crypto.com Exchange public candlestick endpoint).

This sandbox's network egress doesn't allow direct REST calls to
exchanges, so candles are fetched once via the Crypto.com MCP tool
and cached under data/cache/ for repeatable analysis.
"""
import json
import pandas as pd


def load_crypto_candles(json_path: str) -> pd.DataFrame:
    """
    Args:
        json_path: path to a cached candlestick JSON payload with a
                    "data" list of {open, high, low, close, volume, timestamp}.

    Returns:
        DataFrame indexed by timestamp with columns: Open, High, Low, Close, Volume
    """
    with open(json_path) as f:
        payload = json.load(f)

    df = pd.DataFrame(payload["data"])
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.set_index("timestamp").sort_index()
    df = df.rename(columns={
        "open": "Open", "high": "High", "low": "Low",
        "close": "Close", "volume": "Volume",
    })
    df = df[["Open", "High", "Low", "Close", "Volume"]].astype(float)
    return df
