"""
analyze_crypto.py — Wyckoff Analysis for crypto pairs
=======================================================
Runs the same Wyckoff pipeline as main.py, but on cached crypto
candle data (see data/crypto_fetcher.py) instead of yfinance.

Usage:
    python analyze_crypto.py BTCUSDT --interval 4h \
        --data data/cache/btcusdt_4h.json
"""
import sys
import os
import argparse

sys.path.insert(0, os.path.dirname(__file__))

from data.crypto_fetcher import load_crypto_candles
from analysis.wyckoff_detector import detect_wyckoff_events
from charts.chart_generator import draw_chart
from main import print_report


def run(ticker: str, data_path: str, interval: str, save: bool = True,
        min_bars: int = 8, range_pct: float = 0.06, lookback: int = 8):
    print(f"\n🚀 Wyckoff Analysis — {ticker.upper()} ({interval})")
    print("─" * 40)

    df = load_crypto_candles(data_path)
    print(f"✅ Loaded {len(df)} bars from {df.index[0]} to {df.index[-1]}")

    analysis = detect_wyckoff_events(df, min_bars=min_bars, range_pct=range_pct, lookback=lookback)
    print_report(ticker, analysis)

    print("🎨 Drawing chart...")
    buf = draw_chart(ticker.upper(), df, analysis)

    if save:
        output_dir = os.path.join(os.path.dirname(__file__), "output")
        os.makedirs(output_dir, exist_ok=True)
        filename = f"{output_dir}/{ticker.upper()}_{interval}_wyckoff.png"
        with open(filename, "wb") as f:
            f.write(buf.read())
        print(f"✅ Chart saved: {filename}")
        return filename

    return buf


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Crypto Wyckoff Chart Analyzer")
    parser.add_argument("ticker", help="Pair symbol, e.g. BTCUSDT")
    parser.add_argument("--data", required=True, help="Path to cached candle JSON")
    parser.add_argument("--interval", default="4h", help="Bar interval label, e.g. 4h")

    args = parser.parse_args()

    run(ticker=args.ticker, data_path=args.data, interval=args.interval)
