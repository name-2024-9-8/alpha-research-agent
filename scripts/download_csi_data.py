"""
Download CSI index constituent data and save as Parquet for backtesting.

Usage:
    python scripts/download_csi_data.py                  # Download CSI300 + CSI500 (requires akshare)
    python scripts/download_csi_data.py --source csv     # Load from local CSV files instead
    python scripts/download_csi_data.py --symbols sh600000 sz000001  # Specific stocks

Output: data/market_data.parquet (OHLCV for all downloaded symbols)
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import polars as pl

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).parent.parent / "data"
OUTPUT_FILE = DATA_DIR / "market_data.parquet"

# Default symbol lists
CSI300_SYMBOLS = [
    # Liquid large-cap A-shares (sample subset for quick download)
    "sh600000", "sh600036", "sh601318", "sz000858", "sh600519",
    "sz000333", "sh601012", "sz002594", "sh600276", "sz000001",
    "sh601166", "sz002415", "sh600030", "sz000725", "sh601888",
    "sz002371", "sh600809", "sz000568", "sh600104", "sz002304",
    "sh601857", "sh600900", "sz002475", "sh601288", "sh600048",
    "sz002410", "sh601398", "sz000002", "sh600309", "sh601668",
]

CSI500_SYMBOLS = [
    # Liquid mid-cap A-shares (sample subset)
    "sh600519", "sz000661", "sh600276", "sz002304", "sh601012",
    "sz002415", "sh600809", "sz000568", "sh600104", "sz002371",
]


def download_with_akshare(symbols: list[str], start_date: str = "20200101", end_date: str = "20241231") -> pl.DataFrame:
    """Download OHLCV via AKShare and normalize to unified schema."""
    try:
        import akshare as ak
    except ImportError:
        logger.error("akshare not installed. Run: pip install akshare")
        raise

    records = []
    for code in symbols:
        try:
            df = ak.stock_zh_a_hist(
                symbol=code,
                period="daily",
                start_date=start_date,
                end_date=end_date,
                adjust="qfq",  # 前复权
            )
            if df is None or len(df) == 0:
                logger.warning("No data for %s", code)
                continue
            for _, row in df.iterrows():
                records.append({
                    "date": str(row["日期"])[:10],
                    "symbol": code,
                    "open": float(row["开盘"]),
                    "high": float(row["最高"]),
                    "low": float(row["最低"]),
                    "close": float(row["收盘"]),
                    "volume": int(row["成交量"]),
                    "turnover": round(float(row["成交额"]) / 1e8, 6) if "成交额" in row.columns else 0.0,
                })
            logger.info("Downloaded %d days for %s", len(df), code)
        except Exception as e:
            logger.warning("Failed to fetch %s: %s", code, e)

    if not records:
        logger.error("No data downloaded!")
        return pl.DataFrame()

    result = pl.DataFrame(records)
    result = result.with_columns(pl.col("date").str.to_date())
    return result.sort(["date", "symbol"])


def download_with_tushare(symbols: list[str], start_date: str = "20200101", end_date: str = "20241231") -> pl.DataFrame:
    """Download OHLCV via Tushare Pro."""
    token = input("Enter Tushare token (or press Enter to skip): ").strip()
    if not token:
        token = ""
    try:
        import tushare as ts
        if token:
            ts.set_token(token)
        pro = ts.pro_api()
    except ImportError:
        logger.error("tushare not installed. Run: pip install tushare")
        raise

    records = []
    for ts_code in symbols:
        try:
            df = pro.daily(ts_code=ts_code, start_date=start_date, end_date=end_date)
            if df is None or len(df) == 0:
                logger.warning("No data for %s", ts_code)
                continue
            for _, row in df.iterrows():
                records.append({
                    "date": str(row["trade_date"])[:10],
                    "symbol": ts_code,
                    "open": float(row["open"]),
                    "high": float(row["high"]),
                    "low": float(row["low"]),
                    "close": float(row["close"]),
                    "volume": float(row["vol"]),
                    "turnover": round(float(row["amount"]) / 1e8, 6),
                })
            logger.info("Downloaded %d days for %s", len(df), ts_code)
        except Exception as e:
            logger.warning("Tushare fetch failed for %s: %s", ts_code, e)

    if not records:
        logger.error("No data downloaded!")
        return pl.DataFrame()

    result = pl.DataFrame(records)
    result = result.with_columns(pl.col("date").str.to_date())
    return result.sort(["date", "symbol"])


def generate_synthetic_fallback(n_symbols: int = 300, n_days: int = 1200) -> pl.DataFrame:
    """Generate synthetic data as fallback when real data is unavailable."""
    logger.warning("Using synthetic data as fallback")
    from data_engine.engine import SyntheticDataSource
    return SyntheticDataSource.generate(n_symbols=n_symbols, n_days=n_days, seed=42)


def main():
    parser = argparse.ArgumentParser(description="Download market data for backtesting")
    parser.add_argument("--source", choices=["akshare", "tushare", "csv", "synthetic"],
                        default="akshare", help="Data source (default: akshare)")
    parser.add_argument("--symbols", nargs="+", default=None,
                        help="Specific symbols to download")
    parser.add_argument("--start", default="20200101", help="Start date YYYYMMDD")
    parser.add_argument("--end", default="20241231", help="End date YYYYMMDD")
    parser.add_argument("--output", default=str(OUTPUT_FILE), help="Output file path")
    args = parser.parse_args()

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    symbols = args.symbols or CSI300_SYMBOLS

    if args.source == "akshare":
        df = download_with_akshare(symbols, args.start, args.end)
    elif args.source == "tushare":
        df = download_with_tushare(symbols, args.start, args.end)
    elif args.source == "csv":
        csv_file = input("CSV file path: ").strip()
        if not csv_file:
            logger.error("No CSV path provided, falling back to synthetic")
            df = generate_synthetic_fallback()
        else:
            df = pl.read_csv(csv_file)
            if "date" in df.columns:
                df = df.with_columns(pl.col("date").str.to_date())
            df = df.sort(["date", "symbol"])
    else:
        df = generate_synthetic_fallback()

    if df is None or len(df) == 0:
        logger.error("No data available!")
        return

    logger.info("Saving %d rows, %d symbols, %d dates to %s",
                len(df), df["symbol"].n_unique(), df["date"].n_unique(), args.output)
    df.write_parquet(args.output)
    logger.info("Done! Data saved to %s", args.output)

    # Quick summary
    print(f"\nData summary:")
    print(f"  Symbols: {df['symbol'].n_unique()}")
    print(f"  Dates:   {df['date'].n_unique()}")
    print(f"  Rows:    {len(df)}")
    print(f"  Columns: {df.columns}")
    print(f"  Date range: {df['date'].min()} ~ {df['date'].max()}")


if __name__ == "__main__":
    main()
