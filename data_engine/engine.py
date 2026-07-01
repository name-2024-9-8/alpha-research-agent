"""
Data Engine — market data ingestion, preprocessing, and operator computation.
Supports:
  - Synthetic data (prototype/testing)
  - AKShare (A-share / global free data)
  - Tushare Pro (A-share paid API)
  - CSV/Parquet local files
  - Polars-based time-series / cross-sectional operator pipelines
"""

from __future__ import annotations

import hashlib
import logging
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import numpy as np
import polars as pl

logger = logging.getLogger(__name__)


# ── Operator Registry ──────────────────────────────────────────────

TS_OPERATORS = {
    "ts_mean": lambda s, w: s.rolling_mean(window_size=w),
    "ts_std_dev": lambda s, w: s.rolling_std(window_size=w),
    "ts_min": lambda s, w: s.rolling_min(window_size=w),
    "ts_max": lambda s, w: s.rolling_max(window_size=w),
    "ts_sum": lambda s, w: s.rolling_sum(window_size=w),
    "ts_median": lambda s, w: s.rolling_median(window_size=w),
    "ts_rank": lambda s, w: s.rolling_rank(window_size=w),
    "ts_delta": lambda s, w: s.diff(w),
    "ts_zscore": lambda s, w: ((s - s.rolling_mean(w)) / (s.rolling_std(w) + 1e-10)),
    "ts_decay_linear": lambda s, w: s.rolling_mean(window_size=w),
    "ts_ir": lambda s, w: (s.rolling_mean(w) / (s.rolling_std(w) + 1e-10)),
    "ts_skewness": lambda s, w: s.rolling_skew(window_size=w),
    "ts_kurtosis": lambda s, w: s.rolling_kurtosis(window_size=w),
}

CS_OPERATORS = {
    "rank": lambda s: s.rank(method="average", descending=True),
    "scale": lambda s: s.abs() / (s.sum().abs() + 1e-10),
    "sign": lambda s: s.sign(),
}


# ── Synthetic Data Source ───────────────────────────────────────────

class SyntheticDataSource:
    """Generates realistic OHLCV data for prototyping and testing."""

    @staticmethod
    def generate(
        n_symbols: int = 100,
        n_days: int = 1000,
        start_date: str = "2019-01-02",
        seed: int = 42,
    ) -> pl.DataFrame:
        rng = np.random.RandomState(seed)
        start = datetime.strptime(start_date, "%Y-%m-%d")

        records = []
        for sym_idx in range(n_symbols):
            symbol = f"STOCK_{sym_idx:04d}"
            price = 50.0 + rng.uniform(10, 200)
            dt = start

            for day in range(n_days):
                while dt.weekday() >= 5:
                    dt += timedelta(days=1)

                drift = rng.uniform(-0.0002, 0.0003)
                vol = rng.uniform(0.01, 0.04)
                shock = drift + vol * rng.standard_normal()

                open_p = price * (1 + rng.uniform(-0.005, 0.005))
                close_p = price * (1 + shock)
                high_p = max(open_p, close_p) * (1 + abs(rng.uniform(0, 0.015)))
                low_p = min(open_p, close_p) * (1 - abs(rng.uniform(0, 0.015)))
                volume = int(rng.lognormal(mean=15, sigma=1.5))

                records.append({
                    "date": dt.strftime("%Y-%m-%d"),
                    "symbol": symbol,
                    "open": round(open_p, 4),
                    "high": round(high_p, 4),
                    "low": round(low_p, 4),
                    "close": round(close_p, 4),
                    "volume": volume,
                    "turnover": round(abs(shock) * rng.uniform(0.01, 0.05), 6),
                })
                price = close_p
                dt += timedelta(days=1)

        df = pl.DataFrame(records, orient="row")
        df = df.with_columns(pl.col("date").str.to_date())
        return df.sort(["date", "symbol"])


# ── AKShare Data Source ─────────────────────────────────────────────

class AKShareDataSource:
    """
    Free market data via AKShare.
    Supports A-shares, US stocks, futures, crypto.

    Usage:
        pip install akshare
        source = AKShareDataSource()
        df = source.fetch_a_share(["000001", "600000"], "20200101", "20241231")
    """

    def __init__(self):
        try:
            import akshare as ak
            self.ak = ak
            self.available = True
        except ImportError:
            self.available = False
            logger.warning("akshare not installed. pip install akshare")

    def fetch_a_share(self, symbols: list[str], start: str, end: str) -> pl.DataFrame:
        """Fetch A-share daily OHLCV."""
        if not self.available:
            raise RuntimeError("akshare not installed")

        records = []
        for code in symbols:
            try:
                df = self.ak.stock_zh_a_hist(
                    symbol=code,
                    period="daily",
                    start_date=start,
                    end_date=end,
                    adjust="qfq",  # 前复权
                )
                if df is not None and len(df) > 0:
                    # Column order: 日期(0) 股票代码(1) 开盘(2) 最高(3) 最低(4) 收盘(5) 成交量(6) 成交额(7) 涨跌额(8) 涨跌幅(9) 换手率(10) 市盈率(11)
                    for _, row in df.iterrows():
                        records.append({
                            "symbol": code,
                            "date": str(row.iloc[0])[:10],
                            "open": float(row.iloc[2]),
                            "high": float(row.iloc[3]),
                            "low": float(row.iloc[4]),
                            "close": float(row.iloc[5]),
                            "volume": int(row.iloc[6]),
                            "turnover": round(float(row.iloc[10]), 6) if len(row) > 10 else 0.0,
                        })
            except Exception as e:
                logger.warning("Failed to fetch %s: %s", code, e)

        if not records:
            return pl.DataFrame()

        result = pl.DataFrame(records)
        return result.with_columns(pl.col("date").str.to_date())

    def fetch_us_stock(self, symbols: list[str], start: str, end: str) -> pl.DataFrame:
        """Fetch US stock daily OHLCV."""
        if not self.available:
            raise RuntimeError("akshare not installed")

        records = []
        for sym in symbols:
            try:
                df = self.ak.stock_us_daily(symbol=sym, adjust="qfq")
                if df is not None and len(df) > 0:
                    for _, row in df.iterrows():
                        # row is a pandas/polars Series; use .index for column names
                        date_val = str(row["日期"])[:10] if "日期" in row.index else str(row.name)[:10]
                        records.append({
                            "symbol": sym,
                            "date": date_val,
                            "open": float(row["开盘"]),
                            "high": float(row["最高"]),
                            "low": float(row["最低"]),
                            "close": float(row["收盘"]),
                            "volume": int(row["成交量"]),
                            "turnover": 0.0,
                        })
            except Exception as e:
                logger.warning("Failed to fetch US %s: %s", sym, e)

        if not records:
            return pl.DataFrame()

        result = pl.DataFrame(records)
        return result.with_columns(pl.col("date").str.to_date())


# ── Tushare Data Source ─────────────────────────────────────────────

class TushareDataSource:
    """
    Tushare Pro API for A-share data.
    Requires token: https://tushare.pro/register

    Usage:
        pip install tushare
        source = TushareDataSource(token="your_token")
        df = source.fetch_daily(["000001.SZ", "600000.SH"], "20200101", "20241231")
    """

    def __init__(self, token: str = ""):
        self.token = token or ""
        try:
            import tushare as ts
            if self.token:
                ts.set_token(self.token)
            self.pro = ts.pro_api()
            self.available = True
        except ImportError:
            self.available = False
            logger.warning("tushare not installed. pip install tushare")

    def fetch_daily(self, symbols: list[str], start: str, end: str) -> pl.DataFrame:
        """Fetch A-share daily OHLCV from Tushare Pro."""
        if not self.available:
            raise RuntimeError("tushare not installed or no token")

        records = []
        for ts_code in symbols:
            try:
                df = self.pro.daily(
                    ts_code=ts_code,
                    start_date=start,
                    end_date=end,
                )
                if df is not None and len(df) > 0:
                    for _, row in df.iterrows():
                        records.append({
                            "symbol": ts_code,
                            "date": row["trade_date"],
                            "open": float(row["open"]),
                            "high": float(row["high"]),
                            "low": float(row["low"]),
                            "close": float(row["close"]),
                            "volume": int(row["vol"]),
                            "turnover": float(row["amount"]) / 1e8 if "amount" in row else 0.0,
                        })
            except Exception as e:
                logger.warning("Tushare fetch failed for %s: %s", ts_code, e)

        if not records:
            return pl.DataFrame()

        df_out = pl.DataFrame(records)
        df_out = df_out.with_columns(pl.col("date").str.slice(0, 10).str.to_date())
        return df_out.sort(["date", "symbol"])

    def fetch_list(self) -> list[str]:
        """Get list of all listed stocks."""
        if not self.available:
            return []
        df = self.pro.stock_list(market="A")
        return df["ts_code"].tolist() if df is not None else []


# ── CSV/Parquet Data Source ─────────────────────────────────────────

class FileDataSource:
    """Load market data from local CSV or Parquet files."""

    @staticmethod
    def load_csv(file_path: str, date_col: str = "date", symbol_col: str = "symbol") -> pl.DataFrame:
        """Load OHLCV from CSV file.

        Expected columns: date, symbol, open, high, low, close, volume[, turnover]
        """
        df = pl.read_csv(file_path)
        if date_col in df.columns:
            df = df.with_columns(pl.col(date_col).str.to_date())
        return df.sort([date_col, symbol_col])

    @staticmethod
    def load_parquet(file_path: str) -> pl.DataFrame:
        """Load OHLCV from Parquet file."""
        return pl.read_parquet(file_path).sort(["date", "symbol"])


# ── Data Engine ─────────────────────────────────────────────────────

class DataEngine:
    """Central data engine: fetch, cache, compute operators on OHLCV data."""

    SUPPORTED_SOURCES = ["synthetic", "akshare", "tushare", "csv", "parquet"]

    def __init__(self, ak_source: Optional[AKShareDataSource] = None,
                 ts_source: Optional[TushareDataSource] = None,
                 file_source: Optional[FileDataSource] = None):
        self._cache: dict[str, pl.DataFrame] = {}
        self.ak_source = ak_source
        self.ts_source = ts_source
        self.file_source = file_source or FileDataSource()

    # ── Data Fetching ──────────────────────────────────────────────

    def get_market_data(
        self,
        source: str = "synthetic",
        symbols: Optional[list[str]] = None,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        frequency: str = "daily",
        **kwargs,
    ) -> pl.DataFrame:
        """Fetch OHLCV data with caching and multi-source support."""
        cache_key = f"{source}_{hashlib.md5(str((symbols, start_date, end_date)).encode()).hexdigest()[:8]}"

        if cache_key in self._cache:
            df = self._cache[cache_key]
        else:
            df = self._fetch_from_source(source, symbols, start_date, end_date, kwargs)
            self._cache[cache_key] = df

        if start_date:
            df = df.filter(pl.col("date") >= pl.lit(datetime.strptime(start_date, "%Y-%m-%d")))
        if end_date:
            df = df.filter(pl.col("date") <= pl.lit(datetime.strptime(end_date, "%Y-%m-%d")))
        if symbols:
            df = df.filter(pl.col("symbol").is_in(symbols))

        return df

    def _fetch_from_source(self, source: str, symbols, start_date, end_date, kwargs) -> pl.DataFrame:
        """Route to the correct data source."""
        if source == "synthetic":
            n = kwargs.get("n_symbols", 200)
            days = kwargs.get("n_days", 1200)
            sd = kwargs.get("start_date", start_date or "2019-01-02")
            return SyntheticDataSource.generate(n_symbols=n, n_days=days, start_date=sd)

        elif source == "akshare":
            if not self.ak_source:
                self.ak_source = AKShareDataSource()
            market = kwargs.get("market", "a_share")
            if market == "a_share":
                return self.ak_source.fetch_a_share(symbols or [], start_date or "", end_date or "")
            else:
                return self.ak_source.fetch_us_stock(symbols or [], start_date or "", end_date or "")

        elif source == "tushare":
            if not self.ts_source:
                token = kwargs.get("tushare_token", "")
                self.ts_source = TushareDataSource(token)
            return self.ts_source.fetch_daily(symbols or [], start_date or "", end_date or "")

        elif source == "csv":
            path = kwargs.get("file_path", "data/market_data.csv")
            return self.file_source.load_csv(path)

        elif source == "parquet":
            path = kwargs.get("file_path", "data/market_data.parquet")
            return self.file_source.load_parquet(path)

        else:
            raise ValueError(f"Unknown data source: {source}. Supported: {self.SUPPORTED_SOURCES}")

    # ── Time-Series Operators ──────────────────────────────────────

    def compute_ts_operator(
        self, df: pl.DataFrame, value_col: str = "close", operator: str = "ts_mean", window: int = 20
    ) -> pl.Series:
        """Apply a time-series operator per symbol."""
        if operator not in TS_OPERATORS:
            raise ValueError(f"Unknown TS operator: {operator}")
        col_name = f"{operator}_{value_col}_{window}"
        result = df.sort(["symbol", "date"]).with_columns(
            TS_OPERATORS[operator](pl.col(value_col), window).over("symbol").alias(col_name)
        )
        return result.get_column(col_name)

    def compute_batch_ts(
        self, df: pl.DataFrame, feature: str = "close",
        operators: Optional[list[tuple[str, int]]] = None
    ) -> pl.DataFrame:
        """Compute multiple TS operators in one Polars expression pass."""
        if operators is None:
            operators = [
                ("ts_mean", 5), ("ts_mean", 20), ("ts_std_dev", 20),
                ("ts_rank", 10), ("ts_delta", 1), ("ts_zscore", 60),
            ]
        exprs = {}
        for op_name, window in operators:
            if op_name not in TS_OPERATORS:
                continue
            col_name = f"{op_name}_{feature}_{window}"
            exprs[col_name] = TS_OPERATORS[op_name](pl.col(feature), window).over("symbol")
        return df.with_columns(**exprs)

    # ── Cross-Sectional Operators ──────────────────────────────────

    def compute_cs_rank(self, df: pl.DataFrame, value_col: str = "close") -> pl.DataFrame:
        return df.with_columns(
            pl.col(value_col).rank(method="average", descending=True).over("date").alias("cs_rank")
        )

    def compute_cs_zscore(self, df: pl.DataFrame, value_col: str = "close") -> pl.DataFrame:
        return df.with_columns(
            ((pl.col(value_col) - pl.col(value_col).mean().over("date"))
             / (pl.col(value_col).std().over("date") + 1e-10)).alias("cs_zscore")
        )

    # ── Returns ────────────────────────────────────────────────────

    def compute_returns(self, df: pl.DataFrame, backward: int = 1, forward: int = 1) -> pl.DataFrame:
        cols = []
        if backward > 0:
            cols.append(pl.col("close").pct_change(backward).over("symbol").alias(f"returns_{backward}"))
        if forward > 0:
            cols.append(pl.col("close").pct_change(-forward).over("symbol").alias(f"forward_returns_{forward}"))
        return df.with_columns(cols)

    # ── Universe Management ────────────────────────────────────────

    def get_universe(self, universe_name: str = "CSI300", source: str = "tushare") -> list[str]:
        """Get stock list for a given universe index."""
        if source == "tushare" and self.ts_source:
            try:
                if universe_name == "CSI300":
                    df = self.ts_pro.index_weight(index_code="000300.SH")
                elif universe_name == "CSI500":
                    df = self.ts_pro.index_weight(index_code="000905.SH")
                else:
                    df = self.ts_pro.index_member(index_code=universe_name)
                if df is not None:
                    return df["con_code"].unique().cast(str).to_list()
            except Exception as e:
                logger.warning("Universe fetch failed: %s", e)
        return []

    def clear_cache(self):
        self._cache.clear()
