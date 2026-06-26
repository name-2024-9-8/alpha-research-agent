"""
Feature Store — Unified management of market data features.
Supports Price, Volume, Fundamental, and Alternative data sources.
Enables large-scale stock universe computation with Polars.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Optional

import numpy as np
import polars as pl

logger = logging.getLogger(__name__)


class FeatureColumn:
    """Descriptor for a computed feature."""
    def __init__(self, name: str, category: str, formula: str, params: dict = None):
        self.name = name
        self.category = category  # price / volume / fundamental / alternative
        self.formula = formula
        self.params = params or {}


class FeatureStore:
    """
    Centralized feature computation engine.

    Supported features:
    - Price: close, open, high, low, returns, log_returns, log_return_1d, ...
    - Volume: volume, log_volume, volume_ratio, volume_change, adv_volume, ...
    - Volatility: realized_vol, vol_ratio, vol_zscore, ...
    - Technical: ma5, ma10, ma20, ma60, ma200, rsi, macd, bollinger, ...
    - Cross-sectional: rank, zscore, percentile, ...

    All computations use Polars for vectorized performance.
    """

    # Predefined feature definitions
    FEATURES: dict[str, FeatureColumn] = {}

    @classmethod
    def _ensure_registered(cls):
        """Register built-in features if not already registered."""
        if cls.FEATURES:
            return
        from datetime import datetime, timezone
        # Price features
        cls.register("returns", "price", "close.pct_change(1)", {"window": 1})
        cls.register("log_returns", "price", "log(close_t1 / close_t0)", {"window": 1})
        cls.register("log_return_1d", "price", "log(close / close.shift(1))", {"window": 1})
        # Volume features
        cls.register("volume_ratio", "volume", "volume / adv_volume", {"window": 20})
        cls.register("adv_volume", "volume", "volume.rolling_mean(window)", {"window": 20})
        cls.register("volume_change", "volume", "volume.diff(1)", {"window": 1})
        # Volatility features
        cls.register("realized_vol", "volatility", "returns.rolling_std(window)", {"window": 20})
        cls.register("vol_ratio", "volatility", "short_vol / long_vol", {"short": 5, "long": 20})
        cls.register("vol_zscore", "volatility", "(realized_vol - mean) / std", {"window": 60})
        # Technical features
        cls.register("rsi", "technical", "relative_strength_index", {"window": 14})
        cls.register("macd", "technical", "ema_fast - ema_slow", {"fast": 12, "slow": 26, "signal": 9})
        cls.register("bollinger_upper", "technical", "ma + mult * std", {"window": 20, "mult": 2.0})
        cls.register("bollinger_lower", "technical", "ma - mult * std", {"window": 20, "mult": 2.0})
        # Cross-sectional features
        cls.register("rank", "cross_sectional", "cross_sectional_rank", {"window": None})
        cls.register("zscore", "cross_sectional", "(value - mean) / std", {"window": 20})
        cls.register("percentile", "cross_sectional", "rank / max_rank * 100", {"window": None})
        # Momentum
        cls.register("momentum", "price", "close / close.shift(window) - 1", {"window": 20})

    @classmethod
    def register(cls, name: str, category: str, formula: str, params: dict = None):
        cls.FEATURES[name] = FeatureColumn(name, category, formula, params or {})

    @classmethod
    def compute_batch(
        cls,
        df: pl.DataFrame,
        feature_names: list[str],
        group_by: list[str] = ["symbol"],
        date_col: str = "date",
    ) -> pl.DataFrame:
        """Compute a batch of features on OHLCV data."""
        cls._ensure_registered()
        result = df.clone()

        for fname in feature_names:
            if fname in cls.FEATURES:
                feat = cls.FEATURES[fname]
                try:
                    result = cls._compute_feature(result, feat, group_by, date_col)
                except Exception as e:
                    logger.warning("Failed to compute feature {}: {}", fname, e)
            elif fname in df.columns:
                # Already exists
                pass
            else:
                logger.warning("Unknown feature: {}", fname)

        return result

    @classmethod
    def _compute_feature(cls, df: pl.DataFrame, feat: FeatureColumn, group_by: list[str], date_col: str) -> pl.DataFrame:
        """Compute a single feature."""
        name = feat.name

        if name == "returns":
            return df.with_columns(
                pl.col("close").pct_change(1).over(group_by).alias(name)
            )
        elif name == "log_returns":
            return df.with_columns(
                (pl.col("close").log() - pl.col("close").log().shift(1)).over(group_by).alias(name)
            )
        elif name == "volume_ratio":
            window = feat.params.get("window", 20)
            adv = pl.col("volume").rolling_mean(window).over(group_by)
            return df.with_columns(
                (pl.col("volume") / (adv + 1)).alias(name)
            )
        elif name == "adv_volume":
            window = feat.params.get("window", 20)
            return df.with_columns(
                pl.col("volume").rolling_mean(window).over(group_by).alias(name)
            )
        elif name == "realized_vol":
            window = feat.params.get("window", 20)
            return df.with_columns(
                pl.col("returns").rolling_std(window).over(group_by).alias(name)
            )
        elif name == "rsi":
            window = feat.params.get("window", 14)
            return df.with_columns(
                cls._rsi("close", window).over(group_by).alias(name)
            )
        elif name == "bollinger_upper":
            window = feat.params.get("window", 20)
            mult = feat.params.get("mult", 2.0)
            ma = pl.col("close").rolling_mean(window).over(group_by)
            std = pl.col("close").rolling_std(window).over(group_by)
            return df.with_columns((ma + mult * std).alias(name))
        elif name == "bollinger_lower":
            window = feat.params.get("window", 20)
            mult = feat.params.get("mult", 2.0)
            ma = pl.col("close").rolling_mean(window).over(group_by)
            std = pl.col("close").rolling_std(window).over(group_by)
            return df.with_columns((ma - mult * std).alias(name))
        elif name == "macd":
            fast = feat.params.get("fast", 12)
            slow = feat.params.get("slow", 26)
            signal = feat.params.get("signal", 9)
            ema_fast = pl.col("close").rolling_mean(fast).over(group_by)
            ema_slow = pl.col("close").rolling_mean(slow).over(group_by)
            return df.with_columns((ema_fast - ema_slow).alias(name))
        elif name == "rank":
            window = feat.params.get("window")
            if window:
                return df.with_columns(
                    pl.col("close").rolling_rank(window).over(group_by).alias(name)
                )
            return df.with_columns(
                pl.col("close").rank(method="average", descending=False).over(["date"]).alias(name)
            )
        elif name == "zscore":
            window = feat.params.get("window", 20)
            ma = pl.col("close").rolling_mean(window).over(group_by)
            std = pl.col("close").rolling_std(window).over(group_by)
            return df.with_columns(
                ((pl.col("close") - ma) / (std + 1e-10)).alias(name)
            )
        elif name == "momentum":
            window = feat.params.get("window", 20)
            return df.with_columns(
                (pl.col("close") / pl.col("close").shift(window) - 1).over(group_by).alias(name)
            )
        elif name == "volatility_ratio":
            short_w = feat.params.get("short", 5)
            long_w = feat.params.get("long", 20)
            short_vol = pl.col("returns").rolling_std(short_w).over(group_by)
            long_vol = pl.col("returns").rolling_std(long_w).over(group_by)
            return df.with_columns(
                (short_vol / (long_vol + 1e-10)).alias(name)
            )
        else:
            # Generic: try to compute from formula
            return df

    @staticmethod
    def _rsi(column: str, window: int) -> pl.Expr:
        """Compute RSI using rolling window."""
        delta = pl.col(column).diff()
        gain = delta.clip(lower_bound=0.0)
        loss = (-delta).clip(lower_bound=0.0)
        avg_gain = gain.rolling_mean(window)
        avg_loss = loss.rolling_mean(window)
        rs = avg_gain / (avg_loss + 1e-10)
        return 100 - (100 / (1 + rs))

    # ── Synthetic Data Generation ──────────────────────────────────

    @staticmethod
    def generate_ohlcv(
        n_symbols: int = 500,
        n_days: int = 1200,
        start_price: float = 100.0,
        seed: int = 42,
    ) -> pl.DataFrame:
        """Generate synthetic OHLCV data for testing."""
        rng = np.random.RandomState(seed)
        start = datetime(2020, 1, 1)

        records = []
        for sym_idx in range(n_symbols):
            sym = f"SYM_{sym_idx:04d}"
            price = start_price + rng.uniform(-50, 50)
            drift = rng.normal(0.0002, 0.001)

            for day in range(n_days):
                # Skip weekends
                current_date = start + __import__("datetime").timedelta(days=day)
                if current_date.weekday() >= 5:
                    continue

                ret = rng.normal(drift, 0.02)
                price *= (1 + ret)

                intraday_vol = abs(ret) * rng.uniform(0.5, 2.0)
                records.append({
                    "date": current_date.strftime("%Y-%m-%d"),
                    "symbol": sym,
                    "open": round(price * (1 + rng.uniform(-intraday_vol, intraday_vol * 0.5)), 4),
                    "high": round(price * (1 + intraday_vol), 4),
                    "low": round(price * (1 - intraday_vol), 4),
                    "close": round(price, 4),
                    "volume": max(1000, int(rng.lognormal(14, 1.5))),
                    "turnover": round(abs(rng.normal(0.02, 0.01)), 6),
                })

        df = pl.DataFrame(records)
        if "date" in df.columns:
            df = df.with_columns(pl.col("date").str.to_date())
        return df

    def get_available_features(self, category: Optional[str] = None) -> list[str]:
        """List available features, optionally filtered by category."""
        if category:
            return [f.name for f in self.FEATURES.values() if f.category == category]
        return list(self.FEATURES.keys())
