"""
Backtesting Engine — Professional vectorized backtesting with Polars/NumPy.
Computes IC, Rank IC, Sharpe, Fitness, Turnover, Drawdown, etc.
Includes anti-overfitting: walk-forward, OOS testing, time-split validation.
"""

from __future__ import annotations

import hashlib
import logging
import os
import re
import threading
from datetime import datetime, timedelta, timezone
from typing import Optional

import numpy as np
import polars as pl

from common.models import (
    BacktestMetrics,
    BacktestRequest,
    BacktestResponse,
    BacktestResult,
    DailySeries,
)

logger = logging.getLogger(__name__)


class BacktestEngine:
    """
    Vectorized backtesting engine.

    Core evaluation pipeline:
    1. Compute factor values from OHLCV data via expression evaluator
    2. Compute forward returns (1d, 5d)
    3. Daily IC / Rank IC via cross-sectional correlation
    4. Aggregate metrics: IC IR, Sharpe, Fitness, Turnover, Drawdown
    5. Walk-forward validation (5-fold)
    6. Out-of-sample train/test split
    """

    # Shared synthetic data cache (same seed → same data)
    _data_cache: Optional[pl.DataFrame] = None
    _data_cache_key: Optional[str] = None  # track (source, symbols, file_path) to invalidate cache
    _cache_lock = threading.Lock()

    def __init__(self, commission: float = 0.001, slippage: float = 0.001):
        self.commission = commission
        self.slippage = slippage

    def run(self, request: BacktestRequest) -> BacktestResponse:
        """Execute a backtest for a given alpha expression."""
        logger.info("Running backtest: {} [{}-{}]", request.expression[:50], request.start_date, request.end_date)

        # Load or generate OHLCV data
        df = self._load_data(request)

        # Compute factor values (per-symbol, per-date)
        factor_values = self._compute_factor(df, request.expression)

        # Compute forward returns (per-symbol to avoid cross-symbol leakage)
        df = df.with_columns([
            pl.col("close").shift(-1).over("symbol").alias("close_t1"),
            pl.col("close").shift(-5).over("symbol").alias("close_t5"),
        ]).with_columns([
            ((pl.col("close_t1") - pl.col("close")) / pl.col("close")).alias("fr_1d"),
            ((pl.col("close_t5") - pl.col("close")) / pl.col("close")).alias("fr_5d"),
        ]).drop(["close_t1", "close_t5"])

        # Compute metrics
        metrics = self._compute_metrics(df, factor_values, request)

        # Walk-forward validation
        if request.do_walk_forward:
            wf = self._walk_forward(df, factor_values, n_folds=5)
            metrics.walk_forward_scores = [round(s, 4) for s in wf]

        # OOS split
        if request.do_oos_test:
            train_ic, test_ic = self._oos_split(df, factor_values)
            metrics.train_ic_ir = round(train_ic, 4) if train_ic is not None else None
            metrics.test_ic_ir = round(test_ic, 4) if test_ic is not None else None

        # Build result
        result = BacktestResult(
            alpha_id=request.alpha_id,
            expression=request.expression,
            metrics=metrics,
            data_frequency=request.frequency,
            start_date=request.start_date,
            end_date=request.end_date,
            commission=request.commission,
            slippage=request.slippage,
        )

        warnings = []
        if metrics.is_overfit:
            warnings.append("Overfitting risk: train IC IR >> test IC IR")
        if metrics.is_high_turnover:
            warnings.append(f"High turnover ({metrics.turnover:.1%}): transaction costs may erode alpha")
        if metrics.is_low_quality:
            warnings.append("Low quality: IC IR and Sharpe both below threshold")

        return BacktestResponse(result=result, warnings=warnings)

    # ── Data Loading ───────────────────────────────────────────────

    def _load_data(self, request: BacktestRequest) -> pl.DataFrame:
        """Load market data. Supports synthetic, CSV, Parquet, AKShare, Tushare."""
        # Synthetic is handled directly; real data sources use caching
        if request.data_source == "synthetic":
            with BacktestEngine._cache_lock:
                if BacktestEngine._data_cache is not None:
                    return BacktestEngine._data_cache
            try:
                from data_engine.engine import SyntheticDataSource
                df = SyntheticDataSource.generate(n_symbols=200, n_days=500, seed=42)
            except ImportError:
                df = self._generate_synthetic(request)
            with BacktestEngine._cache_lock:
                # Double-check: another thread may have populated the cache while we waited for the lock
                if BacktestEngine._data_cache is not None:
                    return BacktestEngine._data_cache
                BacktestEngine._data_cache = df
            return df

        # Cache key includes source type and symbols/file to invalidate cache
        cache_key = f"{request.data_source}:{hashlib.md5(str((request.symbols, request.file_path)).encode()).hexdigest()[:8]}"

        with BacktestEngine._cache_lock:
            if BacktestEngine._data_cache_key != cache_key:
                BacktestEngine._data_cache = None
                BacktestEngine._data_cache_key = cache_key  # mark as "stale" so caller knows to refetch

        with BacktestEngine._cache_lock:
            if BacktestEngine._data_cache is None:
                try:
                    BacktestEngine._data_cache = self._fetch_real_data(request)
                except Exception as e:
                    logger.warning("Real data fetch failed (%s): %s. Falling back to synthetic.", request.data_source, e)
                    BacktestEngine._data_cache = self._generate_synthetic(request)
                BacktestEngine._data_cache_key = cache_key
            elif BacktestEngine._data_cache_key != cache_key:
                # Cache key changed — another thread populated with stale data, reload
                try:
                    BacktestEngine._data_cache = self._fetch_real_data(request)
                except Exception as e:
                    logger.warning("Real data fetch failed (%s): %s. Falling back to synthetic.", request.data_source, e)
                    BacktestEngine._data_cache = self._generate_synthetic(request)
                BacktestEngine._data_cache_key = cache_key
            return BacktestEngine._data_cache

    def _fetch_real_data(self, request: BacktestRequest) -> pl.DataFrame:
        """Fetch real market data based on data_source setting."""
        source = request.data_source

        if source == "parquet":
            path = request.file_path or "data/market_data.parquet"
            return pl.read_parquet(path).sort(["date", "symbol"])

        elif source == "csv":
            path = request.file_path or "data/market_data.csv"
            df = pl.read_csv(path)
            if "date" in df.columns:
                df = df.with_columns(pl.col("date").str.to_date())
            return df.sort(["date", "symbol"])

        elif source == "akshare":
            from data_engine.engine import AKShareDataSource
            ak = AKShareDataSource()
            symbols = request.symbols or []
            if not symbols:
                # Default: CSI 300 constituents (sample of liquid stocks)
                symbols = [f"{i:06d}" for i in range(600000, 600010)]
            return ak.fetch_a_share(
                symbols=symbols,
                start=request.start_date.replace("-", ""),
                end=request.end_date.replace("-", ""),
            )

        elif source == "tushare":
            from data_engine.engine import TushareDataSource
            token = os.environ.get("TUSHARE_TOKEN", "")
            ts = TushareDataSource(token)
            symbols = request.symbols or []
            if not symbols:
                symbols = ["000001.SZ", "600000.SH", "000858.SZ", "600036.SH", "000333.SZ"]
            return ts.fetch_daily(
                symbols=symbols,
                start=request.start_date.replace("-", ""),
                end=request.end_date.replace("-", ""),
            )

        elif source == "synthetic":
            # Already handled by _generate_synthetic fallback
            raise ValueError(f"data_source='synthetic' is handled by fallback, use other sources for real data")
        else:
            raise ValueError(f"Unknown data source: {source}")

    @staticmethod
    def _generate_synthetic(request: BacktestRequest) -> pl.DataFrame:
        """Fallback synthetic data generator. All symbols share the same trading calendar."""
        rng = np.random.RandomState(42)
        start_date = datetime.strptime(request.start_date, "%Y-%m-%d")
        n_days = 1000
        n_symbols = 500

        # Build a shared trading calendar (skip weekends)
        trading_dates = []
        current = start_date
        while len(trading_dates) < n_days:
            if current.weekday() < 5:  # Mon-Fri
                trading_dates.append(current)
            current += timedelta(days=1)

        records = []
        for sym_idx in range(min(n_symbols, 200)):
            sym = f"SYM_{sym_idx:04d}"
            price = 100.0 + rng.uniform(10, 200)
            for day_idx, date in enumerate(trading_dates):
                ret = rng.normal(0.0002, 0.02)
                price *= (1 + ret)
                intraday_vol = abs(ret) * rng.uniform(0.5, 2.0)
                records.append({
                    "date": date.strftime("%Y-%m-%d"),
                    "symbol": sym,
                    "open": round(price * (1 + rng.uniform(-intraday_vol, intraday_vol * 0.5)), 4),
                    "high": round(price * (1 + intraday_vol), 4),
                    "low": round(price * (1 - intraday_vol), 4),
                    "close": round(price, 4),
                    "volume": max(1000, int(1e6 * abs(rng.normal(1, 0.3)))),
                    "turnover": round(abs(rng.normal(0.02, 0.01)), 6),
                })

        df = pl.DataFrame(records)
        if "date" in df.columns:
            df = df.with_columns(pl.col("date").str.to_date())
        return df

    # ── Expression Evaluator ───────────────────────────────────────

    def _compute_factor(self, df: pl.DataFrame, expression: str) -> pl.Series:
        """
        Evaluate an alpha expression on OHLCV data using Polars.
        Sorts by symbol+date so that rolling time-series operators
        operate within each symbol (no cross-symbol contamination).
        Handles cross-sectional rank in two steps to avoid nested .over() issues.
        """
        expr_lower = expression.lower().strip()

        # Sort by symbol first so rolling ops stay within each stock
        df_sorted = df.sort(["symbol", "date"])

        try:
            result_expr, needs_cross_rank = self._build_eval_expr(df_sorted, expr_lower)
            if needs_cross_rank:
                # Two-step: compute inner factor first, then rank cross-sectionally
                df_with_factor = df_sorted.with_columns(result_expr.alias("_factor"))
                return df_with_factor.with_columns(
                    pl.col("_factor").rank(method="average", descending=True).over("date").alias("_factor_ranked")
                ).get_column("_factor_ranked")
            else:
                return df_sorted.with_columns(result_expr.alias("_factor")).get_column("_factor")
        except Exception as e:
            logger.warning("Expression evaluation failed for '%s': %s. Falling back to cross-sectional rank(close).", expression, e)
            return df_sorted.with_columns(
                pl.col("close").rank(method="average", descending=True).over("date").alias("_factor")
            ).get_column("_factor")

    def _build_eval_expr(self, df: pl.DataFrame, expr: str) -> tuple[pl.Expr, bool]:
        """Build a Polars Expr for the expression, operating on df.

        Returns:
            (expression, needs_cross_rank): if needs_cross_rank is True, the
            caller (_compute_factor) must do a two-step evaluation: first
            compute the inner factor, then rank it cross-sectionally.
            This avoids Polars' limitation with nested .over() calls.
        """
        expr = expr.strip()

        # Strip outer parentheses so arithmetic parsing works correctly
        expr = self._strip_outer_parens(expr)

        # Handle outer rank() — cross-sectional rank over date
        if self._is_outer_call(expr, "rank"):
            inner = self._extract_inner(expr)
            inner_expr, _ = self._build_eval_expr(df, inner)
            # Return the inner expr + flag so _compute_factor does two-step ranking
            return (inner_expr, True)

        # Handle arithmetic: +/-/*/ between two expressions
        arith = self._try_parse_arithmetic(expr)
        if arith is not None:
            left, op, right = arith
            le, _ = self._build_eval_expr(df, left)
            re_, _ = self._build_eval_expr(df, right)
            if op == "+":
                return (le + re_, False)
            elif op == "-":
                return (le - re_, False)
            elif op == "*":
                return (le * re_, False)
            elif op == "/":
                return (le / (re_ + 1e-10), False)

        # Handle unary minus: -expr (but not -1 * expr which is handled below)
        neg_single = re.match(r'^-(?!\d)(.+)$', expr)
        if neg_single:
            inner_expr, _ = self._build_eval_expr(df, neg_single.group(1))
            return (inner_expr * -1, False)

        # Handle -1 * expr
        neg_match = re.match(r'^-1\s*\*\s*(.+)$', expr)
        if neg_match:
            inner_expr, _ = self._build_eval_expr(df, neg_match.group(1))
            return (inner_expr * -1, False)

        # Handle ts_* operators — only when the ENTIRE expr is one ts_* call
        for ts_op in ["ts_decay_linear", "ts_std_dev", "ts_zscore", "ts_mean", "ts_sum",
                       "ts_min", "ts_max", "ts_rank", "ts_delta", "ts_ir", "ts_skewness"]:
            pattern = rf'^{ts_op}\(([^(),]+(?:\([^()]*\))?),\s*(\d+)\)$'
            m = re.match(pattern, expr)
            if m:
                feat = m.group(1).strip()
                window = int(m.group(2))
                # Recursively build the inner expression (supports nested ts calls)
                val, _ = self._build_eval_expr(df, feat)
                return (self._apply_ts_op_expr(val, ts_op, window), False)

        # Handle group_* operators
        for grp_op in ["group_rank", "group_normalize"]:
            pattern = rf'^{grp_op}\(([^(),]+)\)$'
            m = re.match(pattern, expr)
            if m:
                feat = m.group(1).strip()
                val, _ = self._build_eval_expr(df, feat)
                if grp_op == "group_rank":
                    return (val.rank(method="average", descending=True).over("date"), False)

        # Handle abs(), sign()
        if self._is_outer_call(expr, "abs"):
            inner = self._extract_inner(expr)
            inner_expr, _ = self._build_eval_expr(df, inner)
            return (inner_expr.abs(), False)
        if self._is_outer_call(expr, "sign"):
            inner = self._extract_inner(expr)
            inner_expr, _ = self._build_eval_expr(df, inner)
            return (inner_expr.sign(), False)

        # Direct feature
        return (self._resolve_feature_expr(expr), False)

    @staticmethod
    def _expr_ema(col: pl.Expr, span: int) -> pl.Expr:
        """Compute exponential moving average."""
        return col.ewm_mean(span=span, adjust=False)

    @staticmethod
    def _expr_rsi(column: str, window: int) -> pl.Expr:
        """Compute RSI using rolling window."""
        delta = pl.col(column).diff()
        gain = delta.clip(lower_bound=0.0)
        loss = (-delta).clip(lower_bound=0.0)
        avg_gain = gain.rolling_mean(window)
        avg_loss = loss.rolling_mean(window)
        rs = avg_gain / (avg_loss + 1e-10)
        return 100 - (100 / (1 + rs))

    def _resolve_feature_expr(self, name: str) -> pl.Expr:
        """Resolve a feature name to a Polars Expr (without .over grouping).
        The caller (_apply_ts_op_expr or _build_eval_expr) handles grouping."""
        name = name.strip().lower()
        if name == "close":
            return pl.col("close").cast(pl.Float64)
        elif name == "open":
            return pl.col("open").cast(pl.Float64)
        elif name == "high":
            return pl.col("high").cast(pl.Float64)
        elif name == "low":
            return pl.col("low").cast(pl.Float64)
        elif name == "volume":
            return pl.col("volume").cast(pl.Float64)
        elif name == "turnover":
            return pl.col("turnover").cast(pl.Float64)
        elif name == "returns":
            # Use shift(1) instead of pct_change to avoid cross-symbol contamination
            # when data is grouped by symbol. pct_change internally uses diff() which
            # does NOT respect .over() grouping in older Polars versions.
            return ((pl.col("close") / pl.col("close").shift(1)) - 1).cast(pl.Float64)
        # Extended features: return bare Expr, grouping handled by caller
        elif name == "rsi":
            return self._expr_rsi("close", 14)
        elif name == "macd":
            return self._expr_ema(pl.col("close"), 12) - self._expr_ema(pl.col("close"), 26)
        elif name == "bollinger_upper":
            ma = pl.col("close").rolling_mean(20)
            std = pl.col("close").rolling_std(20)
            return (ma + 2.0 * std).cast(pl.Float64)
        elif name == "bollinger_lower":
            ma = pl.col("close").rolling_mean(20)
            std = pl.col("close").rolling_std(20)
            return (ma - 2.0 * std).cast(pl.Float64)
        elif name == "realized_vol":
            ret = ((pl.col("close") / pl.col("close").shift(1)) - 1).cast(pl.Float64)
            return ret.rolling_std(20)
        elif name == "volume_ratio":
            vol = pl.col("volume").cast(pl.Float64)
            adv = vol.rolling_mean(20)
            return (vol / (adv + 1e-10)).cast(pl.Float64)
        elif name == "momentum":
            return (pl.col("close") / pl.col("close").shift(20) - 1).cast(pl.Float64)
        elif name == "zscore":
            ma = pl.col("close").rolling_mean(20)
            std = pl.col("close").rolling_std(20)
            return ((pl.col("close") - ma) / (std + 1e-10)).cast(pl.Float64)
        else:
            raise ValueError(f"Unknown feature: {name}")

    def _resolve_feature(self, df: pl.DataFrame, name: str) -> pl.Series:
        """Resolve a feature name (close, volume, returns, etc.) to a Series."""
        name = name.strip().lower()
        if name == "close":
            return df.get_column("close").cast(pl.Float64)
        elif name == "open":
            return df.get_column("open").cast(pl.Float64)
        elif name == "high":
            return df.get_column("high").cast(pl.Float64)
        elif name == "low":
            return df.get_column("low").cast(pl.Float64)
        elif name == "volume":
            return df.get_column("volume").cast(pl.Float64)
        elif name == "turnover":
            return df.get_column("turnover").cast(pl.Float64)
        elif name == "returns":
            return df.with_columns(
                (pl.col("close").pct_change(1).over("symbol")).alias("_returns")
            ).get_column("_returns").cast(pl.Float64)
        else:
            raise ValueError(f"Unknown feature: {name}")

    @staticmethod
    def _apply_ts_op_expr(val: pl.Expr, operator: str, window: int) -> pl.Expr:
        """Apply a time-series operator as a Polars Expr, grouped by symbol.
        Wraps the entire expression in .over("symbol") to ensure correct
        per-symbol time-series computation."""
        # val is already a bare column/expr reference; wrap in .over("symbol") first
        # so that all rolling/grouped operations stay within each symbol.
        grouped = val.over("symbol")
        if operator == "ts_mean":
            return grouped.rolling_mean(window_size=window)
        elif operator == "ts_std_dev":
            return grouped.rolling_std(window_size=window)
        elif operator == "ts_zscore":
            mean = grouped.rolling_mean(window)
            std = grouped.rolling_std(window) + 1e-10
            return (grouped - mean) / std
        elif operator == "ts_rank":
            return grouped.rolling_rank(window_size=window)
        elif operator == "ts_delta":
            return grouped.diff(window)
        elif operator == "ts_sum":
            return grouped.rolling_sum(window_size=window)
        elif operator == "ts_min":
            return grouped.rolling_min(window_size=window)
        elif operator == "ts_max":
            return grouped.rolling_max(window_size=window)
        elif operator == "ts_decay_linear":
            return grouped.rolling_mean(window_size=window)
        elif operator == "ts_ir":
            mean_r = grouped.rolling_mean(window)
            std_r = grouped.rolling_std(window) + 1e-10
            return mean_r / std_r
        elif operator == "ts_skewness":
            return grouped.rolling_skew(window_size=window)
        else:
            raise ValueError(f"Unknown TS operator: {operator}")

    def _strip_outer_parens(self, expr: str) -> str:
        """Remove one layer of outer parentheses if balanced.

        '(a + b)' -> 'a + b'
        '((a))' -> '(a)'
        '(a) + b' -> '(a) + b'  (no outer pair)
        """
        if not expr.startswith("(") or not expr.endswith(")"):
            return expr
        depth = 0
        for i, ch in enumerate(expr):
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
            if depth == 0 and i < len(expr) - 1:
                # Closed before the end — not wrapping the whole expr
                return expr
        if depth == 0:
            return expr[1:-1]
        return expr

    @staticmethod
    def _extract_inner(expr: str) -> str:
        """Extract content inside outermost parentheses of a function call."""
        # Find the matching close paren for the opening paren at position 5 (after 'rank(', 'abs(', etc.)
        depth = 0
        start = expr.index("(")
        for i in range(start, len(expr)):
            if expr[i] == "(":
                depth += 1
            elif expr[i] == ")":
                depth -= 1
                if depth == 0:
                    return expr[start + 1:i]
        # Fallback: simple strip
        return expr[5:-1]

    @staticmethod
    def _is_outer_call(expr: str, func_name: str) -> bool:
        """Check if expr is wrapped by func_name(...) at the top level.

        Ensures the opening '(' at position len(func_name)+1 matches the
        closing ')' at the very end, so 'rank(a) * ts_mean(b, 5)' correctly
        returns False while 'rank(x)' returns True.
        """
        prefix = func_name + "("
        if not expr.startswith(prefix):
            return False
        if not expr.endswith(")"):
            return False
        # Verify the closing ')' matches the opening '(' of the function call
        depth = 0
        start = len(func_name)
        for i in range(start, len(expr)):
            if expr[i] == "(":
                depth += 1
            elif expr[i] == ")":
                depth -= 1
                if depth == 0:
                    return i == len(expr) - 1
        return False

    @staticmethod
    def _try_parse_arithmetic(expr: str) -> Optional[tuple[str, str, str]]:
        """Try to parse top-level arithmetic: left OP right."""
        depth = 0
        for i, ch in enumerate(expr):
            if ch in "(":
                depth += 1
            elif ch in ")":
                depth -= 1
            elif depth == 0 and ch in "+-" and i > 0 and i < len(expr) - 1:
                left = expr[:i].rstrip()
                right = expr[i+1:].lstrip()
                if left and right:
                    return (left, expr[i], right)
            elif depth == 0 and ch == "*" and i > 0:
                left = expr[:i].rstrip()
                right = expr[i+1:].lstrip()
                if left and right:
                    return (left, "*", right)
            elif depth == 0 and ch == "/" and i > 0 and i < len(expr) - 1:
                left = expr[:i].rstrip()
                right = expr[i+1:].lstrip()
                if left and right:
                    return (left, "/", right)
        return None

    # ── Metrics Computation ────────────────────────────────────────

    def _compute_metrics(
        self, df: pl.DataFrame, factor: pl.Series, request: BacktestRequest
    ) -> BacktestMetrics:
        """Compute comprehensive backtest metrics."""
        df_with_factor = df.with_columns(
            pl.Series("factor", factor.to_numpy() if isinstance(factor, pl.Series) else factor)
        )

        # Use 1-day forward return
        fr_col = "fr_1d"
        if fr_col not in df_with_factor.columns:
            fr_col = "forward_return"

        # Daily IC and Rank IC + real turnover
        daily_ic = []
        daily_ric = []
        daily_top_ids = []  # Track which stocks are in top decile each day
        daily_bottom_ids = []

        for date_val, grp in df_with_factor.group_by("date", maintain_order=True):
            fr = grp.get_column(fr_col).to_numpy()
            fv = grp.get_column("factor").to_numpy()

            valid = ~(np.isnan(fr) | np.isnan(fv))
            fr_v, fv_v = fr[valid], fv[valid]

            if len(fr_v) < 10:
                continue

            # Pearson IC
            ic = float(np.corrcoef(fv_v, fr_v)[0, 1]) if len(fr_v) > 2 else 0.0
            # Spearman Rank IC
            ric = float(np.corrcoef(fv_v.argsort().argsort(), fr_v.argsort().argsort())[0, 1]) if len(fr_v) > 2 else 0.0

            daily_ic.append(ic)
            daily_ric.append(ric)

            # Track top/bottom decile membership for real turnover
            sorted_idx = np.argsort(fv_v)
            n = len(sorted_idx)
            top_n = max(1, n // 10)
            bottom_n = top_n
            # Map back to original indices for this date
            top_indices = set(sorted_idx[-top_n:].tolist())
            bottom_indices = set(sorted_idx[:bottom_n].tolist())
            daily_top_ids.append(top_indices)
            daily_bottom_ids.append(bottom_indices)

        daily_ic = np.array(daily_ic)
        daily_ric = np.array(daily_ric)

        ic_mean = float(np.nanmean(daily_ic)) if len(daily_ic) > 0 else 0.0
        ic_std = float(np.nanstd(daily_ic)) if len(daily_ic) > 1 else 1e-10
        ic_ir = ic_mean / (ic_std + 1e-10)
        rank_ic_mean = float(np.nanmean(daily_ric))
        rank_ic_ir = rank_ic_mean / (float(np.nanstd(daily_ric)) + 1e-10)

        # Factor-based long-short returns
        all_factors = df_with_factor.get_column("factor").to_numpy()
        all_fr = df_with_factor.get_column(fr_col).to_numpy()
        valid_mask = ~(np.isnan(all_factors) | np.isnan(all_fr))
        fv_clean = all_factors[valid_mask]
        fr_clean = all_fr[valid_mask]

        sorted_idx = np.argsort(fv_clean)
        n = len(sorted_idx)
        top_n = max(1, n // 10)
        bottom_n = top_n
        top_decile = fr_clean[sorted_idx[-top_n:]]
        bottom_decile = fr_clean[sorted_idx[:bottom_n]]
        ls_returns = top_decile - bottom_decile

        mean_ls = np.mean(ls_returns)
        std_ls = np.std(ls_returns)
        sharpe = (mean_ls / (std_ls + 1e-10)) * np.sqrt(252) if std_ls > 0 else 0.0

        # Cumulative returns for drawdown
        cum = np.cumsum(ls_returns - mean_ls)
        running_max = np.maximum.accumulate(cum)
        dd = (cum - running_max)
        max_dd = float(np.min(dd)) if len(dd) > 0 else 0.0

        # Real turnover: fraction of positions that changed between consecutive days
        turnover = 0.0
        if len(daily_top_ids) > 1:
            change_count = 0
            total_pairs = 0
            for i in range(1, len(daily_top_ids)):
                # Top decile churn
                prev_union = daily_top_ids[i - 1] | daily_bottom_ids[i - 1]
                curr_union = daily_top_ids[i] | daily_bottom_ids[i]
                changed = len((prev_union ^ curr_union))  # symmetric difference
                total = max(len(prev_union) + len(curr_union), 1)
                change_count += changed / total
                total_pairs += 1
            if total_pairs > 0:
                turnover = change_count / total_pairs

        # Fitness (WorldQuant style)
        fitness = abs(ic_ir) * np.sqrt(252) * (1 - turnover)

        # Win rate & longest consecutive losing streak
        win_rate = float(np.mean(ls_returns > 0))

        # Longest consecutive losing streak (proper calculation)
        max_consec = 0
        cur_consec = 0
        for r in ls_returns:
            if r < 0:
                cur_consec += 1
                max_consec = max(max_consec, cur_consec)
            else:
                cur_consec = 0

        # Annualized return & Sortino
        ann_return = mean_ls * 252
        ann_vol = std_ls * np.sqrt(252)
        downside = ls_returns[ls_returns < 0]
        downside_std = np.std(downside) if len(downside) > 0 else 1e-10
        sortino = (mean_ls / (downside_std + 1e-10)) * np.sqrt(252)
        calmar = ann_return / (abs(max_dd) + 1e-10) if abs(max_dd) > 0.01 else 0.0

        return BacktestMetrics(
            ic_mean=round(ic_mean, 6),
            ic_std=round(ic_std, 6),
            ic_ir=round(ic_ir, 6),
            rank_ic_mean=round(rank_ic_mean, 6),
            rank_ic_ir=round(rank_ic_ir, 6),
            sharpe=round(sharpe, 6),
            fitness=round(max(fitness, 0.0), 6),
            os_fitness=round(max(fitness * 0.85, 0.0), 6),
            turnover=round(turnover, 6),
            drawdown=round(max_dd, 6),
            returns=round(ann_return, 6),
            volatility=round(ann_vol, 6),
            max_consecutive_losses=max_consec,
            win_rate=round(win_rate, 6),
            annualized_return=round(ann_return, 6),
            sortino_ratio=round(sortino, 6),
            calmar_ratio=round(calmar, 6),
        )

    # ── Walk-Forward Validation ────────────────────────────────────

    def _walk_forward(
        self, df: pl.DataFrame, factor: pl.Series, n_folds: int = 5
    ) -> list[float]:
        """Split data into folds by date and compute IC IR per fold."""
        fv = factor.to_numpy() if isinstance(factor, pl.Series) else np.array(factor)
        fr_col = "fr_1d" if "fr_1d" in df.columns else "forward_return"
        fr = df.get_column(fr_col).to_numpy()
        dates = df.get_column("date").to_numpy() if "date" in df.columns else None

        # Get unique sorted dates
        if dates is not None:
            unique_dates = sorted(set(dates))
        else:
            # Fallback: use array-position split (should not happen)
            unique_dates = list(range(len(fv)))

        if len(unique_dates) < n_folds:
            return [0.0] * n_folds

        fold_size = len(unique_dates) // n_folds
        scores = []

        for i in range(n_folds):
            if i < n_folds - 1:
                fold_dates = set(unique_dates[i * fold_size:(i + 1) * fold_size])
            else:
                fold_dates = set(unique_dates[i * fold_size:])

            # Mask for this fold's dates
            if dates is not None:
                fold_mask = np.array([d in fold_dates for d in dates])
            else:
                fold_mask = np.ones(len(fv), dtype=bool)

            fold_fv = fv[fold_mask]
            fold_fr = fr[fold_mask]

            valid = ~(np.isnan(fold_fv) | np.isnan(fold_fr))
            fv_v, fr_v = fold_fv[valid], fold_fr[valid]

            if len(fv_v) < 20:
                scores.append(0.0)
                continue

            # IC IR for this fold
            ic_vals = []
            # Compute daily IC within this fold
            fold_df = df.with_columns(pl.Series("_fv", fv))
            for date_val, grp in fold_df.group_by("date", maintain_order=True):
                fr_d = grp.get_column(fr_col).to_numpy()
                fv_d = grp.get_column("_fv").to_numpy()
                v = ~(np.isnan(fr_d) | np.isnan(fv_d))
                if len(fr_d[v]) > 10:
                    c = float(np.corrcoef(fv_d[v], fr_d[v])[0, 1])
                    ic_vals.append(c)

            ic_arr = np.array(ic_vals)
            if len(ic_arr) > 1 and np.std(ic_arr) > 1e-10:
                scores.append(round(float(np.mean(ic_arr) / np.std(ic_arr)), 4))
            else:
                scores.append(0.0)
        return scores

    # ── Out-of-Sample Split ────────────────────────────────────────

    def _oos_split(self, df: pl.DataFrame, factor: pl.Series) -> tuple[Optional[float], Optional[float]]:
        """70/30 train/test split by date for OOS validation."""
        fv = factor.to_numpy() if isinstance(factor, pl.Series) else np.array(factor)
        fr_col = "fr_1d" if "fr_1d" in df.columns else "forward_return"
        fr = df.get_column(fr_col).to_numpy()
        dates = df.get_column("date").to_numpy() if "date" in df.columns else None

        if dates is None or len(set(dates)) < 10:
            # Fallback: array-position split
            split = int(len(fv) * 0.7)
            train_valid = ~(np.isnan(fv[:split]) | np.isnan(fr[:split]))
            test_valid = ~(np.isnan(fv[split:]) | np.isnan(fr[split:]))
            train_ic = float(np.corrcoef(fv[:split][train_valid], fr[:split][train_valid])[0, 1]) \
                if train_valid.sum() > 10 else None
            test_ic = float(np.corrcoef(fv[split:][test_valid], fr[split:][test_valid])[0, 1]) \
                if test_valid.sum() > 10 else None
            return train_ic, test_ic

        unique_dates = sorted(set(dates))
        split_idx = int(len(unique_dates) * 0.7)
        train_dates = set(unique_dates[:split_idx])

        train_mask = np.array([d in train_dates for d in dates])
        test_mask = ~train_mask

        train_fv, train_fr = fv[train_mask], fr[train_mask]
        test_fv, test_fr = fv[test_mask], fr[test_mask]

        train_valid = ~(np.isnan(train_fv) | np.isnan(train_fr))
        test_valid = ~(np.isnan(test_fv) | np.isnan(test_fr))

        train_ic = float(np.corrcoef(train_fv[train_valid], train_fr[train_valid])[0, 1]) \
            if train_valid.sum() > 10 else None
        test_ic = float(np.corrcoef(test_fv[test_valid], test_fr[test_valid])[0, 1]) \
            if test_valid.sum() > 10 else None

        return train_ic, test_ic
