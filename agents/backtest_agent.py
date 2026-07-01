"""
Backtest Agent — Professional backtesting with Monte Carlo validation,
data leakage detection, regime-aware evaluation, and WQB integration.

Supports dual modes:
- local: fast backtest on local OHLCV data (seconds)
- wqb: submit to WorldQuant Brain for precise metrics (async, minutes-hours)
"""

from __future__ import annotations

import asyncio
import logging
import re
from datetime import datetime, timezone
from typing import Optional

import numpy as np
import polars as pl

from agents.critic_agent import DataLeakageDetector
from backtester.engine import BacktestEngine as LegacyBacktestEngine
from common.models import (
    BacktestMetrics,
    BacktestRequest,
    BacktestResponse,
    BacktestResult,
    DailySeries,
    DataLeakageReport,
    DataLeakageType,
    WQBQueryResponse,
    WQBSubmissionResponse,
)

logger = logging.getLogger(__name__)


class BacktestAgent(LegacyBacktestEngine):
    """
    Enhanced backtesting agent with:
    - Monte Carlo significance testing
    - Data leakage detection
    - Regime-aware performance decomposition
    - Walk-forward with configurable folds
    - OOS validation
    - WQB integration for precise backtest metrics
    """

    def run(self, request: BacktestRequest) -> BacktestResponse:
        """Execute enhanced backtest pipeline."""
        logger.info("Running enhanced backtest: {} [{}-{}]", request.expression[:60], request.start_date, request.end_date)

        # Load data
        df = self._load_data(request)

        # Data leakage detection
        leakage = DataLeakageDetector.detect(request.expression, df.columns if hasattr(df, 'columns') else None)
        if leakage.severity != "none":
            logger.warning("Data leakage detected: {}", leakage.description)

        # Compute factor values
        factor_values = self._compute_factor(df, request.expression)

        # Compute forward returns
        df = self._add_forward_returns(df)

        # Compute metrics
        metrics = self._compute_metrics(df, factor_values, request)

        # Regime-aware decomposition
        metrics.regime_ic = self._regime_decomposition(df, factor_values)

        # Walk-forward validation
        if request.do_walk_forward:
            wf = self._walk_forward(df, factor_values, n_folds=5)
            metrics.walk_forward_scores = [round(s, 4) for s in wf]

        # OOS split
        if request.do_oos_test:
            train_ic, test_ic = self._oos_split(df, factor_values)
            metrics.train_ic_ir = round(train_ic, 4) if train_ic is not None else None
            metrics.test_ic_ir = round(test_ic, 4) if test_ic is not None else None

        # Monte Carlo significance testing
        mc = None
        if request.do_monte_carlo:
            mc = self._monte_carlo_test(df, factor_values, request.monte_carlo_simulations)
            metrics.mc_p_value = mc.get("p_value")
            metrics.mc_confidence = mc.get("confidence")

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
            leakage_detected=leakage if leakage.severity != "none" else None,
            monte_carlo_results=mc if request.do_monte_carlo else None,
        )

        warnings = []
        if metrics.is_overfit:
            warnings.append("Overfitting risk: train IC IR >> test IC IR")
        if metrics.is_high_turnover:
            warnings.append(f"High turnover ({metrics.turnover:.1%})")
        if metrics.is_low_quality:
            warnings.append("Low quality: IC IR and Sharpe both below threshold")
        if leakage.severity != "none":
            warnings.append(f"Data leakage risk: {leakage.description}")
        if request.do_monte_carlo and metrics.mc_p_value is not None:
            if metrics.mc_p_value < 0.05:
                warnings.append(f"Monte Carlo: statistically significant (p={metrics.mc_p_value:.3f})")
            else:
                warnings.append(f"Monte Carlo: not significant (p={metrics.mc_p_value:.3f})")

        return BacktestResponse(result=result, warnings=warnings, source="local")

    # ── WQB Submission ─────────────────────────────────────────────

    async def submit_to_wqb(self, request: BacktestRequest) -> WQBSubmissionResponse:
        """Submit alpha expression to WorldQuant Brain for backtesting."""
        from data_engine.wqb_client import WQBClient

        client = WQBClient()
        if not client.token:
            return WQBSubmissionResponse(
                success=False,
                alpha_id=request.alpha_id,
                expression=request.expression,
                message="WQB token not configured. Set WQB_TOKEN in .env",
                status="error",
            )

        resp = client.submit_alpha(
            expression=request.expression,
            instrument_type=request.wqb_instrument_type,
            universe=request.wqb_universe,
            delay=request.wqb_delay,
            neutralization=request.wqb_neutralization,
        )

        if not resp.get("success"):
            return WQBSubmissionResponse(
                success=False,
                alpha_id=request.alpha_id,
                expression=request.expression,
                message=resp.get("error", "Submission failed"),
                status="failed",
            )

        submission_id = resp.get("submission_id", "")
        logger.info("Alpha submitted to WQB: id=%s", submission_id)

        return WQBSubmissionResponse(
            success=True,
            submission_id=submission_id,
            alpha_id=request.alpha_id,
            expression=request.expression,
            message="Submitted to WorldQuant Brain",
            status="pending",
        )

    async def query_wqb_status(self, submission_id: str) -> WQBQueryResponse:
        """Poll WQB for alpha backtest results. Returns metrics when ready."""
        from data_engine.wqb_client import WQBClient

        client = WQBClient()
        if not client.token:
            return WQBQueryResponse(status="error", error="WQB token not configured")

        # Poll processing status
        status_resp = client.get_submission_status(submission_id)
        status = status_resp.get("status", "unknown")

        if status == "ready":
            # Fetch alpha details (metrics)
            details = client.get_alpha_details(submission_id)
            return WQBQueryResponse(
                submission_id=submission_id,
                status="ready",
                metrics=details,
            )
        elif status == "failed":
            return WQBQueryResponse(
                submission_id=submission_id,
                status="failed",
                error=details.get("errorMessage", "Processing failed") if (details := client.get_alpha_details(submission_id)) else None,
            )
        else:
            return WQBQueryResponse(
                submission_id=submission_id,
                status=status,
            )

    async def wait_for_wqb(
        self, submission_id: str, alpha_id: str, expression: str,
        max_wait: int = 600, poll_interval: int = 10,
    ) -> WQBQueryResponse:
        """Wait for WQB processing to complete, then return metrics."""
        logger.info("Waiting for WQB result: submission_id=%s (max %ds)", submission_id, max_wait)
        elapsed = 0
        while elapsed < max_wait:
            resp = await self.query_wqb_status(submission_id)
            if resp.status in ("ready", "failed", "error"):
                return resp
            await asyncio.sleep(poll_interval)
            elapsed += poll_interval

        return WQBQueryResponse(
            submission_id=submission_id,
            alpha_id=alpha_id,
            expression=expression,
            status="timeout",
            error=f"Timed out after {max_wait}s",
        )

    def _add_forward_returns(self, df: pl.DataFrame) -> pl.DataFrame:
        """Add forward return columns."""
        return df.with_columns([
            pl.col("close").shift(-1).alias("close_t1"),
            pl.col("close").shift(-5).alias("close_t5"),
        ]).with_columns([
            ((pl.col("close_t1") - pl.col("close")) / pl.col("close")).alias("fr_1d"),
            ((pl.col("close_t5") - pl.col("close")) / pl.col("close")).alias("fr_5d"),
        ]).drop(["close_t1", "close_t5"])

    def _regime_decomposition(self, df: pl.DataFrame, factor: pl.Series) -> dict[str, float]:
        """Decompose IC by market regime."""
        fv = factor.to_numpy() if isinstance(factor, pl.Series) else np.array(factor)
        fr_col = "fr_1d" if "fr_1d" in df.columns else "forward_return"
        fr = df.get_column(fr_col).to_numpy()

        regimes = {"bull": [], "bear": [], "sideways": [], "high_vol": []}

        # Classify each day into a regime based on return sign and magnitude
        for i, (f, r) in enumerate(zip(fv, fr)):
            if np.isnan(f) or np.isnan(r):
                continue
            abs_r = abs(r)
            if r > 0.005:
                regimes["bull"].append((f, r))
            elif r < -0.005:
                regimes["bear"].append((f, r))
            elif abs_r < 0.01:
                regimes["sideways"].append((f, r))
            else:
                regimes["high_vol"].append((f, r))

        result = {}
        for regime, pairs in regimes.items():
            if len(pairs) < 10:
                continue
            fv_v = np.array([p[0] for p in pairs])
            fr_v = np.array([p[1] for p in pairs])
            valid = ~(np.isnan(fv_v) | np.isnan(fr_v))
            if valid.sum() < 5:
                continue
            ic = float(np.corrcoef(fv_v[valid], fr_v[valid])[0, 1]) if valid.sum() > 2 else 0.0
            result[regime] = round(ic, 6)

        return result

    def _monte_carlo_test(self, df: pl.DataFrame, factor: pl.Series, n_sims: int = 1000) -> dict:
        """Monte Carlo permutation test for statistical significance."""
        fv = factor.to_numpy() if isinstance(factor, pl.Series) else np.array(factor)
        fr_col = "fr_1d" if "fr_1d" in df.columns else "forward_return"
        fr = df.get_column(fr_col).to_numpy()

        # Compute observed IC
        valid = ~(np.isnan(fv) | np.isnan(fr))
        fv_clean = fv[valid]
        fr_clean = fr[valid]
        if len(fv_clean) <= 10:
            return {"observed_ic": 0.0, "mean_permuted_ic": 0.0, "std_permuted_ic": 0.0,
                    "p_value": 1.0, "confidence": 0.0, "n_simulations": n_sims}
        fv_std = np.std(fv_clean)
        fr_std = np.std(fr_clean)
        if fv_std < 1e-12 or fr_std < 1e-12:
            return {"observed_ic": 0.0, "mean_permuted_ic": 0.0, "std_permuted_ic": 0.0,
                    "p_value": 1.0, "confidence": 0.0, "n_simulations": n_sims}
        observed_ic = float(np.corrcoef(fv_clean, fr_clean)[0, 1])
        if np.isnan(observed_ic):
            observed_ic = 0.0

        # Permutation test: shuffle returns and recompute IC
        rng = np.random.RandomState(42)
        permuted_ics = []
        for _ in range(n_sims):
            shuffled = fr_clean.copy()
            rng.shuffle(shuffled)
            perm_ic = float(np.corrcoef(fv_clean, shuffled)[0, 1]) if len(shuffled) > 10 else 0.0
            if np.isnan(perm_ic):
                perm_ic = 0.0
            permuted_ics.append(perm_ic)

        permuted_ics = np.array(permuted_ics)
        # Filter NaN from permutations
        permuted_ics = permuted_ics[~np.isnan(permuted_ics)]

        # Two-tailed p-value
        if len(permuted_ics) == 0:
            p_value = 1.0
        else:
            p_value = float(np.mean(np.abs(permuted_ics) >= abs(observed_ic)))
        confidence = 1.0 - p_value

        return {
            "observed_ic": round(observed_ic, 6),
            "mean_permuted_ic": round(float(np.mean(permuted_ics)) if len(permuted_ics) > 0 else 0.0, 6),
            "std_permuted_ic": round(float(np.std(permuted_ics)) if len(permuted_ics) > 0 else 0.0, 6),
            "p_value": round(p_value, 6),
            "confidence": round(confidence, 4),
            "n_simulations": n_sims,
        }
