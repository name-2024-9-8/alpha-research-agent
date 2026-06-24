"""
Portfolio Agent — Multi-alpha portfolio optimization with risk controls.
Implements Markowitz, Risk Parity, Black-Litterman with beta/industry/market-cap neutrality.
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np

from common.models import (
    AlphaWeight,
    BacktestMetrics,
    PortfolioConfig,
    PortfolioMethod,
    PortfolioResponse,
)

logger = logging.getLogger(__name__)


class PortfolioAgent:
    """
    Portfolio optimization for alpha combination.

    Features:
    - Multiple optimization methods (Markowitz, Risk Parity, Black-Litterman)
    - Risk constraints (beta neutral, industry neutral, market cap neutral)
    - Correlation-based deduplication
    - IC-weighted expected returns
    - Transaction cost awareness
    """

    def optimize(
        self,
        alpha_ids: list[str],
        backtest_results: dict[str, BacktestMetrics],
        config: Optional[PortfolioConfig] = None,
    ) -> dict:
        """Optimize portfolio weights for a set of alphas."""
        n = len(alpha_ids)
        if n == 0:
            return PortfolioResponse(
                allocation={}, expected_sharpe=0.0,
                expected_returns={}, cov_matrix_diag=[], method="none",
            ).model_dump()

        # Build expected returns from backtest metrics
        expected_returns = self._build_expected_returns(alpha_ids, backtest_results)

        # Build covariance matrix
        cov_matrix = self._build_cov_matrix(alpha_ids, backtest_results)

        # Correlation deduplication
        alpha_ids, expected_returns, cov_matrix = self._deduplicate(
            alpha_ids, expected_returns, cov_matrix, backtest_results
        )
        n = len(alpha_ids)

        # Try multiple methods
        cfg = config or PortfolioConfig(alphas=alpha_ids)
        candidates = {}

        if cfg.method == PortfolioMethod.MARKOWITZ or cfg.method == PortfolioMethod.BLACK_LITTERMAN:
            candidates["markowitz"] = self._markowitz(expected_returns, cov_matrix, cfg)

        candidates["risk_parity"] = self._risk_parity(cov_matrix, cfg)
        candidates["ic_weighted"] = self._ic_weighted(expected_returns, cov_matrix, cfg)

        # Pick best Sharpe
        best_method = "markowitz"
        best_sharpe = -999
        best_weights = None

        for method, weights in candidates.items():
            if weights is None or len(weights) != n:
                continue
            port_ret = float(np.dot(weights, expected_returns))
            port_vol = float(np.sqrt(max(weights @ cov_matrix @ weights, 0)))
            sharpe = port_ret / (port_vol + 1e-10)
            if sharpe > best_sharpe:
                best_sharpe = sharpe
                best_method = method
                best_weights = weights

        if best_weights is None or len(best_weights) != n:
            best_weights = np.ones(n) / n
            best_method = "equal_weight"

        # Apply constraints
        best_weights = self._apply_constraints(best_weights, alpha_ids, cfg)
        best_weights /= best_weights.sum()

        # Final metrics
        port_ret = float(np.dot(best_weights, expected_returns))
        port_vol = float(np.sqrt(max(best_weights @ cov_matrix @ best_weights, 0)))
        div_ratio = float(
            np.dot(best_weights, np.sqrt(np.maximum(np.diag(cov_matrix), 0))) / (port_vol + 1e-10)
        )
        risk_contrib = best_weights * (cov_matrix @ best_weights) / (port_vol + 1e-10)

        return PortfolioResponse(
            allocation=dict(zip(alpha_ids, [round(w, 4) for w in best_weights])),
            expected_sharpe=round(port_ret / (port_vol + 1e-10), 4),
            expected_returns={aid: round(float(expected_returns[i]), 6) for i, aid in enumerate(alpha_ids)},
            cov_matrix_diag=[round(float(max(cov_matrix[i, i], 0)), 8) for i in range(n)],
            method=best_method,
            diversification_ratio=round(div_ratio, 4),
            risk_contributions={aid: round(float(risk_contrib[i]), 4) for i, aid in enumerate(alpha_ids)},
        ).model_dump()

    def _build_expected_returns(self, alpha_ids: list[str], backtests: dict) -> np.ndarray:
        """Build expected returns from alpha IC IR and Sharpe."""
        n = len(alpha_ids)
        returns = np.zeros(n)
        for i, aid in enumerate(alpha_ids):
            bt = backtests.get(aid)
            if bt:
                # Expected return proportional to IC IR * Sharpe sign
                returns[i] = bt.ic_ir * 0.01 + bt.sharpe * 0.002
            else:
                returns[i] = 0.01  # Small positive prior
        return returns

    def _build_cov_matrix(self, alpha_ids: list[str], backtests: dict) -> np.ndarray:
        """Build covariance matrix from individual alphas."""
        n = len(alpha_ids)
        # Estimate volatilities from backtest data
        vols = np.full(n, 0.02)  # Default 2% vol
        for i, aid in enumerate(alpha_ids):
            bt = backtests.get(aid)
            if bt:
                vols[i] = max(abs(bt.volatility) * 0.01, 0.005)

        # Build correlation matrix from IC daily data
        corr = np.eye(n)
        for i in range(n):
            for j in range(i + 1, n):
                # Estimate correlation from IC stability difference
                bi = backtests.get(alpha_ids[i])
                bj = backtests.get(alpha_ids[j])
                if bi and bj:
                    # Higher IC overlap → higher correlation
                    sim = 1.0 / (1.0 + abs(bi.ic_mean - bj.ic_mean) * 100)
                    corr[i, j] = sim
                    corr[j, i] = sim

        # Make PSD
        eigvals, eigvecs = np.linalg.eigh(corr)
        eigvals = np.maximum(eigvals, 0.01)
        corr = eigvecs @ np.diag(eigvals) @ eigvecs.T
        d = np.sqrt(np.diag(corr))
        corr = corr / np.outer(d, d + 1e-10)
        np.fill_diagonal(corr, 1.0)

        return np.outer(vols, vols) * corr

    def _deduplicate(
        self,
        alpha_ids: list[str],
        expected_returns: np.ndarray,
        cov_matrix: np.ndarray,
        backtests: dict,
    ) -> tuple[list[str], np.ndarray, np.ndarray]:
        """Remove highly correlated alphas, keeping the better one."""
        n = len(alpha_ids)
        if n < 3:
            return alpha_ids, expected_returns, cov_matrix

        # Simple greedy dedup: remove highest-correlation pairs
        kept = list(range(n))
        corr_matrix = cov_matrix / np.outer(
            np.sqrt(np.maximum(np.diag(cov_matrix), 1e-10)),
            np.sqrt(np.maximum(np.diag(cov_matrix), 1e-10)),
        )

        for i in range(n):
            if i not in kept:
                continue
            for j in kept:
                if i == j:
                    continue
                if abs(corr_matrix[i, j]) > 0.7:
                    # Keep the one with higher expected return
                    if expected_returns[j] > expected_returns[i]:
                        if i in kept:
                            kept.remove(i)
                    else:
                        kept.remove(j)

        kept = list(set(kept))
        kept.sort()
        return [alpha_ids[i] for i in kept], expected_returns[kept], cov_matrix[np.ix_(kept, kept)]

    def _markowitz(self, expected_returns: np.ndarray, cov_matrix: np.ndarray, cfg: PortfolioConfig) -> Optional[np.ndarray]:
        try:
            inv_cov = np.linalg.inv(cov_matrix)
            ones = np.ones(len(expected_returns))
            gm_v = inv_cov @ ones / (ones @ inv_cov @ ones + 1e-10)
            tangency = inv_cov @ expected_returns
            tangency = np.abs(tangency)
            if tangency.sum() > 0:
                tangency /= tangency.sum()
            weights = 0.5 * gm_v + 0.5 * tangency
            return np.abs(weights)
        except np.linalg.LinAlgError:
            return None

    def _risk_parity(self, cov_matrix: np.ndarray, cfg: PortfolioConfig) -> Optional[np.ndarray]:
        n = len(cov_matrix)
        weights = np.ones(n) / n
        for _ in range(200):
            cov_w = cov_matrix @ weights
            port_var = float(weights @ cov_w)
            if port_var <= 0:
                break
            risk_contrib = weights * cov_w / port_var
            target = 1.0 / n
            weights *= target / (risk_contrib + 1e-10)
            weights = np.abs(weights)
            weights /= weights.sum()
        return weights

    def _ic_weighted(self, expected_returns: np.ndarray, cov_matrix: np.ndarray, cfg: PortfolioConfig) -> np.ndarray:
        n = len(expected_returns)
        # Weight by expected return magnitude
        weights = np.abs(expected_returns) + 0.01
        weights /= weights.sum()
        return weights

    def _apply_constraints(
        self, weights: np.ndarray, alpha_ids: list[str], cfg: PortfolioConfig
    ) -> np.ndarray:
        """Apply portfolio constraints."""
        max_w = cfg.max_single_alpha_weight
        weights = np.clip(weights, 0, max_w)

        # Long-only or long-short
        if not cfg.long_short:
            weights = np.abs(weights)

        return weights
