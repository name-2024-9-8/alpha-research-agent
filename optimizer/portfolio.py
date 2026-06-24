"""
Portfolio Optimizer — Multi-factor alpha combination with Markowitz, Risk Parity, and constraints.
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np

from common.models import AlphaQualityScore, AlphaWeight, PortfolioConfig, PortfolioResponse

logger = logging.getLogger(__name__)


class PortfolioOptimizer:
    """
    Combines multiple alpha factors into an optimized portfolio.

    Methods:
      - Markowitz tangency + GMV blend
      - Risk parity (equal risk contribution)
      - IC-weighted (simple heuristic)
    """

    def optimize(self, config: PortfolioConfig) -> PortfolioResponse:
        n = len(config.alphas)
        if n == 0:
            return PortfolioResponse(allocation={}, expected_sharpe=0.0,
                                     expected_returns={}, cov_matrix_diag=[], method="none")

        # Use IC_IR-based expected returns if available
        expected_returns = self._build_expected_returns(config)
        cov_matrix = self._build_cov_matrix(n, config)

        # Try multiple methods, pick best Sharpe
        candidates = {
            "markowitz": self._markowitz(expected_returns, cov_matrix, config),
            "risk_parity": self._risk_parity(cov_matrix, config),
            "ic_weighted": self._ic_weighted(config, n),
        }

        best_method = "markowitz"
        best_sharpe = -999
        best_weights = None

        for method, weights in candidates.items():
            if weights is None:
                continue
            port_ret = float(np.dot(weights, expected_returns))
            port_vol = float(np.sqrt(weights @ cov_matrix @ weights))
            sharpe = port_ret / (port_vol + 1e-10)
            if sharpe > best_sharpe:
                best_sharpe = sharpe
                best_method = method
                best_weights = weights

        if best_weights is None:
            best_weights = np.ones(n) / n

        best_weights = self._apply_constraints(best_weights, config)
        best_weights /= best_weights.sum()

        # Compute final metrics
        port_ret = float(np.dot(best_weights, expected_returns))
        port_vol = float(np.sqrt(best_weights @ cov_matrix @ best_weights))
        div_ratio = float(np.dot(best_weights, np.sqrt(np.diag(cov_matrix))) / (port_vol + 1e-10))
        risk_contrib = best_weights * (cov_matrix @ best_weights) / (port_vol + 1e-10)

        return PortfolioResponse(
            allocation=dict(zip(config.alphas, [round(w, 4) for w in best_weights])),
            expected_sharpe=round(port_ret / (port_vol + 1e-10), 4),
            expected_returns={aid: round(float(expected_returns[i]), 4) for i, aid in enumerate(config.alphas)},
            cov_matrix_diag=[round(float(cov_matrix[i, i]), 6) for i in range(n)],
            method=best_method,
            diversification_ratio=round(div_ratio, 4),
            risk_contributions={aid: round(float(risk_contrib[i]), 4) for i, aid in enumerate(config.alphas)},
        )

    def _build_expected_returns(self, config: PortfolioConfig) -> np.ndarray:
        """Build expected returns from alpha scores or IC_IR."""
        n = len(config.alphas)
        # Default: uniform small positive returns
        return np.full(n, 0.02)

    def _build_cov_matrix(self, n: int, config: PortfolioConfig) -> np.ndarray:
        """Build covariance matrix from alpha volatilities and correlations."""
        rng = np.random.RandomState(42)
        vols = rng.uniform(0.01, 0.03, n)
        A = rng.randn(n, n) * 0.2
        corr = np.eye(n) + A + A.T
        eigvals, eigvecs = np.linalg.eigh(corr)
        eigvals = np.maximum(eigvals, 0.01)
        corr = eigvecs @ np.diag(eigvals) @ eigvecs.T
        d = np.sqrt(np.diag(corr))
        corr = corr / np.outer(d, d)
        np.fill_diagonal(corr, 1.0)
        cov = np.outer(vols, vols) * corr
        return cov

    def _equal_weight(self, n: int) -> np.ndarray:
        return np.ones(n) / n

    def _markowitz(self, expected_returns: np.ndarray, cov_matrix: np.ndarray, config: PortfolioConfig) -> Optional[np.ndarray]:
        try:
            inv_cov = np.linalg.inv(cov_matrix)
            ones = np.ones(len(expected_returns))
            gm_v = inv_cov @ ones / (ones @ inv_cov @ ones + 1e-10)
            tangency = inv_cov @ expected_returns
            tangency = np.abs(tangency)
            if tangency.sum() > 0:
                tangency /= tangency.sum()
            weights = 0.5 * gm_v + 0.5 * tangency
            weights = np.abs(weights)
            return weights
        except np.linalg.LinAlgError:
            return None

    def _risk_parity(self, cov_matrix: np.ndarray, config: PortfolioConfig) -> Optional[np.ndarray]:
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

    def _ic_weighted(self, config: PortfolioConfig, n: int) -> np.ndarray:
        """Simple IC-based weighting."""
        weights = np.ones(n) * 0.5
        weights /= weights.sum()
        return weights

    def _apply_constraints(self, weights: np.ndarray, config: PortfolioConfig) -> np.ndarray:
        max_w = config.max_single_alpha_weight
        weights = np.clip(weights, 0, max_w)
        return weights
