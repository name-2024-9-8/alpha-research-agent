"""
Alpha Quality Scoring Model — composite scoring with 5 weighted dimensions.
Produces a quality score (0-100, grade A-D) with natural language feedback.
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np

from common.models import AlphaQualityScore, ScoreRequest, ScoreResponse

logger = logging.getLogger(__name__)


class AlphaScorer:
    """
    Scores alpha quality based on backtest metrics and correlation analysis.

    Weighting:
      IC Stability 30% — IC_IR magnitude and consistency
      Sharpe        20% — Risk-adjusted return
      Low Corr      20% — Novelty vs existing alphas
      Turnover      15% — Lower turnover = higher score
      Robustness    15% — Walk-forward and OOS consistency
    """

    # Thresholds
    IC_IR_GOOD = 0.05
    IC_IR_EXCELLENT = 0.07
    SHARPE_GOOD = 1.5
    SHARPE_EXCELLENT = 2.5
    TURNOVER_LOW = 0.15
    TURNOVER_HIGH = 0.35
    MAX_CORRELATION = 0.5

    def score(self, request: ScoreRequest) -> ScoreResponse:
        """Compute quality score for an alpha."""
        m = request.backtest_metrics

        ic_score = self._score_ic_stability(m)
        sharpe_score = self._score_sharpe(m)
        corr_score = self._score_correlation(request.correlations)
        turnover_score = self._score_turnover(m)
        robustness_score = self._score_robustness(m)

        score = AlphaQualityScore(
            alpha_id=request.alpha_id,
            ic_stability=round(ic_score, 2),
            sharpe=round(sharpe_score, 2),
            low_correlation=round(corr_score, 2),
            turnover=round(turnover_score, 2),
            robustness=round(robustness_score, 2),
        )

        score.feedback = self._generate_feedback(score, m, request.correlations)

        logger.info(
            "Alpha {} scored {:.1f}/100 (grade {})",
            request.alpha_id, score.overall, score.grade,
        )
        return ScoreResponse(score=score)

    # ── Sub-scorers ────────────────────────────────────────────────

    def _score_ic_stability(self, m: dict) -> float:
        """Sigmoid mapping of IC_IR to 0-100. IC_IR=0.05 -> ~70, 0.07 -> ~90."""
        ic_ir = abs(m.get("ic_ir", 0) or 0)
        x = ic_ir * 1000
        return min(100, max(0, 100 / (1 + np.exp(-0.1 * (x - 50)))))

    def _score_sharpe(self, m: dict) -> float:
        """Sigmoid mapping: Sharpe 0 -> 0, 2.0 -> ~90, 3.0+ -> 100."""
        sharpe = m.get("sharpe", 0) or 0
        x = sharpe * 1000
        return min(100, max(0, 100 / (1 + np.exp(-0.15 * (x - 200)))))

    def _score_correlation(self, correlations: dict) -> float:
        """Lower avg correlation = higher score."""
        if not correlations:
            return 80  # No comparison available
        avg_corr = float(np.mean([abs(v) for v in correlations.values()]))
        return max(0, 100 - (avg_corr / self.MAX_CORRELATION) * 100)

    def _score_turnover(self, m: dict) -> float:
        """Piecewise linear: <=LOW=100, >=HIGH=20, interpolate."""
        to = m.get("turnover", 0.5) or 0.5
        if to <= self.TURNOVER_LOW:
            return 100.0
        if to >= self.TURNOVER_HIGH:
            return 20.0
        return 100 - ((to - self.TURNOVER_LOW) / (self.TURNOVER_HIGH - self.TURNOVER_LOW)) * 80

    def _score_robustness(self, m: dict) -> float:
        """Walk-forward consistency + OOS ratio."""
        score = 50.0

        wf = m.get("walk_forward_scores", []) or []
        if len(wf) >= 3:
            wf_mean = float(np.mean(wf))
            wf_std = float(np.std(wf))
            if abs(wf_mean) > 1e-6:
                consistency = 1 - min(1, wf_std / abs(wf_mean))
                score += consistency * 20

        train_ic = m.get("train_ic_ir")
        test_ic = m.get("test_ic_ir")
        if train_ic is not None and test_ic is not None:
            if abs(train_ic) > 1e-6:
                ratio = abs(test_ic) / abs(train_ic)
                if ratio > 0.8:
                    score += 30
                elif ratio > 0.5:
                    score += 15
                elif ratio > 0:
                    score += 5
                else:
                    score -= 20

        return min(100, max(0, score))

    # ── Feedback Generation ────────────────────────────────────────

    def _generate_feedback(
        self, score: AlphaQualityScore, metrics: dict, correlations: dict
    ) -> list[str]:
        feedback: list[str] = []

        if score.ic_stability < 50:
            feedback.append(
                "IC stability is low. Consider adjusting the lookback window "
                "or adding neutralization."
            )
        if score.sharpe < 50:
            feedback.append(
                "Sharpe ratio below threshold. The factor may have too much noise."
            )
        if score.low_correlation < 50 and correlations:
            avg_c = float(np.mean([abs(v) for v in correlations.values()]))
            feedback.append(
                f"High correlation with existing alphas (avg: {avg_c:.3f}). "
                "Try orthogonal factors or different operators."
            )
        if score.turnover < 50:
            to = metrics.get("turnover", 0)
            feedback.append(
                f"Turnover too high ({to:.2%}). Add decay operators or increase lookback."
            )
        if score.robustness < 50:
            feedback.append(
                "Poor robustness across time periods. May be overfitted to specific regimes."
            )
        if score.overall >= 80:
            feedback.append("Excellent alpha quality. Ready for submission consideration.")

        return feedback
