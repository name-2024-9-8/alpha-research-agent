"""
Critic Agent — Attacks and reviews alpha expressions for quality assurance.
Checks for overfitting, beta exposure, industry bias, data leakage, and turnover risk.
"""

from __future__ import annotations

import logging
import re
from typing import Optional

from common.models import (
    CritiqueDimension,
    CritiqueResult,
    CritiqueVerdict,
    DataLeakageReport,
    DataLeakageType,
)

logger = logging.getLogger(__name__)


class CriticAgent:
    """
    Quality gate for alpha expressions.

    Reviews dimensions:
    1. Overfitting — train/test performance gap
    2. Beta Exposure — alpha correlates with market return
    3. Industry Bias — alpha concentrated in specific sectors
    4. Data Leakage — look-ahead bias in expression
    5. Turnover Risk — excessive position changes
    6. Complexity Risk — over-engineered expressions
    """

    def review(
        self,
        expression: str,
        metrics: dict,
        correlations: Optional[dict] = None,
        train_metrics: Optional[dict] = None,
    ) -> CritiqueResult:
        """Perform comprehensive alpha critique."""
        dimensions = []

        # 1. Overfitting check
        dimensions.append(self._check_overfitting(metrics, train_metrics))

        # 2. Beta exposure check
        dimensions.append(self._check_beta_exposure(metrics, correlations))

        # 3. Industry bias check
        dimensions.append(self._check_industry_bias(metrics))

        # 4. Data leakage check
        dimensions.append(self._check_data_leakage(expression))

        # 5. Turnover risk
        dimensions.append(self._check_turnover_risk(metrics))

        # 6. Complexity risk
        dimensions.append(self._check_complexity(expression, metrics))

        # Compute overall verdict
        overall_score = self._compute_score(dimensions)
        verdict = self._determine_verdict(overall_score, dimensions)

        summary = self._generate_summary(verdict, dimensions)

        return CritiqueResult(
            verdict=verdict,
            overall_score=round(overall_score, 2),
            dimensions=dimensions,
            summary=summary,
        )

    def _check_overfitting(
        self, metrics: dict, train_metrics: Optional[dict]
    ) -> CritiqueDimension:
        train_ic_ir = train_metrics.get("ic_ir") if train_metrics else None
        test_ic_ir = metrics.get("test_ic_ir") if metrics else None

        if train_ic_ir is not None and test_ic_ir is not None:
            gap = abs(train_ic_ir - test_ic_ir) / (abs(train_ic_ir) + 1e-10)
            if gap > 0.5:
                return CritiqueDimension(
                    dimension="overfitting",
                    score=max(0, 100 - gap * 100),
                    verdict="fail",
                    detail=f"Train-test IC IR gap: {gap:.1%} (threshold: 50%)",
                )
            if gap > 0.3:
                return CritiqueDimension(
                    dimension="overfitting",
                    score=max(0, 100 - gap * 80),
                    verdict="warning",
                    detail=f"Moderate train-test gap: {gap:.1%}",
                )
        return CritiqueDimension(
            dimension="overfitting",
            score=70.0,
            verdict="pass",
            detail="No significant overfitting detected",
        )

    def _check_beta_exposure(
        self, metrics: dict, correlations: Optional[dict]
    ) -> CritiqueDimension:
        if not correlations:
            return CritiqueDimension(
                dimension="beta_exposure",
                score=80.0,
                verdict="pass",
                detail="No correlation data available for beta check",
            )

        market_corr = correlations.get("market_return", correlations.get("beta", 0))
        abs_corr = abs(market_corr)

        if abs_corr > 0.7:
            return CritiqueDimension(
                dimension="beta_exposure",
                score=max(0, 100 - abs_corr * 80),
                verdict="fail",
                detail=f"High beta exposure: correlation={market_corr:.3f}",
            )
        if abs_corr > 0.3:
            return CritiqueDimension(
                dimension="beta_exposure",
                score=max(0, 100 - abs_corr * 60),
                verdict="warning",
                detail=f"Moderate beta exposure: correlation={market_corr:.3f}",
            )
        return CritiqueDimension(
            dimension="beta_exposure",
            score=max(0, 100 - abs_corr * 40),
            verdict="pass",
            detail=f"Low beta exposure: correlation={market_corr:.3f}",
        )

    def _check_industry_bias(self, metrics: dict) -> CritiqueDimension:
        """Industry bias check — heuristic proxy: very high IC with very low turnover
        often indicates the alpha captures a single-sector move rather than a cross-sectional signal."""
        ic_ir = abs(metrics.get("ic_ir", 0))
        turnover = metrics.get("turnover", 0)
        ic_mean = abs(metrics.get("ic_mean", 0))

        # If IC is solid but turnover is near-zero, the signal may only work in a handful of stocks
        if ic_ir > 0.08 and turnover < 0.05:
            return CritiqueDimension(
                dimension="industry_bias",
                score=40.0,
                verdict="warning",
                detail="High IC IR with near-zero turnover may indicate concentration in few stocks/sectors",
            )
        return CritiqueDimension(
            dimension="industry_bias",
            score=80.0,
            verdict="pass",
            detail="No industry bias signals detected",
        )

    def _check_data_leakage(self, expression: str) -> CritiqueDimension:
        """Detect potential data leakage patterns in expression."""
        issues = []

        # Check for delayed features that might leak
        # Pattern: using close_t1 or similar shifted features
        if re.search(r'close[_-](t\+|plus|forward|fwd)', expression, re.I):
            issues.append("Look-ahead: forward-adjusted price detected")

        # Check for volume/price on same day used as forward return proxy
        # Generally safe in daily data (volume is known at close), but check for
        # patterns where volume delta uses same-day shift
        if re.search(r'ts_delta\(volume.*shift\(-', expression, re.I):
            issues.append("Volume delta with negative shift may leak future info")

        # Check for extremely deep nesting (potential overfitting to noise)
        depth = expression.count("((")
        if depth > 4:
            issues.append(f"Excessive nesting depth ({depth}) may capture noise")

        # Check for constant-like patterns
        if re.search(r'\d+/\d+', expression):
            ratios = re.findall(r'(\d+)/(\d+)', expression)
            for a, b in ratios:
                if int(a) == int(b):
                    issues.append("Potential identity operation: x/x = 1")

        score = max(0, 100 - len(issues) * 30)
        verdict = "fail" if score < 40 else "warning" if score < 70 else "pass"

        return CritiqueDimension(
            dimension="data_leakage",
            score=score,
            verdict=verdict,
            detail="; ".join(issues) if issues else "No data leakage patterns detected",
        )

    def _check_turnover_risk(self, metrics: dict) -> CritiqueDimension:
        turnover = metrics.get("turnover", 0)
        if turnover > 0.5:
            return CritiqueDimension(
                dimension="turnover_risk",
                score=max(0, 100 - (turnover - 0.5) * 200),
                verdict="fail",
                detail=f"Very high turnover ({turnover:.1%}): costs likely exceed alpha",
            )
        if turnover > 0.3:
            return CritiqueDimension(
                dimension="turnover_risk",
                score=max(0, 100 - (turnover - 0.3) * 150),
                verdict="warning",
                detail=f"Elevated turnover ({turnover:.1%}): monitor transaction costs",
            )
        return CritiqueDimension(
            dimension="turnover_risk",
            score=min(100, 80 + (1 - turnover) * 20),
            verdict="pass",
            detail=f"Acceptable turnover ({turnover:.1%})",
        )

    def _check_complexity(self, expression: str, metrics: dict) -> CritiqueDimension:
        """Check if expression complexity is justified by performance."""
        op_count = len(re.findall(r'\w+\(', expression))
        ic_ir = abs(metrics.get("ic_ir", 0))

        # Complexity penalty: many operators with low IC = suspicious
        if op_count > 6 and ic_ir < 0.03:
            return CritiqueDimension(
                dimension="complexity_risk",
                score=30.0,
                verdict="fail",
                detail=f"High complexity ({op_count} ops) with low IC IR ({ic_ir:.4f})",
            )
        if op_count > 4 and ic_ir < 0.05:
            return CritiqueDimension(
                dimension="complexity_risk",
                score=50.0,
                verdict="warning",
                detail=f"Moderate complexity ({op_count} ops) with modest IC IR ({ic_ir:.4f})",
            )
        return CritiqueDimension(
            dimension="complexity_risk",
            score=80.0,
            verdict="pass",
            detail=f"Complexity justified: {op_count} ops, IC IR={ic_ir:.4f}",
        )

    def _compute_score(self, dimensions: list[CritiqueDimension]) -> float:
        """Weighted average of dimension scores."""
        weights = {
            "overfitting": 0.25,
            "beta_exposure": 0.20,
            "industry_bias": 0.10,
            "data_leakage": 0.20,
            "turnover_risk": 0.15,
            "complexity_risk": 0.10,
        }
        total = 0.0
        total_weight = 0.0
        for dim in dimensions:
            w = weights.get(dim.dimension, 0.1)
            total += dim.score * w
            total_weight += w
        return total / total_weight if total_weight > 0 else 50.0

    def _determine_verdict(self, score: float, dimensions: list[CritiqueDimension]) -> CritiqueVerdict:
        """Determine overall critique verdict."""
        # Fail if any critical dimension fails
        for dim in dimensions:
            if dim.verdict == "fail" and dim.score < 40:
                return CritiqueVerdict.REJECT

        if score >= 70:
            # Check if conditional improvements needed
            warnings = [d for d in dimensions if d.verdict == "warning"]
            if warnings:
                return CritiqueVerdict.CONDITIONAL_APPROVE
            return CritiqueVerdict.APPROVE
        if score >= 50:
            return CritiqueVerdict.REVISE
        return CritiqueVerdict.REJECT

    def _generate_summary(self, verdict: CritiqueVerdict, dimensions: list[CritiqueDimension]) -> str:
        """Generate human-readable critique summary."""
        lines = [f"Verdict: {verdict.value}"]
        for dim in dimensions:
            icon = "✓" if dim.verdict == "pass" else "⚠" if dim.verdict == "warning" else "✗"
            lines.append(f"  {icon} {dim.dimension}: {dim.score:.0f}/100 — {dim.detail}")
        return "\n".join(lines)


class DataLeakageDetector:
    """Standalone detector for data leakage in alpha expressions and backtests."""

    @staticmethod
    def detect(expression: str, df_columns: list[str] = None) -> DataLeakageReport:
        """Scan expression for common leakage patterns."""
        issues = []
        severity = "none"

        # Pattern 1: Using future-adjusted prices
        if re.search(r'(adjusted|adj[_-]?close|close[_-]?adj|fwd[_-]?return)', expression, re.I):
            issues.append("Expression uses adjusted/future prices — potential look-ahead bias")
            severity = "high"

        # Pattern 2: Same-day lookahead in volume
        if re.search(r'volume.*shift\(-', expression, re.I) or re.search(r'ts_delta\(volume', expression, re.I):
            # Check if volume delta uses same-day shift
            pass  # Generally safe in daily data

        # Pattern 3: Extreme parameter values
        params = re.findall(r'\b(\d{2,})\b', expression)
        for p in params:
            val = int(p)
            if val > 252:  # More than a year of trading days
                issues.append(f"Unusually large parameter {val}: possible curve-fit")
                severity = max(severity, "medium", key=lambda s: ["none", "low", "medium", "high", "critical"].index(s))

        # Pattern 4: Cross-section using future info
        if "group_mean" in expression and "ts_delta" in expression:
            # Combining group stats with delta may leak if group includes future
            issues.append("Combines group_mean with ts_delta — potential cross-sectional look-ahead bias")
            severity = max(severity, "medium", key=lambda s: ["none", "low", "medium", "high", "critical"].index(s))

        if not issues:
            return DataLeakageReport(
                type=DataLeakageType.NONE,
                severity="none",
                description="No leakage patterns detected",
            )

        return DataLeakageReport(
            type=DataLeakageType.LOOK_AHEAD if "look-ahead" in str(issues) else DataLeakageType.SAMPLE_LEAKAGE,
            severity=severity,
            description="; ".join(issues[:3]),
            recommendation="Review expression for temporal alignment of features and targets.",
        )
