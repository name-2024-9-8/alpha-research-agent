"""
Auto-Optimizer Agent — Diagnoses underperforming alphas and proposes modifications.
"""

from __future__ import annotations

import logging
import re
from typing import Optional

from common.models import AlphaExpression, BacktestMetrics, Region, Universe

logger = logging.getLogger(__name__)


class AutoOptimizerAgent:
    """
    Diagnoses alpha failures and proposes targeted modifications.

    Analysis dimensions:
      1. Low IC IR → weak predictive power
      2. High turnover → add decay operators
      3. Overfitting (train >> test) → simplify
      4. Low Sharpe → combine with complements
      5. Large drawdown → add volatility filter
    """

    def diagnose(self, alpha: AlphaExpression, metrics: BacktestMetrics) -> dict:
        issues = []
        suggestions = []

        if abs(metrics.ic_ir) < 0.03:
            issues.append("Low IC IR — weak predictive power")
            suggestions.extend([
                "Extend the lookback window",
                "Add cross-sectional rank normalization",
                "Apply industry group neutralization",
            ])

        if metrics.turnover > 0.3:
            issues.append(f"High turnover ({metrics.turnover:.1%})")
            suggestions.extend([
                "Add ts_decay_linear wrapper to reduce turnover",
                "Increase smoothing window",
                "Use rank-based scaling",
            ])

        if metrics.train_ic_ir is not None and metrics.test_ic_ir is not None:
            if metrics.test_ic_ir > 0 and metrics.train_ic_ir > metrics.test_ic_ir * 2:
                issues.append("Overfitting detected (train IC IR >> test IC IR)")
                suggestions.extend([
                    "Simplify expression (fewer operators)",
                    "Reduce numeric parameter count",
                    "Try a different lookback period",
                ])

        if metrics.sharpe < 1.0:
            issues.append(f"Low Sharpe ({metrics.sharpe:.2f})")
            suggestions.extend([
                "Combine with complementary orthogonal factors",
                "Apply volatility scaling",
                "Consider long-short construction",
            ])

        if metrics.drawdown < -0.10:
            issues.append(f"Large drawdown ({metrics.drawdown:.1%})")
            suggestions.extend([
                "Add regime-aware weighting",
                "Include volatility filter (ts_std_dev)",
                "Switch to mean-reversion pattern",
            ])

        if not issues:
            issues.append("No critical issues detected")

        priority = self._calculate_priority(issues)
        return {
            "alpha_id": alpha.id or "",
            "expression": alpha.expression,
            "issues": issues,
            "suggestions": suggestions,
            "priority": priority,
        }

    def propose_modification(self, diagnosis: dict) -> AlphaExpression:
        original = diagnosis.get("expression", "")
        modified = original
        suggestions = diagnosis.get("suggestions", [])

        if any("decay" in s.lower() for s in suggestions):
            m = re.search(r'\(([^()]+)\)', modified)
            if m:
                modified = modified.replace(m.group(0), f"ts_decay_linear({m.group(1)}, 5)")

        if any("lookback" in s.lower() or "window" in s.lower() for s in suggestions):
            modified = re.sub(r'\b(\d{1,2})\b',
                              lambda mm: str(min(120, int(mm.group(1)) * 2)), modified)

        if any("neutral" in s.lower() or "industry" in s.lower() for s in suggestions):
            modified = f"group_normalize({modified})"

        return AlphaExpression(
            expression=modified,
            region=Region.USA,
            universe=Universe.USA_3000,
            hypothesis=f"Auto-optimized from: {original[:50]}",
            logic_explanation=f"Applied: {'; '.join(suggestions[:3])}",
            source="auto_optimizer",
        )

    @staticmethod
    def _calculate_priority(issues: list[str]) -> str:
        severity_map = {
            "overfit": 4, "low ic": 3, "high turnover": 2,
            "low sharpe": 2, "drawdown": 2,
        }
        max_sev = 0
        for issue in issues:
            for key, sev in severity_map.items():
                if key in issue.lower():
                    max_sev = max(max_sev, sev)
        return "critical" if max_sev >= 4 else "high" if max_sev >= 3 else "medium" if max_sev >= 2 else "low"
