"""
Alpha Doctor Agent — Diagnoses why alphas fail and proposes targeted fixes.
Extends the AutoOptimizer with deeper diagnostic capabilities.
"""

from __future__ import annotations

import logging
import re
from typing import Optional

from common.models import AlphaExpression, BacktestMetrics, Region, Universe

logger = logging.getLogger(__name__)


class AlphaDoctorAgent:
    """
    Diagnoses alpha degradation and prescribes treatments.

    Diagnostic framework:
    1. IC Decay Analysis — is predictive power fading over time?
    2. Sharpe Decomposition — is low Sharpe from low IC or high vol?
    3. Regime Sensitivity — does alpha only work in specific regimes?
    4. Factor Purity — is alpha just a disguised known factor?
    5. Transaction Cost Sensitivity — do costs erase the edge?
    """

    def diagnose(self, alpha: AlphaExpression, metrics: BacktestMetrics) -> dict:
        """Deep diagnosis of alpha performance."""
        findings = []
        prescriptions = []

        # 1. IC Decomposition
        ic_finding, ic_rx = self._diagnose_ic(alpha, metrics)
        findings.extend(ic_finding)
        prescriptions.extend(ic_rx)

        # 2. Sharpe Decomposition
        sharpe_finding, sharpe_rx = self._diagnose_sharpe(metrics)
        findings.extend(sharpe_finding)
        prescriptions.extend(sharpe_rx)

        # 3. Turnover Analysis
        to_finding, to_rx = self._diagnose_turnover(metrics)
        findings.extend(to_finding)
        prescriptions.extend(to_rx)

        # 4. Overfitting Detection
        of_finding, of_rx = self._diagnose_overfitting(metrics)
        findings.extend(of_finding)
        prescriptions.extend(of_rx)

        # 5. Drawdown Analysis
        dd_finding, dd_rx = self._diagnose_drawdown(metrics)
        findings.extend(dd_finding)
        prescriptions.extend(dd_rx)

        priority = self._calculate_priority(findings)

        return {
            "alpha_id": alpha.id or "",
            "expression": alpha.expression,
            "findings": findings,
            "prescriptions": prescriptions,
            "priority": priority,
        }

    def prescribe(self, diagnosis: dict) -> AlphaExpression:
        """Generate a modified alpha based on diagnosis."""
        original = diagnosis.get("expression", "")
        prescriptions = diagnosis.get("prescriptions", [])
        modified = original

        for rx in prescriptions:
            modified = self._apply_rx(modified, rx)

        return AlphaExpression(
            expression=modified,
            region=Region.USA,
            universe=Universe.USA_3000,
            hypothesis=f"Alpha Doctor treatment: {'; '.join(prescriptions[:2])}",
            logic_explanation=f"Treated: {'; '.join(diagnosis.get('findings', []))}",
            source="alpha_doctor",
            parent_id=None,
        )

    # ── Diagnostic Methods ───────────────────────────────────────

    def _diagnose_ic(self, alpha: AlphaExpression, m: BacktestMetrics) -> tuple[list[str], list[str]]:
        findings = []
        rx = []
        ic_ir = abs(m.ic_ir)

        if ic_ir < 0.02:
            findings.append(f"IC IR critically low ({ic_ir:.4f}) — alpha has negligible predictive power")
            rx.extend([
                "increase_window",
                "add_rank_normalization",
                "switch_to_reversal_pattern",
            ])
        elif ic_ir < 0.04:
            findings.append(f"IC IR below threshold ({ic_ir:.4f}) — weak but potentially usable")
            rx.extend(["add_decay_smoothing", "increase_window"])
        else:
            findings.append(f"IC IR acceptable ({ic_ir:.4f})")

        return findings, rx

    def _diagnose_sharpe(self, m: BacktestMetrics) -> tuple[list[str], list[str]]:
        findings = []
        rx = []
        sharpe = m.sharpe

        if sharpe < 0.5:
            findings.append(f"Sharpe ratio critically low ({sharpe:.2f})")
            rx.extend(["reduce_turnover", "combine_orthogonal_factor"])
        elif sharpe < 1.5:
            findings.append(f"Sharpe below target ({sharpe:.2f})")
            rx.append("volatility_scale")
        else:
            findings.append(f"Sharpe ratio healthy ({sharpe:.2f})")

        return findings, rx

    def _diagnose_turnover(self, m: BacktestMetrics) -> tuple[list[str], list[str]]:
        findings = []
        rx = []
        turnover = m.turnover

        if turnover > 0.5:
            cost_impact = turnover * (m.commission or 0.001 + m.slippage or 0.001) * 2
            findings.append(f"Very high turnover ({turnover:.1%}): estimated cost impact {cost_impact:.1%}")
            rx.extend(["add_decay_wrapper", "increase_window", "use_quantile_neutralization"])
        elif turnover > 0.3:
            findings.append(f"Elevated turnover ({turnover:.1%})")
            rx.append("add_decay_wrapper")

        return findings, rx

    def _diagnose_overfitting(self, m: BacktestMetrics) -> tuple[list[str], list[str]]:
        findings = []
        rx = []

        if m.is_overfit:
            findings.append("Overfitting detected: train IC IR significantly exceeds test IC IR")
            rx.extend(["simplify_expression", "reduce_operator_count", "use_shorter_window"])
        elif m.train_ic_ir is not None and m.test_ic_ir is not None:
            ratio = abs(m.test_ic_ir) / (abs(m.train_ic_ir) + 1e-10)
            if ratio > 0.8:
                findings.append(f"Excellent OOS generalization (test/train ratio: {ratio:.2f})")
            elif ratio > 0.5:
                findings.append(f"Moderate OOS generalization (test/train ratio: {ratio:.2f})")
            else:
                findings.append(f"Poor OOS generalization (test/train ratio: {ratio:.2f})")
                rx.append("reduce_complexity")

        return findings, rx

    def _diagnose_drawdown(self, m: BacktestMetrics) -> tuple[list[str], list[str]]:
        findings = []
        rx = []
        dd = m.drawdown

        if dd < -0.20:
            findings.append(f"Severe drawdown ({dd:.1%}): alpha has unstable returns")
            rx.extend(["add_regime_filter", "reduce_position_size", "add_volatility_targeting"])
        elif dd < -0.10:
            findings.append(f"Moderate drawdown ({dd:.1%})")
            rx.append("add_volatility_targeting")

        return findings, rx

    # ── Prescription Application ─────────────────────────────────

    def _apply_rx(self, expression: str, rx: str) -> str:
        """Apply a prescription to modify the expression."""
        if rx == "increase_window":
            # Double all numeric parameters (windows)
            def double_window(m):
                num = int(m.group())
                if 3 <= num <= 120:
                    return str(min(num * 2, 252))
                return m.group()
            return re.sub(r'\b\d+\b', double_window, expression)

        elif rx == "add_decay_wrapper":
            # Wrap innermost expression in ts_decay_linear
            inner = self._extract_innermost(expression)
            if inner:
                return f"ts_decay_linear({inner}, 5)"

        elif rx == "add_rank_normalization":
            if not expression.startswith("rank("):
                return f"rank({expression})"

        elif rx == "reduce_operator_count":
            # Remove the last operator
            ops = re.findall(r'(ts_\w+|group_\w+)', expression)
            if len(ops) > 2:
                # Simple: just return the core feature
                return re.sub(r'(ts_\w+|group_\w+)\([^)]+\)', 'close', expression, count=1)

        elif rx == "use_shorter_window":
            def halve_window(m):
                num = int(m.group())
                if num > 5:
                    return str(max(num // 2, 3))
                return m.group()
            return re.sub(r'\b\d+\b', halve_window, expression)

        elif rx == "switch_to_reversal_pattern":
            # Prepend -1 * to invert the signal
            if not expression.startswith("-1") and not expression.startswith("-("):
                return f"-1 * ({expression})"

        elif rx == "use_quantile_neutralization":
            # Add quantile-based normalization
            return f"group_rank({expression})"

        elif rx == "simplify_expression":
            # Return just rank of core feature
            return "rank(close)"

        elif rx == "reduce_complexity":
            return self._apply_rx(expression, "reduce_operator_count")

        elif rx == "volatility_scale":
            inner = self._extract_innermost(expression)
            if inner:
                return f"{inner} / ts_std_dev({inner}, 20)"

        elif rx == "combine_orthogonal_factor":
            return f"({expression} + rank(ts_delta(volume, 5))) / 2"

        elif rx == "add_regime_filter":
            return f"where(ts_std_dev(close, 20) > ts_mean(ts_std_dev(close, 20), 60), {expression}, 0)"

        elif rx == "add_volatility_targeting":
            vol = "ts_std_dev(close, 20)"
            return f"({expression}) / ({vol} + 1e-10)"

        return expression

    @staticmethod
    def _extract_innermost(expr: str) -> Optional[str]:
        """Extract the innermost function call from an expression."""
        matches = re.findall(r'\(([^()]+)\)', expr)
        if matches:
            return matches[-1]  # Innermost
        return None

    @staticmethod
    def _calculate_priority(findings: list[str]) -> str:
        severity_keywords = {
            "critical": ["critically low", "Severe drawdown", "Overfitting"],
            "high": ["below threshold", "low Sharpe", "exceeds"],
            "medium": ["elevated", "Moderate", "weak"],
            "low": ["healthy", "acceptable", "excellent"],
        }
        max_sev = "low"
        order = ["low", "medium", "high", "critical"]
        for finding in findings:
            for sev, keywords in severity_keywords.items():
                if any(kw.lower() in finding.lower() for kw in keywords):
                    if order.index(sev) > order.index(max_sev):
                        max_sev = sev
        return max_sev
