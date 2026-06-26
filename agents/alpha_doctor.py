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
            cost_impact = turnover * ((m.commission or 0.001) + (m.slippage or 0.001)) * 2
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
            # Double window sizes inside ts_* function calls, but only numeric args that look like windows
            def double_ts_window(m):
                full = m.group()
                # Match ts_name(args..., N) where N is a window-like number (3-252)
                # Find the last numeric arg that looks like a window
                inner = full
                # Split by comma to find the last arg
                comma_idx = inner.rfind(',')
                if comma_idx > 0:
                    last_arg = inner[comma_idx + 1:].strip()
                    # Only double if last arg is a pure number (window param)
                    if re.match(r'^\d+$', last_arg):
                        num = int(last_arg)
                        if 3 <= num <= 120:
                            return inner[:comma_idx + 1] + str(min(num * 2, 252))
                return full
            # Replace all ts_* calls to avoid only modifying the first one
            return re.sub(r'ts_\w+\([^)]+\)', double_ts_window, expression)

        elif rx == "add_decay_wrapper":
            # Wrap innermost expression in ts_decay_linear
            inner = self._extract_innermost(expression)
            if inner:
                return f"ts_decay_linear({inner}, 10)"

        elif rx == "add_rank_normalization":
            if not expression.startswith("rank("):
                return f"rank({expression})"

        elif rx == "reduce_operator_count":
            # Remove the last ts_* operator, replacing it with the feature
            ops = re.findall(r'(ts_\w+|group_\w+)\([^)]+\)', expression)
            if len(ops) > 1:
                return expression.replace(ops[-1], 'close', 1)

        elif rx == "use_shorter_window":
            def halve_ts_window(m):
                full = m.group()
                comma_idx = full.rfind(',')
                if comma_idx > 0:
                    try:
                        num = int(full[comma_idx + 1:].strip())
                        if num > 5:
                            return full[:comma_idx + 1] + str(max(num // 2, 3))
                    except ValueError:
                        pass
                return full
            return re.sub(r'ts_\w+\([^)]+\)', halve_ts_window, expression, count=1)

        elif rx == "switch_to_reversal_pattern":
            # Invert momentum by finding the primary signal term and negating it
            # Look for ts_delta or ts_mean with close/feature as primary signal
            new_expr = expression
            # Try: rank(ts_delta(close, N)) -> rank(-1 * ts_delta(close, N))
            m = re.search(r'(rank\()((ts_delta|ts_mean|ts_sum)\([^)]+\))', new_expr)
            if m:
                new_expr = new_expr[:m.start(2)] + "-1 * " + new_expr[m.start(2):]
                return new_expr
            # Fallback: prepend -1 * to entire expression
            if not expression.startswith("-1") and not expression.startswith("-("):
                return f"-1 * ({expression})"
            return expression

        elif rx == "use_quantile_neutralization":
            # Add cross-sectional rank
            return f"group_rank({expression})"

        elif rx == "simplify_expression":
            # Remove the outermost ts_* wrapper, keep inner
            outer = re.match(r'(ts_\w+)\(([^(),]+),\s*\d+\)', expression)
            if outer:
                return outer.group(2)
            return expression

        elif rx == "reduce_complexity":
            return self._apply_rx(expression, "reduce_operator_count")

        elif rx == "volatility_scale":
            return f"{expression} / ts_std_dev(close, 20)"

        elif rx == "combine_orthogonal_factor":
            return f"({expression} + rank(ts_delta(volume, 5))) / 2"

        elif rx == "add_regime_filter":
            # Use ts_zscore to filter extreme volatility regimes
            vol_zscore = f"ts_zscore(ts_std_dev(close, 5), 60)"
            # Only suppress when |zscore| is large (extreme regimes), keep signal in normal regimes
            return f"({expression}) * (1.0 / (1.0 + abs({vol_zscore}) / 5.0))"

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
