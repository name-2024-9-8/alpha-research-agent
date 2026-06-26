"""
Alpha Generator Agent — Knowledge-driven structured alpha expression generation.
Uses RAG-retrieved knowledge + market state analysis + operator templates.
Never generates random formulas.
"""

from __future__ import annotations

import hashlib
import random
from datetime import datetime, timezone
from typing import Optional

from loguru import logger

from common.config import settings
from common.models import (
    AlphaExpression,
    AlphaStage,
    Delay,
    Neutralization,
    Region,
    RAGContext,
    Universe,
)
from common.utils import estimate_complexity, extract_operators, validate_brackets


# ── Structured Operator Templates ──────────────────────────────────
# Each template encodes a known factor logic pattern with typed slots.

TEMPLATE_SLOT = "{feature}"
WINDOW_SLOT = "{window}"

OPERATOR_TEMPLATES: dict[str, dict] = {
    # Momentum
    "momentum_rank": {
        "formula": f"rank(ts_rank({TEMPLATE_SLOT}, {WINDOW_SLOT}))",
        "category": "momentum",
        "regimes": ["bull", "transition"],
        "logic": "Momentum persistence: ranking {feature} over {window}-day lookback captures trend continuation.",
    },
    "momentum_delta": {
        "formula": f"rank(ts_delta({TEMPLATE_SLOT}, {WINDOW_SLOT}))",
        "category": "momentum",
        "regimes": ["bull", "transition"],
        "logic": "Price change momentum: {window}-day delta of {feature} reflects trend strength.",
    },
    "momentum_ir": {
        "formula": f"rank(ts_ir({TEMPLATE_SLOT}, {WINDOW_SLOT}))",
        "category": "momentum",
        "regimes": ["bull"],
        "logic": "Information ratio momentum: risk-adjusted return persistence over {window} days.",
    },
    # Mean Reversion
    "reversal_rank": {
        "formula": f"rank(-ts_delta({TEMPLATE_SLOT}, {WINDOW_SLOT}))",
        "category": "reversal",
        "regimes": ["bear", "sideways", "high_vol"],
        "logic": "Short-term mean reversion: negative {window}-day change in {feature} exploits overreaction.",
    },
    "reversal_zscore": {
        "formula": f"rank(ts_zscore({TEMPLATE_SLOT}, {WINDOW_SLOT}))",
        "category": "reversal",
        "regimes": ["sideways", "high_vol"],
        "logic": "Z-score reversal: extreme {window}-day z-scores of {feature} revert to mean.",
    },
    # Volatility
    "vol_ratio": {
        "formula": f"rank(ts_mean({TEMPLATE_SLOT}, {WINDOW_SLOT}) / ts_std_dev({TEMPLATE_SLOT}, {WINDOW_SLOT}))",
        "category": "volatility",
        "regimes": ["bull", "transition"],
        "logic": "Volatility-adjusted return: mean/std ratio of {feature} over {window} days.",
    },
    "vol_decay": {
        "formula": f"rank(ts_decay_linear(ts_std_dev({TEMPLATE_SLOT}, 1), {WINDOW_SLOT}))",
        "category": "volatility",
        "regimes": ["high_vol", "bear"],
        "logic": "Decayed volatility signal: recent {feature} volatility decays over {window} days.",
    },
    # Volume-Price
    "volume_price": {
        "formula": f"rank(volume * ts_delta(close, {WINDOW_SLOT}))",
        "category": "volume",
        "regimes": ["bull", "bear", "sideways"],
        "logic": "Volume-price divergence: volume amplifies directional signal of close over {window} days.",
    },
    "volume_rank": {
        "formula": f"rank(rank(volume) - rank(ts_mean(volume, {WINDOW_SLOT})))",
        "category": "volume",
        "regimes": ["sideways", "high_vol"],
        "logic": "Volume anomaly: deviation of current volume from {window}-day average.",
    },
    "vwap_alpha": {
        "formula": f"rank((-1 * ts_delta(close, {WINDOW_SLOT})) / rank(ts_std_dev(close, {WINDOW_SLOT})))",
        "category": "volume",
        "regimes": ["sideways", "transition"],
        "logic": "Risk-adjusted price reversal: normalized delta of close over {window} days.",
    },
    # Decay
    "decay_delta": {
        "formula": f"rank(ts_decay_linear(ts_delta({TEMPLATE_SLOT}, {WINDOW_SLOT}), {WINDOW_SLOT}))",
        "category": "decay",
        "regimes": ["sideways", "transition"],
        "logic": "Decayed momentum: exponentially weighted {window}-day delta of {feature}.",
    },
    # Cross-sectional
    "cs_rank_delta": {
        "formula": f"rank(ts_delta({TEMPLATE_SLOT}, 1)) - rank(ts_mean({TEMPLATE_SLOT}, 20))",
        "category": "cross_sectional",
        "regimes": ["sideways", "high_vol"],
        "logic": "Cross-sectional momentum spread: today's delta minus 20-day mean of {feature}.",
    },
    # Advanced combos
    "combo_vol_mom": {
        "formula": f"rank(ts_delta({TEMPLATE_SLOT}, {WINDOW_SLOT}) / ts_std_dev({TEMPLATE_SLOT}, {WINDOW_SLOT}))",
        "category": "combo",
        "regimes": ["bull", "transition"],
        "logic": "Volatility-normalized momentum: {window}-day return scaled by {window}-day volatility.",
    },
    "combo_skew": {
        "formula": f"rank(ts_sum({TEMPLATE_SLOT}, {WINDOW_SLOT}) - ts_mean({TEMPLATE_SLOT}, {WINDOW_SLOT}))",
        "category": "combo",
        "regimes": ["high_vol", "transition"],
        "logic": "Skewness signal: sum deviation from mean of {feature} over {window} days.",
    },
    "combo_volume": {
        "formula": "(-1 * rank(turnover)) * rank(close)",
        "category": "combo",
        "regimes": ["sideways", "bear"],
        "logic": "Turnover-reversal combo: low turnover combined with price reversal.",
    },
}

# NOTE: Extended feature pool. Currently only close/open/high/low/volume/returns/turnover
# are supported by the backtester's _resolve_feature_expr. To use the extra features
# (rsi, macd, bollinger_upper, bollinger_lower, realized_vol, volume_ratio, momentum, zscore),
# the backtester evaluator needs to be wired to FeatureStore.compute_batch.
FEATURE_POOL = ["close", "open", "high", "low", "volume", "returns", "turnover",
                "rsi", "macd", "bollinger_upper", "bollinger_lower",
                "realized_vol", "volume_ratio", "momentum", "zscore"]
WINDOW_OPTIONS = [3, 5, 7, 10, 15, 20, 30, 40, 60, 90]


class AlphaGeneratorAgent:
    """
    Knowledge-driven alpha generator.

    Pipeline:
    1. RAG retrieval from knowledge base
    2. Market regime analysis
    3. Template selection by regime + hypothesis
    4. Template instantiation with features/windows
    5. Validation (bracket balance, complexity, dedup)
    6. Return ranked AlphaExpression candidates
    """

    def __init__(self, knowledge_base: Optional[object] = None):
        self.kb = knowledge_base
        self._counter = 0

    def generate(
        self,
        hypothesis: str = "",
        region: Region = Region.USA,
        universe: Universe = Universe.USA_3000,
        max_count: int = 10,
        exclude_expressions: Optional[list[str]] = None,
        knowledge_query: str = "",
        market_regime: str = "sideways",
    ) -> list[AlphaExpression]:
        """Generate candidate alpha expressions."""
        exclude = {e.lower().strip() for e in (exclude_expressions or [])}

        # Step 1: RAG retrieval
        rag_context = self._retrieve_knowledge(knowledge_query or hypothesis or market_regime, market_regime)

        # Step 2: Select templates
        selected = self._select_templates(hypothesis, market_regime, rag_context)

        # Step 3: Instantiate
        candidates: list[AlphaExpression] = []
        for tpl_name, tpl in selected:
            for feat in FEATURE_POOL:
                for window in WINDOW_OPTIONS:
                    expr_str = tpl["formula"].format(feature=feat, window=window)
                    if expr_str.lower() in exclude:
                        continue
                    if not validate_brackets(expr_str):
                        continue
                    cx = estimate_complexity(expr_str)
                    if cx["total_complexity"] > 15:
                        continue
                    candidates.append(self._build_alpha(
                        expression=expr_str,
                        region=region,
                        universe=universe,
                        hypothesis=hypothesis,
                        logic=tpl["logic"].format(feature=feat, window=window),
                        complexity=cx,
                        category=tpl["category"],
                        template_name=tpl_name,
                    ))
                    if len(candidates) >= max_count:
                        break
                if len(candidates) >= max_count:
                    break
            if len(candidates) >= max_count:
                break

        # Deduplicate
        seen = set()
        unique = []
        for c in candidates:
            if c.expression not in seen:
                seen.add(c.expression)
                unique.append(c)

        logger.info("Generated {} unique alpha candidates (regime={}, count={})", len(unique), market_regime, max_count)
        return unique[:max_count]

    def _retrieve_knowledge(self, query: str, regime: str) -> Optional[RAGContext]:
        """Retrieve relevant knowledge from the knowledge base."""
        if self.kb is None:
            return None
        try:
            return self.kb.retrieve_for_generation(query, regime)
        except Exception as e:
            logger.warning("RAG retrieval failed: {}", e)
            return None

    def _select_templates(
        self, hypothesis: str, regime: str, rag_context: Optional[RAGContext]
    ) -> list[tuple[str, dict]]:
        """Select and prioritize templates based on regime + hypothesis + RAG hints."""
        regime_map: dict[str, list[str]] = {
            "bull": ["momentum", "vol_ratio", "combo_vol_mom", "momentum_ir"],
            "bear": ["reversal", "vol_decay", "combo_volume"],
            "sideways": ["reversal", "decay", "volume_rank", "decay_delta", "reversal_zscore"],
            "high_vol": ["vol_ratio", "vol_decay", "combo_vol_mom", "combo_skew", "volume_rank"],
            "transition": ["reversal_rank", "decay_delta", "momentum_delta", "cs_rank_delta"],
        }

        preferred_names = regime_map.get(regime, [])

        # Score templates
        scored: list[tuple[str, dict, int]] = []
        for tpl_name, tpl in OPERATOR_TEMPLATES.items():
            score = 0
            # Regime match
            if tpl_name in preferred_names or tpl["category"] in preferred_names:
                score += 10
            # Hypothesis hint
            if hypothesis:
                h_lower = hypothesis.lower()
                if "momentum" in h_lower and tpl["category"] == "momentum":
                    score += 5
                if "reversal" in h_lower and tpl["category"] == "reversal":
                    score += 5
                if "volume" in h_lower and tpl["category"] == "volume":
                    score += 5
                if "volatility" in h_lower and tpl["category"] == "volatility":
                    score += 5
            # RAG hint
            if rag_context and rag_context.prompt_hint:
                if tpl_name in rag_context.prompt_hint.lower():
                    score += 3
            scored.append((tpl_name, tpl, score))

        # Sort by score descending, shuffle ties
        scored.sort(key=lambda x: (-x[2], random.random()))
        return [(n, t) for n, t, _ in scored]

    def _build_alpha(
        self,
        expression: str,
        region: Region,
        universe: Universe,
        hypothesis: str = "",
        logic: str = "",
        complexity: dict = None,
        category: str = "",
        template_name: str = "",
    ) -> AlphaExpression:
        self._counter += 1
        # Deterministic delay: volatility-based signals need D1 to avoid same-day vol clustering
        has_vol = "ts_std_dev" in expression or "ts_zscore" in expression
        delay = Delay(1) if has_vol else Delay(0)
        tags = [category] if category else []
        if template_name:
            tags.append(f"template:{template_name}")
        if complexity:
            tags.append(f"cx:{complexity['total_complexity']}")

        return AlphaExpression(
            expression=expression,
            region=region,
            universe=universe,
            delay=delay,
            neutralization=Neutralization.GLOBAL,
            stage=AlphaStage.IDEA,
            hypothesis=hypothesis or self._infer_hypothesis(expression),
            logic_explanation=logic,
            author=f"AlphaGeneratorAgent_v{self._counter}",
            tags=tags,
            source="agent",
        )

    def _infer_hypothesis(self, expression: str) -> str:
        ops = extract_operators(expression)
        if "ts_rank" in ops and "ts_delta" in ops:
            return "Ranked price momentum with delta adjustment"
        if "ts_rank" in ops:
            return "Rank-based momentum or mean reversion signal"
        if "ts_delta" in ops and "-" in expression:
            return "Short-term reversal after price movement"
        if "ts_std_dev" in ops:
            return "Volatility-adjusted return prediction"
        if "ts_decay" in ops:
            return "Decayed signal captures gradual information diffusion"
        if "volume" in expression.lower():
            return "Volume-price relationship predicts short-term returns"
        return "Cross-sectional factor anomaly"
