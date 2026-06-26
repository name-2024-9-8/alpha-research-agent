"""
Research Scientist Agent — Proposes financial hypotheses and research directions.
Simulates a quantitative researcher who designs factor logic before formula generation.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Optional

from common.models import (
    AlphaDNA,
    AlphaExpression,
    AlphaStage,
    Delay,
    MarketRegime,
    MarketState,
    Neutralization,
    RAGContext,
    Region,
    Universe,
)

logger = logging.getLogger(__name__)


# ── Research Templates ─────────────────────────────────────────────
# Each template encodes a financial hypothesis with structured logic.

RESEARCH_HYPOTHESES = [
    {
        "id": "vol_premium_reversal",
        "title": "Volatility Premium Reversal",
        "hypothesis": "Stocks with anomalously high realized volatility tend to reverse after extreme readings.",
        "logic": "Investors overreact to recent volatility spikes, selling high-vol stocks beyond fundamentals. Mean reversion exploits this behavioral bias.",
        "category": "volatility",
        "regimes": ["high_vol", "bear", "transition"],
        "features": ["returns", "volume", "close"],
        "preferred_operators": ["ts_std_dev", "ts_delta", "rank", "ts_zscore"],
        "windows": [10, 20, 30],
    },
    {
        "id": "volume_anomaly_momentum",
        "title": "Volume Anomaly Momentum",
        "hypothesis": "Abnormal volume preceding price moves predicts short-term continuation.",
        "logic": "Informed trading creates volume surges before price reactions. Volume anomaly is a leading indicator of directional momentum.",
        "category": "volume",
        "regimes": ["bull", "transition"],
        "features": ["volume", "returns", "close"],
        "preferred_operators": ["ts_mean", "ts_rank", "ts_delta", "rank"],
        "windows": [5, 10, 20],
    },
    {
        "id": "cross_sectional_dispersion",
        "title": "Cross-Sectional Dispersion Signal",
        "hypothesis": "Wide cross-sectional dispersion in returns indicates regime transition and predicts mean reversion.",
        "logic": "High dispersion suggests divergent views and information asymmetry. After extreme dispersion, returns tend to compress.",
        "category": "cross_sectional",
        "regimes": ["transition", "high_vol", "sideways"],
        "features": ["returns", "close"],
        "preferred_operators": ["ts_std_dev", "ts_mean", "rank", "ts_ir"],
        "windows": [5, 10, 20],
    },
    {
        "id": "decay_volume_signal",
        "title": "Decaying Volume Signal",
        "hypothesis": "Recent volume surges have predictive power that decays over time, creating a time-varying signal.",
        "logic": "Information dissemination is gradual. Volume-based signals decay as the information gets fully priced in.",
        "category": "volume",
        "regimes": ["bull", "bear", "sideways"],
        "features": ["volume", "close", "returns"],
        "preferred_operators": ["ts_decay_linear", "ts_delta", "rank"],
        "windows": [5, 10, 15],
    },
    {
        "id": "skewness_preference",
        "title": "Skewness Preference Effect",
        "hypothesis": "Stocks with positive skewness in recent returns are overpriced due to lottery preference, leading to lower future returns.",
        "logic": "Behavioral finance: investors prefer skewed payoffs. Positive skew stocks earn lower risk-adjusted returns due to overpricing.",
        "category": "volatility",
        "regimes": ["bull", "transition", "high_vol"],
        "features": ["returns", "close"],
        "preferred_operators": ["ts_skewness", "rank", "ts_decay_linear"],
        "windows": [10, 20, 30],
    },
    {
        "id": "liquidity_scrunch_predicts",
        "title": "Liquidity Suddenness Predicts Reversal",
        "hypothesis": "Sudden drops in liquidity (turnover) predict short-term price reversal.",
        "logic": "Liquidity crunches indicate temporary dislocation. As liquidity normalizes, prices revert to fundamental levels.",
        "category": "volume",
        "regimes": ["sideways", "high_vol", "bear"],
        "features": ["turnover", "close", "volume"],
        "preferred_operators": ["ts_delta", "ts_mean", "rank", "ts_decay_linear"],
        "windows": [5, 10, 20],
    },
]


class ResearchScientistAgent:
    """
    Simulates a quantitative researcher.

    Pipeline:
    1. Receive market state from Market Analyst
    2. Retrieve relevant research hypotheses from knowledge base
    3. Select the best hypothesis for current conditions
    4. Produce structured research direction with factor logic
    5. Hand off to Alpha Generator for formula instantiation
    """

    def __init__(self, knowledge_base: Optional[object] = None):
        self.kb = knowledge_base

    def propose(
        self,
        market_state: Optional[MarketState] = None,
        hypothesis_hint: str = "",
        rag_context: Optional[RAGContext] = None,
        region: Region = Region.USA,
        universe: Universe = Universe.USA_3000,
    ) -> list[dict]:
        """
        Propose research directions based on market conditions.

        Returns list of research directions:
        {
            "hypothesis": str,
            "logic": str,
            "category": str,
            "regimes": list,
            "features": list,
            "operators": list,
            "windows": list,
            "confidence": float,
        }
        """
        directions = []

        # Determine dominant regime
        regime = market_state.regime.value if market_state else "sideways"

        # Score each hypothesis against current regime
        scored = []
        for hyp in RESEARCH_HYPOTHESES:
            score = self._score_hypothesis(hyp, regime, hypothesis_hint, rag_context)
            if score > 0:
                scored.append((score, hyp.get("id", ""), hyp))

        # Sort by score descending, tie-break by id for stability
        scored.sort(key=lambda x: x[0], reverse=True)

        for score, _, hyp in scored[:5]:
            directions.append({
                "hypothesis": hyp["hypothesis"],
                "logic": hyp["logic"],
                "category": hyp["category"],
                "regimes": hyp["regimes"],
                "features": hyp["features"],
                "operators": hyp["preferred_operators"],
                "windows": hyp["windows"],
                "confidence": round(min(score / 100.0, 1.0), 4),
                "research_id": hyp["id"],
            })

        logger.info(
            "Research Scientist proposed %d directions for regime=%s",
            len(directions), regime,
        )
        return directions

    def _score_hypothesis(
        self,
        hyp: dict,
        regime: str,
        hint: str,
        rag: Optional[RAGContext],
    ) -> float:
        """Score a hypothesis for suitability in current conditions."""
        score = 0.0

        # Regime match
        if regime in hyp["regimes"]:
            score += 50

        # Hint match
        if hint:
            hint_lower = hint.lower()
            if hyp["category"] in hint_lower:
                score += 20
            if hyp.get("research_id", hyp.get("id", "")).split("_")[0] in hint_lower:
                score += 15

        # RAG hint
        if rag and rag.prompt_hint:
            rid = hyp.get("research_id", hyp.get("id", ""))
            if rid and rid in rag.prompt_hint.lower():
                score += 10

        # Base prior
        score += 10

        return score

    def hypothesize_from_natural_language(self, nl_hypothesis: str) -> dict:
        """Convert a natural language hypothesis into structured research direction."""
        nl_lower = nl_hypothesis.lower()

        # Keyword-based classification
        category = "mixed"
        if any(w in nl_lower for w in ["volume", "turnover", "liquidity"]):
            category = "volume"
        elif any(w in nl_lower for w in ["momentum", "trend", "continue"]):
            category = "momentum"
        elif any(w in nl_lower for w in ["reversal", "mean reversion", "pullback"]):
            category = "reversal"
        elif any(w in nl_lower for w in ["volatility", "vol", "std", "variance"]):
            category = "volatility"
        elif any(w in nl_lower for w in ["skew", "distribution", "asymmetric"]):
            category = "cross_sectional"

        return {
            "hypothesis": nl_hypothesis,
            "logic": self._infer_logic(nl_lower, category),
            "category": category,
            "regimes": ["bull", "bear", "sideways"],
            "features": ["close", "volume", "returns"],
            "operators": ["rank", "ts_delta", "ts_mean"],
            "windows": [5, 10, 20],
            "confidence": 0.5,
            "research_id": "custom",
        }

    @staticmethod
    def _infer_logic(nl: str, category: str) -> str:
        """Generate a plausible financial logic from the hypothesis."""
        logic_map = {
            "volume": "Volume-based signals capture information flow and investor sentiment shifts.",
            "momentum": "Momentum effects arise from gradual information diffusion and investor herding.",
            "reversal": "Short-term reversals stem from investor overreaction and liquidity trading.",
            "volatility": "Volatility clustering creates predictable patterns in risk premia.",
            "cross_sectional": "Cross-sectional dispersion reflects heterogeneous information and expectations.",
        }
        return logic_map.get(category, "The factor captures a systematic market anomaly.")
