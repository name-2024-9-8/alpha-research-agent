"""
Alpha Generator Agent — Enhanced with research scientist integration,
AlphaDNA tracking, and knowledge-augmented generation.
"""

from __future__ import annotations

import hashlib
import logging
import random
from datetime import datetime, timezone
from typing import Optional

from loguru import logger

from agents.research_scientist import ResearchScientistAgent
from common.config import settings
from common.models import (
    AlphaDNA,
    AlphaExpression,
    AlphaStage,
    Delay,
    MarketState,
    Neutralization,
    Region,
    RAGContext,
    Universe,
)
from common.utils import estimate_complexity, validate_brackets

logger = logging.getLogger(__name__)

# Reuse existing templates from the original generator
from alpha_generator.agent import (
    FEATURE_POOL,
    OPERATOR_TEMPLATES,
    WINDOW_OPTIONS,
    AlphaGeneratorAgent as LegacyGenerator,
)


class AlphaGeneratorAgent(LegacyGenerator):
    """
    Enhanced Alpha Generator with:
    - Research Scientist integration (hypothesis → formula pipeline)
    - AlphaDNA tracking for each generated alpha
    - Knowledge-augmented generation via RAG
    - Regime-aware template selection
    """

    def __init__(self, knowledge_base=None, research_scientist: Optional[ResearchScientistAgent] = None):
        super().__init__(knowledge_base=knowledge_base)
        self.research_scientist = research_scientist or ResearchScientistAgent(
            knowledge_base=knowledge_base,
        )

    def generate(
        self,
        hypothesis: str = "",
        region: Region = Region.USA,
        universe: Universe = Universe.USA_3000,
        max_count: int = 10,
        exclude_expressions: Optional[list[str]] = None,
        knowledge_query: str = "",
        market_regime: str = "sideways",
        market_state: Optional[MarketState] = None,
        research_directions: Optional[list[dict]] = None,
    ) -> list[AlphaExpression]:
        """
        Generate alpha expressions with full research pipeline.

        Flow:
        1. If no hypothesis provided, get research directions from Research Scientist
        2. For each direction, instantiate templates with appropriate features/windows
        3. Attach AlphaDNA to each generated alpha
        4. Validate and deduplicate
        """
        exclude = {e.lower().strip() for e in (exclude_expressions or [])}

        # Step 1: Get research directions if not provided
        if research_directions is None and hypothesis:
            research_directions = self.research_scientist.propose(
                market_state=market_state,
                hypothesis_hint=hypothesis,
                region=region,
                universe=universe,
            )

        candidates: list[AlphaExpression] = []

        # Step 2: Generate from research directions
        if research_directions:
            for direction in research_directions:
                dir_candidates = self._generate_from_direction(
                    direction=direction,
                    region=region,
                    universe=universe,
                    exclude=exclude,
                    max_per_direction=max_count // len(research_directions) + 1,
                )
                candidates.extend(dir_candidates)

        # Step 3: Fall back to template-based generation
        if not candidates:
            candidates = super().generate(
                hypothesis=hypothesis,
                region=region,
                universe=universe,
                max_count=max_count,
                exclude_expressions=exclude_expressions,
                knowledge_query=knowledge_query,
                market_regime=market_regime,
            )

        # Step 4: Attach AlphaDNA
        for c in candidates:
            c.dna = c.to_dna()
            c.dna.regime_suitability = [market_regime] if market_regime else c.dna.regime_suitability

        # Deduplicate
        seen = set()
        unique = []
        for c in candidates:
            if c.expression not in seen:
                seen.add(c.expression)
                unique.append(c)

        logger.info(
            "Generated {} unique alphas with DNA (regime={}, directions={})",
            len(unique), market_regime, len(research_directions or []),
        )
        return unique[:max_count]

    def _generate_from_direction(
        self,
        direction: dict,
        region: Region,
        universe: Universe,
        exclude: set,
        max_per_direction: int,
    ) -> list[AlphaExpression]:
        """Instantiate alpha expressions from a research direction."""
        candidates = []
        features = direction.get("features", FEATURE_POOL)
        windows = direction.get("windows", WINDOW_OPTIONS)
        operators = direction.get("operators", [])
        hypothesis = direction.get("hypothesis", "")
        logic = direction.get("logic", "")
        category = direction.get("category", "")

        # Build operator-specific templates
        for feat in features:
            for window in windows:
                expr_str = self._build_from_operators(operators, feat, window)
                if not expr_str:
                    continue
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
                    logic=logic,
                    complexity=cx,
                    category=category,
                    template_name=f"direction:{direction.get('research_id', 'custom')}",
                ))
                if len(candidates) >= max_per_direction:
                    break
            if len(candidates) >= max_per_direction:
                break

        return candidates

    @staticmethod
    def _build_from_operators(operators: list[str], feature: str, window: int) -> Optional[str]:
        """Build an alpha expression from a list of preferred operators."""
        if not operators:
            return None

        # Pick 2-3 operators to combine
        n_ops = random.randint(1, min(3, len(operators)))
        chosen = random.sample(operators, n_ops)

        # Build expression
        parts = []
        for op in chosen:
            if op.startswith("ts_"):
                parts.append(f"{op}({feature}, {window})")
            elif op == "rank":
                if parts:
                    parts[-1] = f"rank({parts[-1]})"
                else:
                    parts.append(f"rank({feature})")
            else:
                parts.append(f"{op}({feature})")

        # Combine with arithmetic
        if len(parts) == 1:
            return parts[0]

        # Avoid rank*rank (both in [0,1], product signal is too weak).
        # Use subtraction for two rank-wrapped parts, addition for others.
        if len(parts) == 2:
            both_ranked = parts[0].startswith("rank(") and parts[1].startswith("rank(")
            if both_ranked:
                return f"{parts[0]} - {parts[1]}"
            return f"({parts[0]} + {parts[1]}) / 2"
        # 3+ operators: average all ranked, subtract unranked combos
        return f"({parts[0]} + {parts[1]} + {' + '.join(parts[2:])}) / {len(parts)}"
