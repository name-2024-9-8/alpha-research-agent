"""
Enhanced Knowledge Base with Alpha Memory, pattern learning, and RAG.
Stores successful/failed alpha patterns for continual learning.
Supports SQLite persistence for cross-process survival.
"""

from __future__ import annotations

import json
import logging
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from common.models import (
    AlphaMemoryEntry,
    KnowledgeDoc,
    MarketRegime,
    RAGContext,
)

logger = logging.getLogger(__name__)

DEFAULT_KB_PATH = Path(__file__).parent.parent / "data" / "knowledge_base.json"


class EnhancedKnowledgeBase:
    """
    Knowledge base with alpha memory and pattern learning.

    Stores:
    - Successful alpha patterns (what works, when, why)
    - Failed alpha patterns (what doesn't work, why it failed)
    - Regime-specific effectiveness
    - Learned transformation rules

    Enables:
    - RAG-enhanced alpha generation
    - Pattern-based hypothesis generation
    - Avoiding known failure modes

    Persistence:
    - In-memory by default
    - Call persist() / load() to save/load JSON file
    """

    def __init__(self, persist_path: Optional[Path] = None):
        self._docs: dict[str, KnowledgeDoc] = {}
        self._memories: dict[str, AlphaMemoryEntry] = {}
        self._patterns: list[str] = []
        self._persist_path = persist_path or DEFAULT_KB_PATH
        # Auto-load existing data
        self.load()

    # ── Persistence ──────────────────────────────────────────────

    def persist(self) -> bool:
        """Save all knowledge base state to JSON file."""
        try:
            self._persist_path.parent.mkdir(parents=True, exist_ok=True)
            data = {
                "docs": {k: v.model_dump() for k, v in self._docs.items()},
                "memories": {k: v.model_dump() for k, v in self._memories.items()},
                "patterns": self._patterns,
                "saved_at": datetime.now(timezone.utc).isoformat(),
            }
            self._persist_path.write_text(json.dumps(data, ensure_ascii=False, indent=2))
            logger.info("Knowledge base persisted to {}", self._persist_path)
            return True
        except Exception as e:
            logger.error("Failed to persist knowledge base: {}", e)
            return False

    def load(self) -> bool:
        """Load knowledge base state from JSON file."""
        if not self._persist_path.exists():
            return False
        try:
            data = json.loads(self._persist_path.read_text())
            # Restore docs
            for k, v in data.get("docs", {}).items():
                self._docs[k] = KnowledgeDoc(**v)
            # Restore memories
            for k, v in data.get("memories", {}).items():
                self._memories[k] = AlphaMemoryEntry(**v)
            # Restore patterns
            self._patterns = data.get("patterns", [])
            logger.info("Knowledge base loaded: {} docs, {} memories, {} patterns",
                        len(self._docs), len(self._memories), len(self._patterns))
            return True
        except Exception as e:
            logger.error("Failed to load knowledge base: {}", e)
            return False

    # ── Document Management ──────────────────────────────────────

    def add_doc(self, doc: KnowledgeDoc):
        """Add a knowledge document."""
        self._docs[doc.doc_id] = doc
        logger.debug("Added knowledge doc: {} ({})", doc.title, doc.doc_id)

    def search(self, query: str, limit: int = 10) -> list[KnowledgeDoc]:
        """Search knowledge base by query relevance."""
        query_lower = query.lower()
        scored = []
        for doc in self._docs.values():
            score = 0.0
            if query_lower in doc.title.lower():
                score += 3.0
            if query_lower in doc.content.lower():
                score += 1.0
            if doc.category and query_lower in doc.category.lower():
                score += 2.0
            if score > 0:
                scored.append((score, doc))

        scored.sort(reverse=True, key=lambda x: x[0])
        return [d for _, d in scored[:limit]]

    def retrieve_for_generation(
        self, query: str, regime: str, limit: int = 5
    ) -> Optional[RAGContext]:
        """Retrieve knowledge for alpha generation context."""
        docs = self.search(query, limit=limit)
        if not docs:
            return None

        hints = []
        for doc in docs:
            if doc.metadata.get("effective_regimes"):
                if regime in doc.metadata["effective_regimes"]:
                    hints.append(doc.title)

        prompt_hint = "; ".join(hints) if hints else "No specific hints"

        return RAGContext(
            query=query,
            docs=docs,
            prompt_hint=prompt_hint,
        )

    # ── Alpha Memory ─────────────────────────────────────────────

    def record_success(self, alpha_id: str, expression: str, metrics: dict, regime: str = "sideways"):
        """Record a successful alpha pattern."""
        mem_id = f"mem_{uuid.uuid4().hex[:8]}"
        entry = AlphaMemoryEntry(
            memory_id=mem_id,
            alpha_expression=expression,
            outcome="success",
            ic_ir_peak=abs(metrics.get("ic_ir", 0)),
            ic_ir_current=abs(metrics.get("ic_ir", 0)),
            success_factors=[
                f"IC IR: {metrics.get('ic_ir', 0):.4f}",
                f"Sharpe: {metrics.get('sharpe', 0):.2f}",
                f"Regime: {regime}",
            ],
            applicable_regimes=[regime],
            learned_patterns=self._extract_patterns(expression, metrics),
            created_at=datetime.now(timezone.utc),
        )
        self._memories[mem_id] = entry
        self._patterns.extend(entry.learned_patterns)
        logger.info("Recorded alpha success: {} (IC IR={:.4f})", alpha_id, entry.ic_ir_peak)

    def record_failure(self, alpha_id: str, expression: str, reasons: list[str], metrics: dict = None):
        """Record a failed alpha pattern."""
        mem_id = f"mem_{uuid.uuid4().hex[:8]}"
        entry = AlphaMemoryEntry(
            memory_id=mem_id,
            alpha_expression=expression,
            outcome="failure",
            ic_ir_peak=abs(metrics.get("ic_ir", 0)) if metrics else 0.0,
            failure_reasons=reasons,
            learned_patterns=[f"Failed: {'; '.join(reasons[:3])}"],
            created_at=datetime.now(timezone.utc),
        )
        self._memories[mem_id] = entry
        self._patterns.extend(entry.learned_patterns)
        logger.info("Recorded alpha failure: {} — {}", alpha_id, "; ".join(reasons[:2]))

    def record_decline(self, memory_id: str, current_ic_ir: float, regime: str = "unknown"):
        """Record that a previously successful alpha has declined."""
        if memory_id in self._memories:
            entry = self._memories[memory_id]
            entry.outcome = "declining"
            entry.ic_ir_current = current_ic_ir
            entry.learned_patterns.append(
                f"Declined in regime {regime}: IC IR dropped to {current_ic_ir:.4f}"
            )

    def get_learned_patterns(self, regime: Optional[str] = None) -> list[str]:
        """Get learned patterns, optionally filtered by regime."""
        if regime:
            return [
                p for p in self._patterns
                if regime.lower() in p.lower() or "regime" not in p.lower()
            ]
        return self._patterns[-50:]

    def get_effective_patterns_for_regime(self, regime: str) -> list[str]:
        """Get patterns known to be effective in a specific regime."""
        effective = []
        for mem in self._memories.values():
            if mem.outcome == "success" and regime in mem.applicable_regimes:
                effective.extend(mem.success_factors)
        return effective

    # ── Pattern Extraction ───────────────────────────────────────

    def _extract_patterns(self, expression: str, metrics: dict) -> list[str]:
        """Extract learnable patterns from an alpha expression and its metrics."""
        patterns = []

        import re
        ops = re.findall(r'(ts_\w+|group_\w+)', expression)
        if ops:
            patterns.append(f"Operators: {','.join(ops)}")

        ic_ir = abs(metrics.get("ic_ir", 0))
        if ic_ir > 0.05:
            patterns.append("High IC IR alpha (>0.05)")
        if metrics.get("turnover", 0) < 0.2:
            patterns.append("Low turnover alpha (<20%)")
        if metrics.get("sharpe", 0) > 2.0:
            patterns.append("High Sharpe alpha (>2.0)")

        return patterns

    def get_memory_stats(self) -> dict:
        """Get statistics about recorded memories."""
        outcomes = {}
        for mem in self._memories.values():
            outcomes[mem.outcome] = outcomes.get(mem.outcome, 0) + 1
        return {
            "total_memories": len(self._memories),
            "outcomes": outcomes,
            "total_patterns": len(self._patterns),
            "documents": len(self._docs),
        }
