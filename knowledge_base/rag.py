"""
Knowledge Base Module — RAG integration with IMA OpenAPI + local FAISS index.
Provides retrieval-augmented generation for alpha research.
"""

from __future__ import annotations

import json
import logging
import subprocess
from pathlib import Path
from typing import Optional

from common.config import settings
from common.models import KnowledgeDoc, RAGContext

logger = logging.getLogger(__name__)

SKILL_DIR = Path(__file__).parent.parent.parent / ".claude" / "skills" / "ima-skill"


class IMAKnowledgeBase:
    """Interface to IMA OpenAPI knowledge-base for RAG retrieval."""

    def __init__(
        self,
        client_id: Optional[str] = None,
        api_key: Optional[str] = None,
        kb_id: Optional[str] = None,
    ):
        self.client_id = client_id or settings.ima_client_id
        self.api_key = api_key or settings.ima_api_key
        self.kb_id = kb_id or settings.ima_knowledge_base_id

    def _call_api(self, endpoint: str, body: dict) -> dict:
        opts = json.dumps({"clientId": self.client_id, "apiKey": self.api_key})
        cmd = ["node", str(SKILL_DIR / "ima_api.cjs"), endpoint, json.dumps(body), opts]
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
            if result.returncode != 0:
                logger.error("IMA API error: %s", result.stderr)
                return {"code": -1, "msg": result.stderr}
            return json.loads(result.stdout)
        except subprocess.TimeoutExpired:
            logger.error("IMA API timeout")
            return {"code": -1, "msg": "timeout"}
        except Exception as e:
            logger.error("IMA API exception: %s", e)
            return {"code": -1, "msg": str(e)}

    def search(self, query: str, limit: int = 10) -> list[KnowledgeDoc]:
        if not self.kb_id:
            return []
        resp = self._call_api(
            "openapi/wiki/v1/search_knowledge",
            {"query": query, "knowledge_base_id": self.kb_id, "cursor": ""},
        )
        docs = []
        if resp.get("code") == 0:
            for item in resp.get("data", {}).get("info_list", []):
                docs.append(KnowledgeDoc(
                    doc_id=item.get("media_id", ""),
                    title=item.get("title", ""),
                    content=item.get("summary", "") or item.get("content", ""),
                    similarity=0.0,
                    category=item.get("media_type_str", ""),
                    metadata=item,
                ))
        return docs

    def retrieve_for_generation(self, hypothesis: str, market_context: str) -> RAGContext:
        """Multi-query expansion for better RAG recall."""
        queries = [
            hypothesis,
            f"alpha formula logic {hypothesis}",
            f"factor operator momentum reversal volatility",
            market_context,
        ]
        all_docs = []
        seen = set()
        for q in queries:
            for doc in self.search(q, limit=5):
                if doc.doc_id not in seen:
                    all_docs.append(doc)
                    seen.add(doc.doc_id)

        hint_parts = [f"- {d.title}: {d.content[:200]}" for d in all_docs[:5]]
        return RAGContext(
            query=hypothesis,
            docs=all_docs,
            prompt_hint="\n".join(hint_parts) if hint_parts else "No relevant knowledge found.",
        )

    def browse(self, cursor: str = "", limit: int = 20) -> dict:
        if not self.kb_id:
            return {}
        return self._call_api(
            "openapi/wiki/v1/get_knowledge_list",
            {"knowledge_base_id": self.kb_id, "cursor": cursor, "limit": limit},
        )

    def get_alpha_formulas(self, category: str = "alpha") -> list[str]:
        docs = self.search(category, limit=20)
        return [d.content[:500] for d in docs if "formula" in d.title.lower() or "alpha" in d.title.lower()]
