"""
WorldQuant Brain API Client — submit, query, and manage alpha submissions.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Optional

import httpx

from common.config import settings

logger = logging.getLogger(__name__)


class WQBClient:
    """
    Client for WorldQuant Brain (WQB) API.

    Supports:
    - Submit new alpha expressions
    - Query submission status
    - List approved alphas
    - Get alpha metrics (fitness, IC, etc.)
    """

    BASE_URL = "https://api.worldquantbrain.com"

    def __init__(self, token: Optional[str] = None, base_url: Optional[str] = None):
        self.token = token or settings.wqb_token
        self.base_url = base_url or settings.wqb_base_url
        if not self.token:
            logger.warning("WQB token not configured. Set WQB_TOKEN in .env")

    def _headers(self) -> dict:
        return {
            "Authorization": f"Bearer {self.token}",
            "Content-Type": "application/json",
        }

    # ── Submit Alpha ───────────────────────────────────────────────

    def submit_alpha(
        self,
        expression: str,
        instrument_type: str = "Equity",
        universe: str = "USA_3000",
        delay: int = 0,
        neutralization: str = "Global",
        unit_handling: str = "vs",
        value_processing: str = "gauss_rm2",
        nan_handling: str = "off",
        visualization: str = "None",
        panel: str = "equal_weighted",
        timestamp_handling: str = "discard",
        past_point_lookback: str = "1day",
    ) -> dict:
        """
        Submit an alpha expression to WorldQuant Brain.

        Returns:
            Dict with submission_id and status.
        """
        payload = {
            "instrumentType": instrument_type,
            "expression": {
                "expression": expression,
                "delay": delay,
                "unitHandling": unit_handling,
                "valueProcessing": value_processing,
                "nanHandling": nan_handling,
                "visualization": visualization,
                "panel": panel,
                "timestampHandling": timestamp_handling,
                "pastPointLookback": past_point_lookback,
            },
            "universe": universe,
            "neutralization": neutralization,
        }

        try:
            resp = httpx.post(
                f"{self.base_url}/data/v1/alpha/",
                headers=self._headers(),
                json=payload,
                timeout=30,
            )
            if resp.status_code == 201:
                data = resp.json()
                submission_id = data.get("id", "")
                logger.info("Alpha submitted successfully: id=%s expr=%s", submission_id, expression[:50])
                return {
                    "success": True,
                    "submission_id": submission_id,
                    "expression": expression,
                    "message": "Alpha submitted to WorldQuant Brain",
                }
            else:
                logger.error("Submit failed: %d %s", resp.status_code, resp.text)
                return {
                    "success": False,
                    "error": resp.text,
                    "status_code": resp.status_code,
                }
        except httpx.HTTPError as e:
            logger.error("HTTP error during submission: %s", e)
            return {"success": False, "error": str(e)}

    # ── Query Status ───────────────────────────────────────────────

    def get_submission_status(self, submission_id: str) -> dict:
        """Check the processing status of a submitted alpha."""
        try:
            resp = httpx.get(
                f"{self.base_url}/data/v1/alpha/{submission_id}/processing-status",
                headers=self._headers(),
                timeout=15,
            )
            if resp.status_code == 200:
                return resp.json()
            return {"error": resp.text, "status_code": resp.status_code}
        except httpx.HTTPError as e:
            return {"error": str(e)}

    # ── List My Alphas ─────────────────────────────────────────────

    def list_my_alphas(self, limit: int = 50, offset: int = 0) -> list[dict]:
        """List all alphas owned by the current user."""
        try:
            resp = httpx.get(
                f"{self.base_url}/data/v1/alpha/",
                headers=self._headers(),
                params={"limit": limit, "offset": offset},
                timeout=15,
            )
            if resp.status_code == 200:
                data = resp.json()
                return data.get("results", [])
            return []
        except httpx.HTTPError as e:
            logger.error("Failed to list alphas: %s", e)
            return []

    # ── Get Alpha Details ──────────────────────────────────────────

    def get_alpha_details(self, alpha_id: str) -> dict:
        """Get detailed metrics for a specific alpha."""
        try:
            resp = httpx.get(
                f"{self.base_url}/data/v1/alpha/{alpha_id}",
                headers=self._headers(),
                timeout=15,
            )
            if resp.status_code == 200:
                return resp.json()
            return {"error": resp.text}
        except httpx.HTTPError as e:
            return {"error": str(e)}

    # ── Bulk Submit ────────────────────────────────────────────────

    def bulk_submit(self, expressions: list[str], **kwargs) -> list[dict]:
        """Submit multiple alphas in sequence."""
        results = []
        for expr in expressions:
            result = self.submit_alpha(expr, **kwargs)
            result["expression"] = expr
            results.append(result)
        return results

    # ── Auto-Submit Qualified Alphas ───────────────────────────────

    def submit_qualified_alphas(self, alphas: list[dict], min_fitness: float = 0.5) -> list[dict]:
        """
        Automatically submit alphas that pass quality thresholds.

        Args:
            alphas: List of alpha dicts with 'expression' and 'fitness' keys
            min_fitness: Minimum fitness score to qualify for submission

        Returns:
            List of submission results
        """
        qualified = [a for a in alphas if a.get("fitness", 0) >= min_fitness]
        logger.info("%d/%d alphas qualified for submission (threshold: %.2f)",
                     len(qualified), len(alphas), min_fitness)

        results = []
        for alpha in qualified:
            result = self.submit_alpha(expression=alpha["expression"])
            result["fitness"] = alpha.get("fitness")
            result["expression_preview"] = alpha.get("expression", "")[:60]
            results.append(result)

        success_count = sum(1 for r in results if r.get("success"))
        logger.info("Submission complete: %d/%d successful", success_count, len(results))
        return results
