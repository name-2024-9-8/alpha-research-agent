"""
Alpha Version Control — Git-like versioning for alpha expressions.
Tracks lineage, performance changes, and market regime at creation.
"""

from __future__ import annotations

import logging
import uuid
from datetime import datetime, timezone
from typing import Optional

from common.models import (
    AlphaExpression,
    AlphaVersion,
    AlphaVersionLog,
    VersionAction,
)

logger = logging.getLogger(__name__)


class AlphaVersionControl:
    """
    Version control system for alpha expressions.

    Features:
    - Immutable version history per alpha
    - Lineage tracking (parent → child)
    - Performance delta between versions
    - Branch support (parallel experiments)
    - Rollback to any version
    - Diff between versions
    """

    def __init__(self):
        self._logs: dict[str, AlphaVersionLog] = {}  # alpha_id → version log

    def commit(
        self,
        alpha: AlphaExpression,
        new_expression: str,
        action: VersionAction,
        reason: str = "",
        market_regime: str = "sideways",
        old_metrics: Optional[dict] = None,
        new_metrics: Optional[dict] = None,
    ) -> AlphaVersion:
        """Create a new version of an alpha."""
        alpha_id = alpha.id or str(uuid.uuid4())[:8]

        # Get current log or create new
        log = self._logs.get(alpha_id)
        if log is None:
            log = AlphaVersionLog(alpha_id=alpha_id, versions=[])
            self._logs[alpha_id] = log

        # Find parent version
        parent_ver = None
        if log.versions:
            parent_ver = max(log.versions, key=lambda v: v.version)

        # Compute performance delta
        perf_delta = {}
        if old_metrics and new_metrics:
            for key in ["ic_ir", "sharpe", "fitness", "turnover", "drawdown"]:
                old_val = old_metrics.get(key, 0)
                new_val = new_metrics.get(key, 0)
                perf_delta[f"{key}_delta"] = round(new_val - old_val, 6)

        version = AlphaVersion(
            version=(parent_ver.version + 1) if parent_ver else 1,
            alpha_id=alpha_id,
            expression=new_expression,
            action=action,
            parent_version=parent_ver.version if parent_ver else None,
            reason=reason or action.value,
            performance_delta=perf_delta,
            market_regime_at_creation=market_regime,
            committed_at=datetime.now(timezone.utc),
            committed_by=alpha.author or "agent",
        )

        log.versions.append(version)

        logger.info(
            "[Version] alpha={} v{} ← {} (reason: {})",
            alpha_id, version.version, action.value, reason,
        )
        return version

    def rollback(self, alpha_id: str, target_version: int) -> Optional[AlphaVersion]:
        """Rollback an alpha to a specific version."""
        log = self._logs.get(alpha_id)
        if not log:
            return None

        target = next((v for v in log.versions if v.version == target_version), None)
        if target is None:
            return None

        # Create a new version pointing to the rolled-back expression
        new_version = AlphaVersion(
            version=target.version + 1,
            alpha_id=alpha_id,
            expression=target.expression,
            action=VersionAction.ROLLBACK,
            parent_version=target.version,
            reason=f"Rolled back to v{target_version}",
            market_regime_at_creation="unknown",
            committed_at=datetime.now(timezone.utc),
            committed_by="system",
        )
        log.versions.append(new_version)

        logger.info("[Version] Rolled back alpha {} to v{}", alpha_id, target_version)
        return new_version

    def get_log(self, alpha_id: str) -> Optional[AlphaVersionLog]:
        """Get version history for an alpha."""
        return self._logs.get(alpha_id)

    def get_version(self, alpha_id: str, version: int) -> Optional[AlphaVersion]:
        """Get a specific version of an alpha."""
        log = self._logs.get(alpha_id)
        if not log:
            return None
        return next((v for v in log.versions if v.version == version), None)

    def diff(self, alpha_id: str, v1: int, v2: int) -> dict:
        """Compare two versions of an alpha."""
        log = self._logs.get(alpha_id)
        if not log:
            return {}

        ver1 = next((v for v in log.versions if v.version == v1), None)
        ver2 = next((v for v in log.versions if v.version == v2), None)
        if not ver1 or not ver2:
            return {}

        return {
            "alpha_id": alpha_id,
            "version_1": v1,
            "expression_1": ver1.expression,
            "version_2": v2,
            "expression_2": ver2.expression,
            "performance_delta": ver2.performance_delta,
            "action": ver2.action.value,
            "reason": ver2.reason,
        }

    def list_all(self) -> list[dict]:
        """List all alpha version logs."""
        return [
            {
                "alpha_id": log.alpha_id,
                "total_versions": len(log.versions),
                "latest_version": max((v.version for v in log.versions), default=0),
                "latest_expression": log.versions[-1].expression if log.versions else "",
            }
            for log in self._logs.values()
        ]
