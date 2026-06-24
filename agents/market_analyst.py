"""
Market Analyst Agent — Analyzes market regime, volatility, liquidity, and style factors.
Provides contextual intelligence for the research pipeline.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone

import numpy as np
import polars as pl

from common.models import MarketRegime, MarketState

logger = logging.getLogger(__name__)


class MarketAnalystAgent:
    """
    Analyzes current market conditions to inform alpha generation.

    Outputs:
    - Market regime classification (bull/bear/sideways/high_vol/transition)
    - Volatility environment (VIX proxy, realized vol)
    - Liquidity assessment
    - Sector momentum signals
    - Market breadth indicators
    """

    def __init__(self, lookback: int = 60):
        self.lookback = lookback

    def analyze(self, df: Optional[pl.DataFrame] = None, **kwargs) -> MarketState:
        """Analyze market state from OHLCV data or kwargs."""
        regime = self._classify_regime(**kwargs)
        vix = kwargs.get("vix", self._estimate_vix(**kwargs))
        trend = self._estimate_trend(**kwargs)
        vol_20d = kwargs.get("realized_vol_20d", 0.20)

        return MarketState(
            regime=regime,
            vix_level=round(vix, 2),
            avg_turnover=kwargs.get("avg_turnover"),
            liquidity_score=kwargs.get("liquidity_score", self._assess_liquidity(vix, **kwargs)),
            trend_strength=round(trend, 4),
            vol_history_20d=round(vol_20d, 4),
            market_breadth=kwargs.get("market_breadth"),
            advance_decline_ratio=kwargs.get("advance_decline_ratio"),
            sector_momentum=kwargs.get("sector_momentum", {}),
            detected_anomalies=self._detect_anomalies(vix, trend, vol_20d, **kwargs),
            computed_at=datetime.now(timezone.utc),
        )

    def _classify_regime(self, **kwargs) -> MarketRegime:
        """Classify current market regime using multiple signals."""
        vix = kwargs.get("vix", kwargs.get("vix_level"))
        trend = kwargs.get("trend_strength", kwargs.get("trend", 0))
        vol = kwargs.get("realized_vol_20d", kwargs.get("volatility", 0.20))

        # VIX-based classification
        if vix is not None:
            if vix > 30:
                return MarketRegime.HIGH_VOL
            if vix < 15 and trend > 0.3:
                return MarketRegime.BULL
            if vix < 15 and trend < -0.3:
                return MarketRegime.BEAR

        # Trend + vol classification
        if abs(trend) < 0.1 and vol < 0.25:
            return MarketRegime.SIDEWAYS
        if vol >= 0.25:
            return MarketRegime.HIGH_VOL
        if trend > 0.1:
            return MarketRegime.BULL
        if trend < -0.1:
            return MarketRegime.BEAR
        return MarketRegime.TRANSITION

    def _estimate_vix(self, **kwargs) -> float:
        """Estimate VIX from realized volatility."""
        vol = kwargs.get("realized_vol_20d", 0.22)
        return vol * np.sqrt(252) * 10  # Rough VIX proxy

    def _estimate_trend(self, **kwargs) -> float:
        """Estimate trend strength from market breadth or price data."""
        if "trend_strength" in kwargs:
            return kwargs["trend_strength"]
        if "market_breadth" in kwargs:
            return kwargs["market_breadth"]
        # Default: mild uptrend
        return 0.15

    def _assess_liquidity(self, vix: float, **kwargs) -> float:
        """Assess market liquidity on 0-1 scale. Higher = more liquid."""
        if vix is None:
            vix = self._estimate_vix(**kwargs)
        # Higher VIX → lower liquidity
        base = 1.0 - min(vix / 50.0, 0.8)
        return round(max(0.1, base), 4)

    def _detect_anomalies(self, vix: float, trend: float, vol: float, **kwargs) -> list[str]:
        """Detect unusual market conditions."""
        anomalies = []
        if vix > 35:
            anomalies.append("Extreme fear: VIX > 35")
        if abs(trend) > 0.5:
            anomalies.append(f"Strong trend detected: {trend:+.3f}")
        if vol > 0.35:
            anomalies.append("Abnormally high volatility")
        if vix < 12:
            anomalies.append(" complacent market: VIX < 12")
        return anomalies
