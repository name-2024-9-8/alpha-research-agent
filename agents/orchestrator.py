"""
Multi-Agent Orchestrator — coordinates all specialized agents in the research pipeline.
Implements the full research factory flow:
  Market Analyst → Research Scientist → Alpha Generator → Backtest → Critic → Alpha Doctor → Evolution → Portfolio
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from datetime import datetime, timezone
from typing import Any, Optional

from common.models import (
    AgentMessage,
    AgentRole,
    AlphaExpression,
    AlphaQualityScore,
    AlphaStage,
    BacktestMetrics,
    BacktestRequest,
    BacktestResult,
    CritiqueResult,
    MarketRegime,
    MarketState,
    PipelineRun,
    PipelineStage,
    PipelineStatus,
)

logger = logging.getLogger(__name__)


class AgentOrchestrator:
    """
    Central coordinator for the multi-agent research system.

    Manages:
    - Agent lifecycle and messaging
    - Pipeline orchestration
    - Inter-agent communication via AgentMessage bus
    - Stage tracking and timing
    """

    def __init__(self):
        self._inbox: dict[str, list[AgentMessage]] = {}
        self._pipeline_run: Optional[PipelineRun] = None
        self._agents: dict[AgentRole, object] = {}

    # ── Pipeline Orchestration ───────────────────────────────────

    async def run_full_pipeline(
        self,
        hypothesis: str = "",
        region: str = "USA",
        universe: str = "USA_3000",
        max_count: int = 20,
        min_ic_ir: float = 0.03,
        do_critic: bool = True,
        do_evolve: bool = False,
        do_predict: bool = True,
        data_source: str = "synthetic",
        symbols: Optional[list[str]] = None,
        file_path: Optional[str] = None,
        **kwargs,
    ) -> dict:
        """Execute the full research pipeline with stage tracking."""
        run_id = f"run_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"
        self._pipeline_run = PipelineRun(id=run_id, status=PipelineStatus.PENDING)

        stages = [
            PipelineStage(name="market_analysis"),
            PipelineStage(name="alpha_generation"),
            PipelineStage(name="backtesting"),
            PipelineStage(name="critique"),
            PipelineStage(name="scoring"),
            PipelineStage(name="prediction"),
            PipelineStage(name="evolution"),
            PipelineStage(name="portfolio_optimization"),
        ]
        self._pipeline_run.stages = stages

        results = {
            "run": self._pipeline_run,
            "alphas": [],
            "scores": [],
            "stages": [],
        }

        try:
            # Stage 1: Market Analysis
            await self._stage(stages, 0, "analyzing")
            market_state = await self._analyze_market(region, **kwargs)
            self._broadcast(AgentMessage(
                sender=AgentRole.MARKET_ANALYST,
                receiver=AgentRole.ALPHA_GENERATOR,
                msg_type="market_state",
                payload={"state": market_state.model_dump()},
            ))
            results["market_state"] = market_state.model_dump()
            logger.info("[Pipeline] Market analysis complete: regime={}", market_state.regime.value)
            await self._stage_done(stages, 0)

            # Stage 2: Alpha Generation
            await self._stage(stages, 1, "generating")
            alphas = await self._generate_alphas(
                hypothesis=hypothesis,
                region=region,
                universe=universe,
                max_count=max_count,
                market_regime=market_state.regime.value,
                market_state=market_state,
                **kwargs,
            )
            self._pipeline_run.alphas_generated = len(alphas)
            self._broadcast(AgentMessage(
                sender=AgentRole.ALPHA_GENERATOR,
                receiver=AgentRole.BACKTEST_AGENT,
                msg_type="new_alphas",
                payload={"count": len(alphas)},
            ))
            results["alphas"] = [a.model_dump() for a in alphas]
            logger.info("[Pipeline] Generated {} alpha candidates", len(alphas))
            await self._stage_done(stages, 1)

            # Stage 3: Backtesting
            await self._stage(stages, 2, "backtesting")
            backtest_results = await self._backtest_alphas(alphas, data_source=data_source, symbols=symbols, file_path=file_path, **kwargs)
            self._pipeline_run.alphas_backtested = len(backtest_results)
            results["backtests"] = {k: v.model_dump() for k, v in backtest_results.items()}
            logger.info("[Pipeline] Backtested {} alphas", len(backtest_results))
            await self._stage_done(stages, 2)

            # Stage 4: Critique (if enabled)
            if do_critic:
                await self._stage(stages, 3, "critiquing")
                critiques = await self._critique_alphas(alphas, backtest_results)
                results["critiques"] = {k: v.model_dump() for k, v in critiques.items()}

                # Filter out rejected alphas
                approved = [
                    a for a in alphas
                    if critiques.get(a.id, CritiqueResult(verdict="approve")).verdict.value != "reject"
                ]
                alphas = approved
                self._pipeline_run.alphas_approved = len(alphas)
                logger.info("[Pipeline] Critique complete: {} approved out of {}", len(alphas), len(backtest_results))
                await self._stage_done(stages, 3)

            # Stage 5: ML Prediction (if enabled)
            if do_predict:
                await self._stage(stages, 5, "predicting")
                predictions = await self._predict_alpha_quality(alphas, backtest_results)
                results["predictions"] = predictions
                logger.info("[Pipeline] ML predictions complete")
                await self._stage_done(stages, 5)

            # Stage 6: Scoring
            await self._stage(stages, 4, "scoring")
            scores = await self._score_alphas(alphas, backtest_results)
            self._pipeline_run.alphas_scored = len(scores)
            results["scores"] = [s.model_dump() for s in scores]
            logger.info("[Pipeline] Scored {} alphas", len(scores))
            await self._stage_done(stages, 4)

            # Stage 7: Evolution (if enabled)
            if do_evolve:
                await self._stage(stages, 6, "evolving")
                evolved = await self._evolve_top_alphas(alphas, backtest_results, scores)
                results["evolved"] = evolved
                logger.info("[Pipeline] Evolution complete")
                await self._stage_done(stages, 6)

            # Stage 8: Portfolio Optimization
            await self._stage(stages, 7, "optimizing")
            top_ids = [a.id for a in alphas[:min(10, len(alphas))]]
            if top_ids:
                portfolio = await self._optimize_portfolio(top_ids, backtest_results)
                results["portfolio"] = portfolio
                logger.info("[Pipeline] Portfolio optimization complete")
            await self._stage_done(stages, 7)

            # Mark complete
            self._pipeline_run.status = PipelineStatus.COMPLETE
            self._pipeline_run.completed_at = datetime.now(timezone.utc)
            self._pipeline_run.best_alpha_id = alphas[0].id if alphas else None

        except Exception as e:
            logger.exception("[Pipeline] Failed: %s", e)
            self._pipeline_run.status = PipelineStatus.FAILED
            self._pipeline_run.notes = str(e)
            results["error"] = str(e)

        results["run"] = self._pipeline_run.model_dump()
        results["stages"] = [s.model_dump() for s in stages]
        return results

    # ── Agent Method Stubs (delegated to real agents) ────────────

    async def _analyze_market(self, region: str, **kwargs) -> MarketState:
        """Delegate to Market Analyst Agent."""
        # In production: call market_analyst.analyze(region)
        return MarketState(
            regime=MarketRegime.SIDEWAYS,
            vix_level=kwargs.get("vix"),
            avg_turnover=kwargs.get("avg_turnover"),
            liquidity_score=0.7,
            trend_strength=0.3,
        )

    async def _generate_alphas(self, **kwargs) -> list[AlphaExpression]:
        """Delegate to Research Scientist + Alpha Generator Agents."""
        from agents.alpha_generator_v2 import AlphaGeneratorAgent
        from agents.research_scientist import ResearchScientistAgent
        from knowledge_base.enhanced_kb import EnhancedKnowledgeBase

        kb = EnhancedKnowledgeBase()
        rs = ResearchScientistAgent(knowledge_base=kb)
        gen = AlphaGeneratorAgent(knowledge_base=kb, research_scientist=rs)

        directions = None
        if kwargs.get("hypothesis"):
            market_state = kwargs.get("market_state")
            directions = rs.propose(
                market_state=market_state,
                hypothesis_hint=kwargs["hypothesis"],
            )

        alphas = gen.generate(
            hypothesis=kwargs.get("hypothesis", ""),
            region=kwargs.get("region", "USA"),
            universe=kwargs.get("universe", "USA_3000"),
            max_count=kwargs.get("max_count", 10),
            market_regime=kwargs.get("market_regime", "sideways"),
            market_state=kwargs.get("market_state"),
            research_directions=directions,
        )
        # Assign IDs so downstream stages can track each alpha
        for a in alphas:
            if not a.id:
                a.id = uuid.uuid4().hex[:8]
        return alphas

    async def _backtest_alphas(
        self, alphas: list[AlphaExpression], data_source: str = "synthetic",
        symbols: Optional[list[str]] = None, file_path: Optional[str] = None, **kwargs
    ) -> dict[str, BacktestResult]:
        """Delegate to Backtest Agent."""
        from agents.backtest_agent import BacktestAgent
        from common.models import BacktestRequest

        bt_agent = BacktestAgent()
        results = {}
        for a in alphas:
            aid = a.id or uuid.uuid4().hex[:8]
            req = BacktestRequest(
                alpha_id=aid,
                expression=a.expression,
                start_date="2020-01-01",
                end_date="2024-12-31",
                do_walk_forward=True,
                do_oos_test=True,
                do_monte_carlo=False,
                data_source=data_source,
                symbols=symbols,
                file_path=file_path,
            )
            resp = bt_agent.run(req)
            results[aid] = resp.result
        return results

    async def _critique_alphas(self, alphas: list[AlphaExpression], backtests: dict) -> dict[str, CritiqueResult]:
        """Delegate to Critic Agent."""
        from agents.critic_agent import CriticAgent

        critic = CriticAgent()
        results = {}
        for a in alphas:
            aid = a.id or uuid.uuid4().hex[:8]
            bt = backtests.get(aid)
            if bt:
                metrics_dict = bt.metrics.model_dump() if hasattr(bt, 'metrics') else bt
                train_metrics = None
                test_metrics = None
                if isinstance(metrics_dict, dict):
                    train_metrics = {"ic_ir": metrics_dict.get("train_ic_ir")}
                result = critic.review(
                    expression=a.expression,
                    metrics=metrics_dict,
                    train_metrics=train_metrics,
                )
                results[aid] = result
        return results

    async def _score_alphas(self, alphas: list[AlphaExpression], backtests: dict) -> list[AlphaQualityScore]:
        """Delegate to Scorer."""
        from scorer.scorer import AlphaScorer
        scorer = AlphaScorer()
        scores = []
        for a in alphas:
            # Use existing ID — never generate a new one here, or backtest lookup will fail
            aid = a.id
            if not aid:
                continue  # Should not happen; IDs assigned in _generate_alphas
            bt = backtests.get(aid)
            if bt:
                full_metrics = bt.metrics.model_dump() if hasattr(bt, 'metrics') else bt
                # ScoreRequest expects dict[str, float]; filter out list/dict/None
                if isinstance(full_metrics, dict):
                    flat_metrics = {k: v for k, v in full_metrics.items()
                                    if isinstance(v, (int, float))}
                else:
                    flat_metrics = {}
                from common.models import ScoreRequest
                req = ScoreRequest(alpha_id=aid, expression=a.expression, backtest_metrics=flat_metrics)
                resp = scorer.score(req)
                scores.append(resp.score)
        return scores

    async def _predict_alpha_quality(self, alphas: list[AlphaExpression], backtests: dict) -> dict:
        """Delegate to ML Predictor."""
        # In production: call ml_engine.predict_quality(alphas, backtests)
        return {}

    async def _evolve_top_alphas(self, alphas: list[AlphaExpression], backtests: dict, scores: list) -> dict:
        """Delegate to Evolution Agent."""
        # In production: call evolution_agent.evolve_top(alphas, backtests, scores)
        return {}

    async def _optimize_portfolio(self, alpha_ids: list[str], backtests: dict) -> dict:
        """Delegate to Portfolio Agent."""
        # In production: call portfolio_agent.optimize(alpha_ids, backtests)
        return {}

    # ── Messaging Bus ────────────────────────────────────────────

    def _broadcast(self, message: AgentMessage):
        """Deliver message to all receivers."""
        self._inbox.setdefault(message.receiver.value, []).append(message)
        logger.debug("[AgentBus] {} → {}: {}", message.sender.value, message.receiver.value, message.msg_type)

    def get_messages(self, role: AgentRole) -> list[AgentMessage]:
        """Retrieve messages for a specific agent role."""
        return self._inbox.get(role.value, [])

    # ── Stage Tracking ───────────────────────────────────────────

    async def _stage(self, stages: list[PipelineStage], index: int, status: str):
        """Mark a pipeline stage as started/completed."""
        stage = stages[index]
        stage.status = status
        if not stage.started_at:
            stage.started_at = datetime.now(timezone.utc)
        await asyncio.sleep(0)  # Yield to event loop

    async def _stage_done(self, stages: list[PipelineStage], index: int):
        """Mark a pipeline stage as completed (called after actual work)."""
        stage = stages[index]
        stage.completed_at = datetime.now(timezone.utc)
        if stage.started_at:
            stage.duration_seconds = (stage.completed_at - stage.started_at).total_seconds()
