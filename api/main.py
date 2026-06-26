"""
Alpha Research Agent Platform v2.0 — FastAPI Backend.
REST API for multi-agent research factory with full pipeline orchestration.
Combines legacy endpoints with new v2.0 multi-agent system.
"""

from __future__ import annotations

import logging
import uuid
from datetime import datetime, timezone
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger

from agents.alpha_doctor import AlphaDoctorAgent
from agents.alpha_generator_v2 import AlphaGeneratorAgent
from agents.backtest_agent import BacktestAgent
from agents.critic_agent import CriticAgent
from agents.evolution_agent import EvolutionAgent
from agents.market_analyst import MarketAnalystAgent
from agents.orchestrator import AgentOrchestrator
from agents.portfolio_agent import PortfolioAgent
from agents.research_scientist import ResearchScientistAgent
from agents.rl_agent import RLPPOAgent
from alpha_generator.agent import AlphaGeneratorAgent as LegacyGenerator
from backtester.engine import BacktestEngine as LegacyBacktestEngine
from common.config import settings
from common.models import (
    AlphaExpression,
    AlphaQualityScore,
    AlphaStage,
    AlphaVersionLog,
    BacktestMetrics,
    BacktestRequest,
    BacktestResponse,
    BacktestResult,
    CritiqueRequest,
    CritiqueResponse,
    CritiqueResult,
    DailySeries,
    GenerateAlphaRequest,
    GenerateAlphaResponse,
    MLPrediction,
    PipelineRequest,
    PortfolioConfig,
    ScoreRequest,
    ScoreResponse,
    VersionCommitRequest,
    VersionLogResponse,
    VersionRollbackRequest,
    VersionRollbackResponse,
)
from evolution_engine.engine import EvolutionEngine as LegacyEvolutionEngine
from knowledge_base.enhanced_kb import EnhancedKnowledgeBase
from knowledge_base.rag import IMAKnowledgeBase
from ml_engine.predictor_v2 import AlphaEmbedder, AlphaPredictor
from optimizer.auto_optimizer import AutoOptimizerAgent
from optimizer.portfolio import PortfolioOptimizer
from scorer.scorer import AlphaScorer
from system.version_control import AlphaVersionControl

app = FastAPI(
    title=settings.app_name + " v2.0",
    description="AI-Powered Alpha Research Factory — Multi-Agent System",
    version="2.0.0",
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Services ───────────────────────────────────────────────────────

# Legacy services (backward compat)
legacy_generator = LegacyGenerator(
    knowledge_base=IMAKnowledgeBase(
        client_id=settings.ima_client_id,
        api_key=settings.ima_api_key,
        kb_id=settings.ima_knowledge_base_id,
    ),
)
legacy_backtester = LegacyBacktestEngine()
legacy_scorer = AlphaScorer()
legacy_evolution = LegacyEvolutionEngine()
legacy_portfolio = PortfolioOptimizer()
legacy_auto_opt = AutoOptimizerAgent()

# v2.0 agents
kb = EnhancedKnowledgeBase()
vc = AlphaVersionControl()
orchestrator = AgentOrchestrator()
market_analyst = MarketAnalystAgent()
research_scientist = ResearchScientistAgent(knowledge_base=kb)
generator = AlphaGeneratorAgent(knowledge_base=kb, research_scientist=research_scientist)
backtester = BacktestAgent()
critic = CriticAgent()
doctor = AlphaDoctorAgent()
evolution = EvolutionAgent()
portfolio = PortfolioAgent()
ml_predictor = AlphaPredictor()
rl_agent = RLPPOAgent()

# In-memory stores
_alpha_store: dict[str, AlphaExpression] = {}
_backtest_store: dict[str, BacktestResult] = {}
_score_store: dict[str, AlphaQualityScore] = {}
_critique_store: dict[str, CritiqueResult] = {}
_prediction_store: dict[str, MLPrediction] = {}


# ── Health ─────────────────────────────────────────────────────────

@app.get("/health")
def health_check():
    return {"status": "ok", "version": "2.0.0", "agents": 8}


# ── Full Pipeline ──────────────────────────────────────────────────

@app.post("/api/pipeline/run")
async def api_run_pipeline(req: PipelineRequest):
    """Execute the full research pipeline with 8 agents."""
    results = await orchestrator.run_full_pipeline(
        hypothesis=req.hypothesis,
        region=req.region.value,
        universe=req.universe.value,
        max_count=req.max_count,
        min_ic_ir=req.min_ic_ir_threshold,
        do_critic=req.do_critic,
        do_evolve=req.do_evolve,
        do_predict=req.do_predict,
        data_source=req.data_source,
        symbols=req.symbols,
        file_path=req.file_path,
    )
    return results


# ── Alpha Generation ───────────────────────────────────────────────

@app.post("/api/alpha/generate", response_model=GenerateAlphaResponse)
def api_generate_alpha(req: GenerateAlphaRequest):
    """Generate new alpha expressions using v2 multi-agent system."""
    alphas = generator.generate(
        hypothesis=req.hypothesis,
        region=req.region,
        universe=req.universe,
        max_count=req.max_count,
        exclude_expressions=req.exclude_expressions,
        knowledge_query=req.knowledge_query,
        market_regime=req.market_regime or "sideways",
    )
    for a in alphas:
        a.id = str(uuid.uuid4())[:8]
        _alpha_store[a.id] = a

    return GenerateAlphaResponse(
        alphas=alphas,
        generation_notes=f"Generated {len(alphas)} candidates.",
    )


# ── Research Directions ────────────────────────────────────────────

@app.post("/api/research/directions")
def api_research_directions(hypothesis: str = "", market_regime: str = "sideways"):
    """Get research directions from the Research Scientist Agent."""
    market_state = market_analyst.analyze()
    directions = research_scientist.propose(
        market_state=market_state,
        hypothesis_hint=hypothesis,
    )
    return {"directions": directions, "market_regime": market_state.regime.value}


# ── Backtesting ────────────────────────────────────────────────────

@app.post("/api/alpha/{alpha_id}/backtest", response_model=BacktestResponse)
def api_backtest(alpha_id: str, req: BacktestRequest):
    """Run enhanced backtest with Monte Carlo, leakage detection, regime decomposition."""
    req.alpha_id = alpha_id
    result = backtester.run(req)
    _backtest_store[alpha_id] = result.result
    return result


# ── Critique ───────────────────────────────────────────────────────

@app.post("/api/alpha/{alpha_id}/score", response_model=ScoreResponse)
def api_score_alpha(alpha_id: str, req: ScoreRequest):
    """Score alpha quality based on backtest metrics."""
    if req.alpha_id != alpha_id:
        raise HTTPException(status_code=400, detail="alpha_id mismatch")
    score = legacy_scorer.score(req)
    _score_store[alpha_id] = score.score
    if alpha_id in _alpha_store:
        _alpha_store[alpha_id].fitness = score.score.overall
    return score


@app.post("/api/alpha/{alpha_id}/critique", response_model=CritiqueResponse)
def api_critique(alpha_id: str, req: CritiqueRequest):
    """Comprehensive alpha critique: overfitting, beta exposure, leakage, turnover risk."""
    if req.alpha_id != alpha_id:
        raise HTTPException(status_code=400, detail="alpha_id mismatch")

    result = critic.review(
        expression=req.expression,
        metrics=req.backtest_metrics,
        correlations=req.correlations,
    )
    _critique_store[alpha_id] = result

    if alpha_id in _alpha_store:
        _alpha_store[alpha_id].critique = result
        if result.verdict.value == "reject":
            _alpha_store[alpha_id].stage = AlphaStage.CRITIQUE_REJECTED

    return CritiqueResponse(result=result)


# ── Diagnosis ──────────────────────────────────────────────────────

@app.post("/api/alpha/{alpha_id}/diagnose")
def api_diagnose(alpha_id: str, req: dict):
    """Deep diagnosis of alpha performance with targeted prescriptions."""
    alpha = AlphaExpression(
        id=req.get("alpha_id", alpha_id),
        expression=req.get("expression", ""),
        region="USA",
        universe="USA_3000",
    )
    metrics = BacktestMetrics(**req.get("metrics", {}))
    diagnosis = doctor.diagnose(alpha, metrics)
    if diagnosis["prescriptions"]:
        modified = doctor.prescribe(diagnosis)
        diagnosis["modified_expression"] = modified.expression
    return diagnosis


# ── ML Prediction ──────────────────────────────────────────────────

@app.post("/api/alpha/{alpha_id}/predict")
def api_predict(alpha_id: str, expression: str, backtest_metrics: dict):
    """ML-based prediction of future alpha quality and lifespan."""
    alpha = AlphaExpression(id=alpha_id, expression=expression)
    pred = ml_predictor.predict(alpha, backtest_metrics)
    _prediction_store[alpha_id] = pred
    return pred.model_dump()


# ── Alpha Embedding ────────────────────────────────────────────────

@app.post("/api/alpha/{alpha_id}/embed")
def api_embed(alpha_id: str, expression: str):
    """Generate embedding for alpha similarity search and clustering."""
    alpha = AlphaExpression(id=alpha_id, expression=expression)
    embedding = AlphaEmbedder.embed(alpha)
    return {"alpha_id": alpha_id, "embedding": embedding, "dimension": len(embedding)}


# ── Evolution ──────────────────────────────────────────────────────

@app.post("/api/alpha/evolve")
def api_evolve_alphas(request: dict):
    """Run evolutionary optimization with multi-objective fitness."""
    alphas_data = request.get("population", [])
    if not alphas_data:
        raise HTTPException(status_code=400, detail="No alphas in population")

    population = []
    for a in alphas_data:
        population.append(AlphaExpression(
            id=a.get("id", str(uuid.uuid4())[:8]),
            expression=a["expression"],
            region=a.get("region", "USA"),
            universe=a.get("universe", "USA_3000"),
        ))

    results = evolution.evolve(
        population=population,
        backtest_results={},
        scores={},
        generations=request.get("generations", 10),
    )

    tree_data = None
    if results.get("tree"):
        tree = results["tree"]
        tree_data = {
            "root_nodes": tree.root_nodes,
            "nodes": {k: v.model_dump() for k, v in tree.nodes.items()},
            "best_lineage": tree.best_lineage,
        }

    return {
        "best_alpha": results["best_alpha"].model_dump(),
        "generation_history": results["generation_history"][-10:],
        "mutations_applied": results["mutations_applied"],
        "crossovers_applied": results["crossovers_applied"],
        "tree": tree_data,
    }


# ── Portfolio ──────────────────────────────────────────────────────

@app.post("/api/portfolio/optimize")
def api_optimize_portfolio(request: dict):
    """Optimize multi-alpha portfolio with risk controls."""
    alpha_ids = request.get("alphas", [])
    if not alpha_ids:
        raise HTTPException(status_code=400, detail="No alphas provided")

    backtest_metrics = {}
    for aid in alpha_ids:
        bt = _backtest_store.get(aid)
        if bt:
            backtest_metrics[aid] = bt.metrics

    config = PortfolioConfig(
        alphas=alpha_ids,
        weights=[],
        max_single_alpha_weight=request.get("max_weight", 0.25),
        long_short=request.get("long_short", True),
        beta_neutral=request.get("beta_neutral", True),
        industry_neutral=request.get("industry_neutral", False),
        method=request.get("method", "markowitz"),
    )
    return portfolio.optimize(alpha_ids, backtest_metrics, config)


# ── RL Training ────────────────────────────────────────────────────

@app.post("/api/rl/train")
def api_rl_train(alpha_ids: list[str] = [], episodes: int = 100):
    """Train RL agent for dynamic alpha portfolio management."""
    alpha_metrics = []
    for aid in alpha_ids[:rl_agent.n_alphas]:
        bt = _backtest_store.get(aid)
        if bt:
            alpha_metrics.append(bt.metrics.model_dump())
        else:
            alpha_metrics.append({"sharpe": 0, "ic_ir": 0, "turnover": 0.3})

    rl_agent.n_alphas = max(len(alpha_metrics), 1)
    result = rl_agent.train(n_episodes=episodes, alpha_metrics=alpha_metrics)
    return result


# ── Version Control ────────────────────────────────────────────────

@app.post("/api/alpha/{alpha_id}/version/commit")
def api_version_commit(alpha_id: str, req: VersionCommitRequest):
    """Commit a new version of an alpha expression."""
    alpha = _alpha_store.get(alpha_id)
    if not alpha:
        raise HTTPException(status_code=404, detail=f"Alpha {alpha_id} not found")

    old_bt = _backtest_store.get(alpha_id)
    old_metrics = old_bt.metrics.model_dump() if old_bt else None

    version = vc.commit(
        alpha=alpha,
        new_expression=req.new_expression,
        action="mutate",
        reason=req.reason,
        market_regime=req.market_regime,
        old_metrics=old_metrics,
    )

    new_alpha = AlphaExpression(
        id=str(uuid.uuid4())[:8],
        expression=req.new_expression,
        region=alpha.region,
        universe=alpha.universe,
        parent_id=alpha_id,
        version=version.version,
        hypothesis=f"Derived from {alpha_id} v{version.parent_version}: {req.reason}",
        source="version_commit",
        generation_trace=alpha.generation_trace + [{"version": version.version, "action": req.reason}],
    )
    new_alpha.dna = alpha.dna
    _alpha_store[new_alpha.id] = new_alpha

    log = vc.get_log(alpha_id)
    return {"log": [v.model_dump() for v in log.versions] if log else []}


@app.get("/api/alpha/{alpha_id}/versions")
def api_get_versions(alpha_id: str):
    """Get version history for an alpha."""
    log = vc.get_log(alpha_id)
    if not log:
        raise HTTPException(status_code=404, detail=f"No version history for {alpha_id}")
    return {"alpha_id": alpha_id, "versions": [v.model_dump() for v in log.versions]}


@app.post("/api/alpha/{alpha_id}/version/rollback")
def api_version_rollback(alpha_id: str, req: VersionRollbackRequest):
    """Rollback an alpha to a previous version."""
    version = vc.rollback(alpha_id, req.target_version)
    if not version:
        raise HTTPException(status_code=404, detail=f"Cannot rollback to v{req.target_version}")
    return {
        "success": True,
        "rolled_back_to": version.version,
        "new_expression": version.expression,
        "new_version": version.version + 1,
    }


# ── Listing & Stats ────────────────────────────────────────────────

@app.get("/api/alphas")
def list_alphas(
    region: Optional[str] = None,
    stage: Optional[str] = None,
    source: Optional[str] = None,
    limit: int = 50,
    offset: int = 0,
):
    """List stored alphas with optional filtering."""
    alphas = list(_alpha_store.values())
    if region:
        alphas = [a for a in alphas if a.region.value == region]
    if stage:
        alphas = [a for a in alphas if a.stage.value == stage]
    if source:
        alphas = [a for a in alphas if a.source == source]
    return {
        "total": len(alphas),
        "alphas": [a.model_dump() for a in alphas[offset:offset + limit]],
    }


@app.get("/api/alphas/{alpha_id}")
def get_alpha(alpha_id: str):
    """Get a specific alpha with all metadata."""
    alpha = _alpha_store.get(alpha_id)
    if not alpha:
        raise HTTPException(status_code=404, detail=f"Alpha {alpha_id} not found")

    result = alpha.model_dump()
    bt = _backtest_store.get(alpha_id)
    if bt:
        result["backtest"] = bt.model_dump()
    score = _score_store.get(alpha_id)
    if score:
        result["score"] = score.model_dump()
    critique = _critique_store.get(alpha_id)
    if critique:
        result["critique"] = critique.model_dump()
    pred = _prediction_store.get(alpha_id)
    if pred:
        result["prediction"] = pred.model_dump()

    return result


@app.get("/api/stats/dashboard")
def stats_dashboard():
    """Overview statistics."""
    alphas = list(_alpha_store.values())
    backtests = list(_backtest_store.values())

    stages = {}
    for a in alphas:
        stages[a.stage.value] = stages.get(a.stage.value, 0) + 1

    top = sorted(alphas, key=lambda a: a.fitness or 0, reverse=True)[:10]

    return {
        "total_alphas_generated": len(alphas),
        "total_backtests_run": len(backtests),
        "alphas_by_stage": stages,
        "top_alphas": [a.model_dump() for a in top],
        "version_control": {"tracked_alphas": len(vc._logs)},
        "knowledge_base": kb.get_memory_stats(),
    }


# ── Knowledge Search ───────────────────────────────────────────────

@app.get("/api/knowledge/search")
def api_search_knowledge(query: str, limit: int = 10):
    """Search knowledge base."""
    docs = kb.search(query, limit=limit)
    return {"query": query, "results": [d.model_dump() for d in docs]}


@app.get("/api/knowledge/patterns")
def api_get_patterns(regime: Optional[str] = None):
    """Get learned patterns from alpha memory."""
    patterns = kb.get_learned_patterns(regime)
    stats = kb.get_memory_stats()
    return {"patterns": patterns, "stats": stats}


# ── Version Listing ────────────────────────────────────────────────

@app.get("/api/versions/list")
def api_list_versions():
    """List all alpha version histories."""
    return {"versions": vc.list_all()}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "api.main:app",
        host=settings.api_host,
        port=settings.api_port or 8888,
        reload=settings.debug,
        workers=settings.api_workers,
    )
