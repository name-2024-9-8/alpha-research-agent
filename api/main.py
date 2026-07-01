"""
Alpha Research Agent Platform v2.0 — FastAPI Backend.
REST API for multi-agent research factory with full pipeline orchestration.
Combines legacy endpoints with new v2.0 multi-agent system.
"""

from __future__ import annotations

import json
import logging
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Any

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
    WQBSubmissionRequest,
    WQBSubmissionResponse,
    WQBQueryResponse,
)
from knowledge_base.enhanced_kb import EnhancedKnowledgeBase
from ml_engine.predictor_v2 import AlphaEmbedder, AlphaPredictor
from scorer.scorer import AlphaScorer
from system.version_control import AlphaVersionControl

# ── Services ───────────────────────────────────────────────────────

legacy_scorer = AlphaScorer()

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

# ── Store Persistence ───────────────────────────────────────────────

_STORE_PATH = Path(__file__).parent.parent / "data" / "api_stores.json"


def _serialize(obj: Any) -> Any:  # noqa: ANN401
    """Convert a Pydantic model or primitive to a JSON-serializable dict."""
    if hasattr(obj, "model_dump"):
        return obj.model_dump()
    if hasattr(obj, "dict"):  # pydantic v1 compat
        return obj.dict()
    return obj


def _deserialize_alpha(data: dict) -> AlphaExpression:
    return AlphaExpression(**{k: v for k, v in data.items() if k in AlphaExpression.model_fields})


def _deserialize_backtest(data: dict) -> BacktestResult:
    return BacktestResult(**{k: v for k, v in data.items() if k in BacktestResult.model_fields})


def _deserialize_score(data: dict) -> AlphaQualityScore:
    return AlphaQualityScore(**{k: v for k, v in data.items() if k in AlphaQualityScore.model_fields})


def _deserialize_critique(data: dict) -> CritiqueResult:
    return CritiqueResult(**{k: v for k, v in data.items() if k in CritiqueResult.model_fields})


def _deserialize_prediction(data: dict) -> MLPrediction:
    return MLPrediction(**{k: v for k, v in data.items() if k in MLPrediction.model_fields})


def persist_stores() -> bool:
    """Serialize all in-memory stores to JSON."""
    try:
        _STORE_PATH.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "alphas": {k: _serialize(v) for k, v in _alpha_store.items()},
            "backtests": {k: _serialize(v) for k, v in _backtest_store.items()},
            "scores": {k: _serialize(v) for k, v in _score_store.items()},
            "critiques": {k: _serialize(v) for k, v in _critique_store.items()},
            "predictions": {k: _serialize(v) for k, v in _prediction_store.items()},
            "saved_at": datetime.now(timezone.utc).isoformat(),
        }
        _STORE_PATH.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str))
        logger.info("API stores persisted to {}", _STORE_PATH)
        return True
    except Exception as e:
        logger.error("Failed to persist stores: {}", e)
        return False


def load_stores() -> None:
    """Load all in-memory stores from JSON file."""
    if not _STORE_PATH.exists():
        logger.info("No persisted stores found, starting fresh")
        return
    try:
        data = json.loads(_STORE_PATH.read_text())
        for k, v in data.get("alphas", {}).items():
            _alpha_store[k] = _deserialize_alpha(v)
        for k, v in data.get("backtests", {}).items():
            _backtest_store[k] = _deserialize_backtest(v)
        for k, v in data.get("scores", {}).items():
            _score_store[k] = _deserialize_score(v)
        for k, v in data.get("critiques", {}).items():
            _critique_store[k] = _deserialize_critique(v)
        for k, v in data.get("predictions", {}).items():
            _prediction_store[k] = _deserialize_prediction(v)
        logger.info("Loaded stores: {} alphas, {} backtests, {} scores, {} critiques, {} predictions",
                     len(_alpha_store), len(_backtest_store), len(_score_store),
                     len(_critique_store), len(_prediction_store))
    except Exception as e:
        logger.error("Failed to load stores: {}", e)


# ── Lifespan (startup/shutdown) ──────────────────────────────────────

from contextlib import asynccontextmanager


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load stores on startup, persist on shutdown."""
    load_stores()
    yield
    persist_stores()


app = FastAPI(
    title=settings.app_name + " v2.0",
    description="AI-Powered Alpha Research Factory — Multi-Agent System",
    version="2.0.0",
    lifespan=lifespan,
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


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
        backtest_mode=req.backtest_mode,
        wqb_universe=req.wqb_universe,
        wqb_delay=req.wqb_delay,
        wqb_neutralization=req.wqb_neutralization,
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
    persist_stores()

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
    persist_stores()
    return result


@app.post("/api/alpha/{alpha_id}/backtest/quick", response_model=BacktestResponse)
def api_quick_backtest(alpha_id: str, req: BacktestRequest):
    """Fast local backtest using OHLCV data (no WQB needed). Alias for backtest with mode=local."""
    req.backtest_mode = "local"
    req.alpha_id = alpha_id
    result = backtester.run(req)
    _backtest_store[alpha_id] = result.result
    persist_stores()
    return result


@app.post("/api/alpha/submit-wqb", response_model=WQBSubmissionResponse)
async def api_submit_to_wqb(req: WQBSubmissionRequest):
    """Submit alpha expression to WorldQuant Brain for precise backtesting."""
    from common.models import BacktestRequest
    req_bt = BacktestRequest(
        alpha_id=req.alpha_id,
        expression=req.expression,
        backtest_mode="wqb",
        wqb_universe=req.universe,
        wqb_delay=req.delay,
        wqb_neutralization=req.neutralization,
        wqb_instrument_type=req.instrument_type,
    )
    result = await backtester.submit_to_wqb(req_bt)
    return result


@app.get("/api/wqb/status/{submission_id}")
async def api_wqb_status(submission_id: str):
    """Query WQB processing status and get backtest metrics when ready."""
    result = await backtester.query_wqb_status(submission_id)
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
    persist_stores()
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

    persist_stores()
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
        id=alpha_id,  # Reuse same ID to keep version history connected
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
    _alpha_store[alpha_id] = new_alpha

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
