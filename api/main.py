"""
Alpha Research Agent Platform — FastAPI Backend.
REST API for alpha generation, backtesting, scoring, evolution, portfolio optimization.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Optional

from fastapi import FastAPI, HTTPException
from loguru import logger

from alpha_generator.agent import AlphaGeneratorAgent
from backtester.engine import BacktestEngine
from common.config import settings
from common.models import (
    AlphaExpression,
    AlphaQualityScore,
    BacktestMetrics,
    BacktestRequest,
    BacktestResponse,
    DiagnoseRequest,
    DiagnoseResponse,
    GenerateAlphaRequest,
    GenerateAlphaResponse,
    ScoreRequest,
    ScoreResponse,
)
from evolution_engine.engine import EvolutionEngine
from knowledge_base.rag import IMAKnowledgeBase
from optimizer.auto_optimizer import AutoOptimizerAgent
from optimizer.portfolio import PortfolioOptimizer
from scorer.scorer import AlphaScorer

app = FastAPI(
    title=settings.app_name,
    description="AI-powered Alpha Research Platform — Multi-Agent System",
    version="0.2.0",
)

# ── Services ───────────────────────────────────────────────────────

generator = AlphaGeneratorAgent(
    knowledge_base=IMAKnowledgeBase(
        client_id=settings.ima_client_id,
        api_key=settings.ima_api_key,
        kb_id=settings.ima_knowledge_base_id,
    ),
)
backtester = BacktestEngine()
scorer = AlphaScorer()
evolution = EvolutionEngine()
portfolio_optimizer = PortfolioOptimizer()
auto_optimizer = AutoOptimizerAgent()

# In-memory storage (production: PostgreSQL)
_alpha_store: dict[str, AlphaExpression] = {}
_backtest_store: dict[str, BacktestResponse] = {}


# ── Health ─────────────────────────────────────────────────────────

@app.get("/health")
def health_check():
    return {"status": "ok", "version": "0.2.0"}


# ── Alpha Generation ───────────────────────────────────────────────

@app.post("/api/alpha/generate", response_model=GenerateAlphaResponse)
def api_generate_alpha(req: GenerateAlphaRequest):
    """Generate new alpha expressions using knowledge-driven agent."""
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


# ── Backtesting ────────────────────────────────────────────────────

@app.post("/api/alpha/{alpha_id}/backtest", response_model=BacktestResponse)
def api_backtest(alpha_id: str, req: BacktestRequest):
    """Run backtest on a specific alpha expression."""
    req.alpha_id = alpha_id
    result = backtester.run(req)
    _backtest_store[alpha_id] = result
    return result


# ── Scoring ────────────────────────────────────────────────────────

@app.post("/api/alpha/{alpha_id}/score", response_model=ScoreResponse)
def api_score_alpha(alpha_id: str, req: ScoreRequest):
    """Score alpha quality based on backtest metrics."""
    if req.alpha_id != alpha_id:
        raise HTTPException(status_code=400, detail="alpha_id mismatch")
    return scorer.score(req)


# ── Auto-Optimization ──────────────────────────────────────────────

@app.post("/api/alpha/{alpha_id}/diagnose", response_model=DiagnoseResponse)
def api_diagnose(alpha_id: str, req: DiagnoseRequest):
    """Diagnose why an alpha underperforms and propose fixes."""
    alpha = AlphaExpression(
        id=req.alpha_id, expression=req.expression,
        region="USA", universe="USA_3000",
    )
    metrics = BacktestMetrics(**req.metrics)
    diagnosis = auto_optimizer.diagnose(alpha, metrics)
    if diagnosis["suggestions"]:
        modified = auto_optimizer.propose_modification(diagnosis)
        diagnosis["modified_expression"] = modified.expression
    return DiagnoseResponse(**diagnosis)


# ── Evolution ──────────────────────────────────────────────────────

@app.post("/api/alpha/evolve")
def api_evolve_alphas(request: dict):
    """Run evolutionary optimization on a population of alphas."""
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

    return {
        "best_alpha": results["best_alpha"].model_dump(),
        "generation_history": results["generation_history"][-5:],
        "mutations_applied": results["mutations_applied"],
        "crossovers_applied": results["crossovers_applied"],
    }


# ── Portfolio ──────────────────────────────────────────────────────

@app.post("/api/portfolio/optimize")
def api_optimize_portfolio(request: dict):
    """Optimize multi-alpha portfolio weights."""
    alphas = request.get("alphas", [])
    if not alphas:
        raise HTTPException(status_code=400, detail="No alphas provided")

    config = PortfolioConfig(
        alphas=alphas,
        weights=[],
        max_single_alpha_weight=request.get("max_weight", 0.25),
        long_short=request.get("long_short", True),
    )
    return portfolio_optimizer.optimize(config).model_dump()


# ── Listing ────────────────────────────────────────────────────────

@app.get("/api/alphas")
def list_alphas(
    region: Optional[str] = None,
    stage: Optional[str] = None,
    limit: int = 50,
    offset: int = 0,
):
    """List stored alphas with optional filtering."""
    alphas = list(_alpha_store.values())
    if region:
        alphas = [a for a in alphas if a.region.value == region]
    if stage:
        alphas = [a for a in alphas if a.stage.value == stage]
    return {
        "total": len(alphas),
        "alphas": [a.model_dump() for a in alphas[offset:offset + limit]],
    }


# ── Knowledge Search ───────────────────────────────────────────────

@app.get("/api/knowledge/search")
def api_search_knowledge(query: str, limit: int = 10):
    """Search IMA knowledge base for alpha research materials."""
    kb = IMAKnowledgeBase(
        client_id=settings.ima_client_id,
        api_key=settings.ima_api_key,
        kb_id=settings.ima_knowledge_base_id,
    )
    docs = kb.search(query, limit=limit)
    return {"query": query, "results": [d.model_dump() for d in docs]}


# ── Stats Dashboard ────────────────────────────────────────────────

@app.get("/api/stats/dashboard")
def stats_dashboard():
    """Overview statistics."""
    return {
        "total_alphas_generated": len(_alpha_store),
        "total_backtests_run": len(_backtest_store),
        "alphas_by_stage": {},
        "top_alphas": [],
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "api.main:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=settings.debug,
        workers=settings.api_workers,
    )
