"""
Core domain models for the Alpha Research Agent Platform.
Defines all domain types: AlphaExpression, BacktestResult, Scoring, MarketState,
Evolution, Portfolio, API request/response schemas, and pipeline orchestration.
"""

from __future__ import annotations

import hashlib
import re
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field, field_validator, model_validator


# ── Enums ──────────────────────────────────────────────────────────

class Region(str, Enum):
    USA = "USA"
    China = "China"
    Japan = "Japan"
    Korea = "Korea"
    India = "India"
    Global = "Global"


class Universe(str, Enum):
    USA_3000 = "USA_3000"
    USA_1000 = "USA_1000"
    USA_500 = "USA_500"
    CHINA_5000 = "CHINA_5000"
    CHINA_TOP500 = "CHINA_TOP500"
    JAPAN_1500 = "JAPAN_1500"


class Delay(int, Enum):
    D0 = 0
    D1 = 1
    D2 = 2


class Neutralization(str, Enum):
    NONE = "none"
    GLOBAL = "global"
    INDUSTRY = "industry"
    QUANTILE = "quantile"


class AlphaStage(str, Enum):
    IDEA = "idea"
    TESTING = "testing"
    QUALIFIED = "qualified"
    OPTIMIZING = "optimizing"
    SUBMITTED = "submitted"
    APPROVED = "approved"
    ARCHIVED = "archived"


class SubmissionStatus(str, Enum):
    PENDING = "pending"
    DISPATCHING = "dispatching"
    SUBMITTED = "submitted"
    RUNNING = "running"
    SUBMIT_RETRY = "submit_retry"
    SUBMIT_FAILED = "submit_failed"
    STOPPED = "stopped"


class MarketRegime(str, Enum):
    BULL = "bull"
    BEAR = "bear"
    SIDEWAYS = "sideways"
    HIGH_VOL = "high_vol"
    TRANSITION = "transition"


class OperatorCategory(str, Enum):
    TIME_SERIES = "time-series"
    CROSS_SECTIONAL = "cross-sectional"
    GROUP = "group"
    MATH = "math"
    COMBINING = "combining"


# ── Operator Definition ────────────────────────────────────────────

class OperatorDef(BaseModel):
    name: str
    signature: str
    description: str
    category: OperatorCategory
    examples: list[str] = []


# ── Alpha Expression ───────────────────────────────────────────────

class AlphaExpression(BaseModel):
    id: Optional[str] = None
    expression: str
    region: Region
    universe: Universe
    delay: Delay = Delay.D0
    neutralization: Neutralization = Neutralization.GLOBAL
    stage: AlphaStage = AlphaStage.IDEA
    fitness: Optional[float] = None
    os_fitness: Optional[float] = None
    author: str = "AlphaGeneratorAgent"
    tags: list[str] = []
    hypothesis: str = ""
    logic_explanation: str = ""
    self_correlation: Optional[float] = None
    peer_correlation: Optional[float] = None
    date_created: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    date_modified: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    date_submitted: Optional[str] = None
    is_fitness: bool = False
    os_metric: Optional[str] = None
    train_metric: Optional[str] = None
    test_metric: Optional[str] = None
    # Extended metadata
    source: str = "agent"  # "agent" | "evolution" | "manual" | "rl"
    generation_trace: list[dict] = []  # trace of evolution steps

    @field_validator("expression")
    @classmethod
    def validate_expression(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("Expression cannot be empty")
        if v.count("(") != v.count(")"):
            raise ValueError(f"Unbalanced parentheses in expression: {v}")
        return v

    @property
    def expression_hash(self) -> str:
        return hashlib.sha256(self.expression.encode()).hexdigest()[:16]

    @model_validator(mode="after")
    def set_modified(self) -> "AlphaExpression":
        self.date_modified = datetime.now(timezone.utc)
        return self


# ── Backtest Models ────────────────────────────────────────────────

class DailySeries(BaseModel):
    dates: list[str]
    values: list[float]


class BacktestMetrics(BaseModel):
    ic_mean: float = 0.0
    ic_std: float = 0.0
    ic_ir: float = 0.0
    rank_ic_mean: float = 0.0
    rank_ic_ir: float = 0.0
    sharpe: float = 0.0
    fitness: float = 0.0
    os_fitness: float = 0.0
    turnover: float = 0.0
    drawdown: float = 0.0
    returns: float = 0.0
    volatility: float = 0.0
    max_consecutive_losses: int = 0
    win_rate: float = 0.0
    train_ic_ir: Optional[float] = None
    test_ic_ir: Optional[float] = None
    walk_forward_scores: Optional[list[float]] = None
    # Additional diagnostics
    annualized_return: float = 0.0
    calmar_ratio: float = 0.0
    sortino_ratio: float = 0.0
    max_drawdown_duration: int = 0  # days

    @property
    def is_high_turnover(self) -> bool:
        return self.turnover > 0.3

    @property
    def is_overfit(self) -> bool:
        if self.train_ic_ir is not None and self.test_ic_ir is not None:
            return self.test_ic_ir > 0 and self.train_ic_ir > self.test_ic_ir * 2.0
        return False

    @property
    def is_low_quality(self) -> bool:
        return abs(self.ic_ir) < 0.03 and abs(self.sharpe) < 0.5


class BacktestResult(BaseModel):
    alpha_id: str
    expression: str
    metrics: BacktestMetrics
    ic_series: Optional[DailySeries] = None
    returns_series: Optional[DailySeries] = None
    factor_returns_series: Optional[DailySeries] = None
    run_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    data_frequency: str = "daily"
    start_date: str = ""
    end_date: str = ""
    notes: str = ""
    commission: float = 0.001
    slippage: float = 0.001


# ── Scoring Models ─────────────────────────────────────────────────

class AlphaQualityScore(BaseModel):
    alpha_id: str
    overall: float = 0.0
    ic_stability: float = 0.0
    sharpe: float = 0.0
    low_correlation: float = 0.0
    turnover: float = 0.0
    robustness: float = 0.0
    weights: dict[str, float] = Field(default={
        "ic_stability": 0.30,
        "sharpe": 0.20,
        "low_correlation": 0.20,
        "turnover": 0.15,
        "robustness": 0.15,
    })
    grade: str = "C"
    feedback: list[str] = []

    @model_validator(mode="after")
    def compute_grade(self) -> "AlphaQualityScore":
        self.overall = sum(
            self.weights[k] * self.__dict__[k] for k in self.weights
        )
        if self.overall >= 85:
            self.grade = "A"
        elif self.overall >= 70:
            self.grade = "B"
        elif self.overall >= 55:
            self.grade = "C"
        else:
            self.grade = "D"
        return self


# ── Market State ───────────────────────────────────────────────────

class MarketState(BaseModel):
    regime: MarketRegime = MarketRegime.SIDEWAYS
    vix_level: Optional[float] = None
    avg_turnover: Optional[float] = None
    sector_momentum: dict[str, float] = Field(default_factory=dict)
    liquidity_score: Optional[float] = None
    trend_strength: Optional[float] = None
    detected_anomalies: list[str] = []
    computed_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


# ── Knowledge Retrieval ────────────────────────────────────────────

class KnowledgeDoc(BaseModel):
    doc_id: str
    title: str
    content: str
    similarity: float
    category: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)


class RAGContext(BaseModel):
    query: str
    docs: list[KnowledgeDoc] = []
    market_state: Optional[MarketState] = None
    prompt_hint: str = ""


# ── Agent Communication ────────────────────────────────────────────

class AgentMessage(BaseModel):
    sender: str
    receiver: str
    msg_type: str
    payload: dict[str, Any]
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


# ── Evolution Models ───────────────────────────────────────────────

class MutationOp(BaseModel):
    op_type: str
    description: str
    old_expression: str
    new_expression: str


class CrossoverOp(BaseModel):
    parent_a: str
    parent_b: str
    child: str
    crossover_point: str


class GenerationRecord(BaseModel):
    generation: int
    best_fitness: float
    best_alpha: str
    avg_fitness: float
    diversity: float  # unique expressions / pop_size


# ── Portfolio Models ───────────────────────────────────────────────

class AlphaWeight(BaseModel):
    alpha_id: str
    weight: float = 0.0
    method: str = ""


class PortfolioConfig(BaseModel):
    alphas: list[str]
    weights: list[AlphaWeight] = []
    rebalance_freq: str = "daily"
    long_short: bool = True
    max_single_alpha_weight: float = 0.15
    target_sharpe: Optional[float] = None
    min_ic_ir: float = 0.03
    max_correlation: float = 0.5


class PortfolioResponse(BaseModel):
    allocation: dict[str, float]
    expected_sharpe: float
    expected_returns: dict[str, float]
    cov_matrix_diag: list[float]
    method: str
    diversification_ratio: float = 0.0
    risk_contributions: dict[str, float] = {}


# ── Pipeline Orchestration ─────────────────────────────────────────

class PipelineStatus(str, Enum):
    PENDING = "pending"
    GENERATING = "generating"
    BACKTESTING = "backtesting"
    SCORING = "scoring"
    EVOLVING = "evolving"
    OPTIMIZING = "optimizing"
    COMPLETE = "complete"
    FAILED = "failed"


class PipelineRun(BaseModel):
    id: str = Field(default_factory=lambda: f"run_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}")
    status: PipelineStatus = PipelineStatus.PENDING
    started_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    completed_at: Optional[datetime] = None
    alphas_generated: int = 0
    alphas_backtested: int = 0
    alphas_scored: int = 0
    best_alpha_id: Optional[str] = None
    notes: str = ""


# ── API Request/Response Schemas ───────────────────────────────────

class GenerateAlphaRequest(BaseModel):
    region: Region = Region.USA
    universe: Universe = Universe.USA_3000
    hypothesis: str = ""
    max_count: int = 10
    exclude_expressions: list[str] = []
    knowledge_query: str = ""
    market_regime: Optional[str] = None


class GenerateAlphaResponse(BaseModel):
    alphas: list[AlphaExpression]
    rag_context: Optional[RAGContext] = None
    generation_notes: str = ""


class BacktestRequest(BaseModel):
    alpha_id: str
    expression: str
    start_date: str = "2015-01-01"
    end_date: str = "2024-12-31"
    frequency: str = "daily"
    commission: float = 0.001
    slippage: float = 0.001
    do_walk_forward: bool = True
    do_oos_test: bool = True


class BacktestResponse(BaseModel):
    result: BacktestResult
    warnings: list[str] = []


class ScoreRequest(BaseModel):
    alpha_id: str
    expression: str
    backtest_metrics: dict[str, float]
    correlations: dict[str, float] = {}


class ScoreResponse(BaseModel):
    score: AlphaQualityScore


class SubmitRequest(BaseModel):
    alpha_id: str
    region: Region
    universe: Universe
    delay: Delay = Delay.D0
    neutralization: Neutralization = Neutralization.GLOBAL


class SubmitResponse(BaseModel):
    success: bool
    message: str
    submission_id: Optional[str] = None


class EvolutionRequest(BaseModel):
    population: list[str]
    generations: int = 20
    pop_size: int = 50
    mutation_rate: float = 0.3
    crossover_rate: float = 0.4


class EvolutionResponse(BaseModel):
    best_alpha: AlphaExpression
    generation_history: list[dict[str, Any]]
    mutations_applied: int
    crossovers_applied: int


class DiagnoseRequest(BaseModel):
    alpha_id: str
    expression: str
    metrics: dict[str, float]


class DiagnoseResponse(BaseModel):
    issues: list[str]
    suggestions: list[str]
    priority: str  # critical | high | medium | low
    modified_expression: Optional[str] = None


class PipelineRequest(BaseModel):
    """Trigger a full pipeline: generate -> backtest -> score -> rank."""
    region: Region = Region.USA
    universe: Universe = Universe.USA_3000
    hypothesis: str = ""
    max_count: int = 20
    min_ic_ir_threshold: float = 0.03


class PipelineResponse(BaseModel):
    run: PipelineRun
    top_alphas: list[AlphaExpression]
    top_scores: list[AlphaQualityScore]
