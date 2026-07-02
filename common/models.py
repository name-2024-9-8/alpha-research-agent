"""
Core domain models for the Alpha Research Agent Platform v2.0.
Defines all domain types: AlphaDNA, AgentMessages, EvolutionTree, DataLeakage,
AlphaVersion, ML prediction scores, RL state/action, portfolio constraints, critic review.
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
    CRITIQUE_REJECTED = "critique_rejected"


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


class AgentRole(str, Enum):
    MARKET_ANALYST = "market_analyst"
    RESEARCH_SCIENTIST = "research_scientist"
    ALPHA_GENERATOR = "alpha_generator"
    BACKTEST_AGENT = "backtest_agent"
    CRITIC = "critic"
    ALPHA_DOCTOR = "alpha_doctor"
    EVOLUTION = "evolution"
    PORTFOLIO = "portfolio"
    ORCHESTRATOR = "orchestrator"


class CritiqueVerdict(str, Enum):
    APPROVE = "approve"
    CONDITIONAL_APPROVE = "conditional_approve"
    REJECT = "reject"
    REVISE = "revise"


class DataLeakageType(str, Enum):
    LOOK_AHEAD = "look_ahead"
    SURVIVORSHIP_BIAS = "survivorship_bias"
    MISALIGNED_TIMING = "misaligned_timing"
    SAMPLE_LEAKAGE = "sample_leakage"
    ADVERSARIAL = "adversarial"
    NONE = "none"


class VersionAction(str, Enum):
    CREATE = "create"
    MUTATE = "mutate"
    CROSSOVER = "crossover"
    ROLLBACK = "rollback"
    ARCHIVE = "archive"


class PortfolioMethod(str, Enum):
    MARKOWITZ = "markowitz"
    RISK_PARITY = "risk_parity"
    BLACK_LITTERMAN = "black_litterman"
    IC_WEIGHTED = "ic_weighted"
    EQUAL_RISK = "equal_risk"


# ── Operator Definition ────────────────────────────────────────────

class OperatorDef(BaseModel):
    name: str
    signature: str
    description: str
    category: OperatorCategory
    examples: list[str] = []


# ── AlphaDNA ───────────────────────────────────────────────────────

class AlphaDNA(BaseModel):
    """Alpha DNA — the genetic blueprint of an alpha expression."""
    factor_type: str = ""                    # momentum / reversal / volatility / volume / combo
    data_source: str = ""                    # price / volume / fundamental / alternative
    logic: str = ""                          # financial rationale in natural language
    time_window: int = 20                    # primary lookback window
    risk_exposure: dict[str, float] = Field(default_factory=dict)  # beta/industry/marketcap exposure
    generation_method: str = "agent"         # agent / evolution / manual / rl / crossover
    operator_chain: list[str] = []           # ordered list of operators used
    complexity_score: float = 0.0            # nesting + operator count
    feature_set: list[str] = []              # features referenced (close, volume, etc.)
    regime_suitability: list[str] = []       # which market regimes this alpha works in
    lifecycle_stage: str = "new"             # new / testing / mature / declining / dead
    embed_vector: Optional[list[float]] = None  # ML embedding for clustering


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

    # New v2.0 fields
    dna: Optional[AlphaDNA] = None
    version: int = 1
    parent_id: Optional[str] = None  # lineage tracking
    critique: Optional[CritiqueResult] = None
    ml_prediction: Optional[MLPrediction] = None
    rl_state: Optional[dict] = None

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

    def to_dna(self) -> AlphaDNA:
        """Derive AlphaDNA from expression metadata."""
        from common.utils import estimate_complexity, classify_alpha_category
        cx = estimate_complexity(self.expression)
        return AlphaDNA(
            factor_type=classify_alpha_category(self.expression),
            data_source=self._infer_data_source(),
            logic=self.logic_explanation or self.hypothesis,
            time_window=self._extract_window(),
            generation_method=self.source,
            operator_chain=cx.get("operators", []),
            complexity_score=cx.get("total_complexity", 0),
            feature_set=cx.get("features_used", []),
            regime_suitability=self._infer_regimes(),
        )

    def _infer_data_source(self) -> str:
        expr = self.expression.lower()
        if "volume" in expr or "turnover" in expr:
            return "volume"
        if "fundamental" in expr or "eps" in expr or "revenue" in expr:
            return "fundamental"
        return "price"

    def _extract_window(self) -> int:
        matches = re.findall(r'\b(\d{1,3})\b', self.expression)
        windows = [int(m) for m in matches if int(m) >= 3 and int(m) <= 252]
        return max(windows) if windows else 20

    def _infer_regimes(self) -> list[str]:
        cats = self.dna.factor_type if self.dna else ""
        regime_map = {
            "momentum": ["bull", "transition"],
            "reversal": ["bear", "sideways", "high_vol"],
            "volatility": ["high_vol", "bear"],
            "volume": ["bull", "bear", "sideways"],
            "combo": ["bull", "bear", "sideways", "high_vol", "transition"],
        }
        return regime_map.get(cats, ["bull", "bear", "sideways"])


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

    # Monte Carlo
    mc_p_value: Optional[float] = None
    mc_confidence: Optional[float] = None

    # Regime-aware
    regime_ic: dict[str, float] = Field(default_factory=dict)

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
    leakage_detected: Optional[DataLeakageReport] = None
    monte_carlo_results: Optional[dict] = None


class DataLeakageReport(BaseModel):
    type: DataLeakageType = DataLeakageType.NONE
    severity: str = "none"  # none / low / medium / high / critical
    description: str = ""
    affected_dates: list[str] = []
    recommendation: str = ""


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


# ── Critique System ────────────────────────────────────────────────

class CritiqueDimension(BaseModel):
    dimension: str           # overfitting / beta_exposure / industry_bias / data_leakage / turnover_risk
    score: float             # 0-100
    verdict: str             # pass / warning / fail
    detail: str = ""


class CritiqueResult(BaseModel):
    verdict: CritiqueVerdict = CritiqueVerdict.REVISE
    overall_score: float = 0.0
    dimensions: list[CritiqueDimension] = []
    summary: str = ""
    critique_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


# ── ML Prediction ──────────────────────────────────────────────────

class MLPrediction(BaseModel):
    predicted_ic_ir: float = 0.0
    predicted_sharpe: float = 0.0
    predicted_lifespan_days: int = 0
    success_probability: float = 0.0
    model_version: str = "v1"
    predicted_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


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
    # New v2.0 fields
    vol_history_20d: Optional[float] = None
    market_breadth: Optional[float] = None       # % of stocks above MA20
    advance_decline_ratio: Optional[float] = None
    sector_rotation_signal: Optional[float] = None  # -1 to 1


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


# ── Alpha Memory (Learning from past) ──────────────────────────────

class AlphaMemoryEntry(BaseModel):
    """Records what alphas worked, failed, and why — for continual learning."""
    memory_id: str
    alpha_expression: str
    outcome: str  # success / failure / mixed / unknown
    ic_ir_peak: float = 0.0
    ic_ir_current: float = 0.0
    lifespan_days: int = 0
    failure_reasons: list[str] = []
    success_factors: list[str] = []
    applicable_regimes: list[str] = []
    learned_patterns: list[str] = []
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


# ── Agent Communication ────────────────────────────────────────────

class AgentMessage(BaseModel):
    sender: AgentRole
    receiver: AgentRole
    msg_type: str
    payload: dict[str, Any]
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    reply_to: Optional[str] = None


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


class EvolutionTreeNode(BaseModel):
    """Node in the Alpha Evolution Tree."""
    node_id: str
    expression: str
    fitness: float
    generation: int
    parents: list[str] = []
    children: list[str] = []
    mutation_history: list[dict] = []
    is_best: bool = False
    is_alive: bool = True


class EvolutionTree(BaseModel):
    root_nodes: list[str] = []
    nodes: dict[str, EvolutionTreeNode] = Field(default_factory=dict)
    best_lineage: list[str] = []
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


# ── Alpha Version Control ──────────────────────────────────────────

class AlphaVersion(BaseModel):
    """Git-like version for an alpha."""
    version: int
    alpha_id: str
    expression: str
    action: VersionAction
    parent_version: Optional[int] = None
    reason: str = ""
    performance_delta: dict[str, float] = Field(default_factory=dict)  # ic_ir_change, sharpe_change
    market_regime_at_creation: str = ""
    committed_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    committed_by: str = "agent"


class AlphaVersionLog(BaseModel):
    alpha_id: str
    versions: list[AlphaVersion] = []

    def get_branch(self, root_version: int = 1) -> list[AlphaVersion]:
        """Get the version chain starting from a root."""
        chain = [v for v in self.versions if v.version == root_version]
        current = chain[0] if chain else None
        result = [current] if current else []
        while current:
            children = [v for v in self.versions if v.parent_version == current.version]
            current = children[0] if children else None
            if current:
                result.append(current)
        return result


# ── RL Models ──────────────────────────────────────────────────────

class RLState(BaseModel):
    """State space for the RL agent."""
    market_regime: str = "sideways"
    portfolio_sharpe: float = 0.0
    portfolio_ic_ir: float = 0.0
    portfolio_drawdown: float = 0.0
    alpha_sharpes: list[float] = []
    alpha_ic_irs: list[float] = []
    alpha_turnovers: list[float] = []
    vol_regime: float = 1.0  # realized vol / historical vol
    trend_signal: float = 0.0


class RLAction(BaseModel):
    """Action space: weight adjustments for each alpha."""
    weight_changes: list[float] = []  # delta weights per alpha
    rebalance: bool = False


class RLReward(BaseModel):
    incremental_sharpe: float = 0.0
    incremental_ic_ir: float = 0.0
    penalty: float = 0.0
    total_reward: float = 0.0
    step: int = 0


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
    # Risk constraints
    beta_neutral: bool = True
    industry_neutral: bool = False
    market_cap_neutral: bool = False
    max_sector_exposure: float = 0.30

    method: PortfolioMethod = PortfolioMethod.MARKOWITZ


class PortfolioResponse(BaseModel):
    allocation: dict[str, float]
    expected_sharpe: float
    expected_returns: dict[str, float]
    cov_matrix_diag: list[float]
    method: str
    diversification_ratio: float = 0.0
    risk_contributions: dict[str, float] = {}
    risk_budget: dict[str, float] = {}
    sector_exposure: dict[str, float] = Field(default_factory=dict)
    beta_exposure: float = 0.0


# ── Pipeline Orchestration ─────────────────────────────────────────

class PipelineStatus(str, Enum):
    PENDING = "pending"
    ANALYZING = "analyzing"
    GENERATING = "generating"
    BACKTESTING = "backtesting"
    CRITIQUING = "critiquing"
    SCORING = "scoring"
    EVOLVING = "evolving"
    PREDICTING = "predicting"
    OPTIMIZING = "optimizing"
    COMPLETE = "complete"
    FAILED = "failed"


class PipelineStage(BaseModel):
    name: str
    status: str = "pending"
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    duration_seconds: Optional[float] = None
    details: dict[str, Any] = Field(default_factory=dict)


class PipelineRun(BaseModel):
    id: str = Field(default_factory=lambda: f"run_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}")
    status: PipelineStatus = PipelineStatus.PENDING
    started_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    completed_at: Optional[datetime] = None
    alphas_generated: int = 0
    alphas_backtested: int = 0
    alphas_scored: int = 0
    alphas_approved: int = 0
    best_alpha_id: Optional[str] = None
    notes: str = ""
    stages: list[PipelineStage] = []
    agent_messages: list[dict] = []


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
    do_monte_carlo: bool = False
    monte_carlo_simulations: int = 1000
    data_source: str = "synthetic"  # synthetic | csv | parquet | akshare | tushare
    symbols: Optional[list[str]] = None  # for akshare/tushare
    file_path: Optional[str] = None  # for csv/parquet
    # WQB mode
    backtest_mode: str = "local"  # "local" | "wqb"
    wqb_universe: str = "USA_3000"
    wqb_delay: int = 0
    wqb_neutralization: str = "Global"
    wqb_instrument_type: str = "Equity"
    wqb_region: str = "USA"


class BacktestResponse(BaseModel):
    result: BacktestResult
    warnings: list[str] = []
    source: str = "local"  # "local" | "wqb"


class WQBSubmissionRequest(BaseModel):
    """Submit alpha expression(s) to WorldQuant Brain."""
    alpha_id: str
    expression: str
    universe: str = "USA_3000"
    delay: int = 0
    neutralization: str = "Global"
    instrument_type: str = "Equity"


class WQBSubmissionResponse(BaseModel):
    success: bool = False
    submission_id: Optional[str] = None
    alpha_id: str = ""
    expression: str = ""
    message: str = ""
    wqb_metrics: Optional[dict] = None  # filled when WQB returns results
    status: str = "pending"  # pending | processing | ready | failed


class WQBQueryResponse(BaseModel):
    """Query WQB alpha results."""
    alpha_id: str = ""
    expression: str = ""
    submission_id: Optional[str] = None
    status: str = "unknown"  # pending | processing | ready | failed | error
    metrics: Optional[dict] = None  # fitness, ic, sharpe, etc. from WQB
    error: Optional[str] = None


class ScoreRequest(BaseModel):
    alpha_id: str
    expression: str
    backtest_metrics: dict[str, float]
    correlations: dict[str, float] = {}


class ScoreResponse(BaseModel):
    score: AlphaQualityScore


class CritiqueRequest(BaseModel):
    alpha_id: str
    expression: str
    backtest_metrics: dict[str, float]
    correlations: dict[str, float] = {}


class CritiqueResponse(BaseModel):
    result: CritiqueResult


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
    """Trigger a full pipeline: analyze -> generate -> backtest -> critique -> score -> rank."""
    region: Region = Region.USA
    universe: Universe = Universe.USA_3000
    hypothesis: str = ""
    max_count: int = 20
    min_ic_ir_threshold: float = 0.03
    do_critic: bool = True
    do_evolve: bool = False
    do_predict: bool = True
    data_source: str = "synthetic"  # synthetic | csv | parquet | akshare | tushare
    symbols: Optional[list[str]] = None
    file_path: Optional[str] = None
    # Pipeline mode: "local" | "wqb" | "hybrid"
    backtest_mode: str = "local"  # "local"=local only, "wqb"=submit to WQB, "hybrid"=local filter + WQB refine
    wqb_universe: str = "USA_3000"
    wqb_delay: int = 0
    wqb_neutralization: str = "Global"


class PipelineResponse(BaseModel):
    run: PipelineRun
    top_alphas: list[AlphaExpression]
    top_scores: list[AlphaQualityScore]
    pipeline_stages: list[dict]


class EvolutionRequest(BaseModel):
    population: list[str]
    generations: int = 20
    pop_size: int = 50
    mutation_rate: float = 0.3
    crossover_rate: float = 0.4


class EvolutionPopulationRequest(BaseModel):
    """Request body for /api/alpha/evolve with full alpha objects."""
    population: list[AlphaExpression] = []
    generations: int = 10


class EvolutionResponse(BaseModel):
    best_alpha: AlphaExpression
    generation_history: list[dict[str, Any]]
    mutations_applied: int
    crossovers_applied: int
    tree: Optional[EvolutionTree] = None


class PortfolioOptimizeRequest(BaseModel):
    alphas: list[str]
    max_weight: float = 0.25
    long_short: bool = True
    beta_neutral: bool = True
    industry_neutral: bool = False
    method: str = "markowitz"


class RLTrainRequest(BaseModel):
    alpha_ids: list[str]
    episodes: int = 100
    algo: str = "PPO"


class RLTrainResponse(BaseModel):
    final_sharpe: float
    final_ic_ir: float
    training_log: list[dict]
    best_weights: dict[str, float]


class VersionCommitRequest(BaseModel):
    alpha_id: str
    new_expression: str
    reason: str
    market_regime: str = "sideways"


class VersionLogResponse(BaseModel):
    log: AlphaVersionLog


class PredictRequest(BaseModel):
    """Prediction request for an alpha."""
    alpha_id: str
    expression: str
    backtest_metrics: dict[str, float] = Field(default_factory=dict)


class EmbedRequest(BaseModel):
    """Embedding request for an alpha."""
    alpha_id: str
    expression: str


class OptimizePortfolioRequest(BaseModel):
    """Portfolio optimization request."""
    alphas: list[str] = Field(default_factory=list)
    max_weight: float = 0.25
    long_short: bool = True
    beta_neutral: bool = True
    industry_neutral: bool = False
    method: str = "markowitz"


class SearchKnowledgeRequest(BaseModel):
    """Knowledge search request."""
    query: str
    limit: int = 10


class VersionRollbackRequest(BaseModel):
    alpha_id: str
    target_version: int


class VersionRollbackResponse(BaseModel):
    success: bool
    rolled_back_to: int
    new_expression: str
    new_version: int
