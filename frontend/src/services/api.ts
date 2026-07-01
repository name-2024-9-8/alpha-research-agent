import axios from "axios";

const api = axios.create({
  baseURL: process.env.REACT_APP_API_URL || "http://localhost:8888",
  timeout: 300000,
});

// ── Types ──────────────────────────────────────────────────────────

export interface AlphaExpression {
  id?: string;
  expression: string;
  region: string;
  universe: string;
  delay: number;
  neutralization: string;
  stage: string;
  fitness?: number;
  os_fitness?: number;
  author: string;
  tags: string[];
  hypothesis: string;
  logic_explanation: string;
  self_correlation?: number;
  peer_correlation?: number;
  date_created: string;
  date_modified: string;
  date_submitted?: string;
  is_fitness: boolean;
  os_metric?: string;
  train_metric?: string;
  test_metric?: string;
  source?: string;
  generation_trace?: any[];
  dna?: any;
  version?: number;
  parent_id?: string;
  critique?: any;
  ml_prediction?: any;
}

export interface BacktestMetrics {
  ic_mean: number;
  ic_std: number;
  ic_ir: number;
  rank_ic_mean: number;
  rank_ic_ir: number;
  sharpe: number;
  fitness: number;
  os_fitness: number;
  turnover: number;
  drawdown: number;
  returns: number;
  volatility: number;
  max_consecutive_losses: number;
  win_rate: number;
  train_ic_ir?: number;
  test_ic_ir?: number;
  walk_forward_scores?: number[];
  annualized_return: number;
  calmar_ratio: number;
  sortino_ratio: number;
  max_drawdown_duration: number;
  mc_p_value?: number;
  mc_confidence?: number;
  regime_ic?: Record<string, number>;
}

export interface DailySeries {
  dates: string[];
  values: number[];
}

export interface BacktestResult {
  alpha_id: string;
  expression: string;
  metrics: BacktestMetrics;
  ic_series?: DailySeries;
  returns_series?: DailySeries;
  factor_returns_series?: DailySeries;
  run_at: string;
  data_frequency: string;
  start_date: string;
  end_date: string;
  notes: string;
  commission: number;
  slippage: number;
  leakage_detected?: any;
  monte_carlo_results?: any;
}

export interface AlphaQualityScore {
  alpha_id: string;
  overall: number;
  ic_stability: number;
  sharpe: number;
  low_correlation: number;
  turnover: number;
  robustness: number;
  weights: Record<string, number>;
  grade: string;
  feedback: string[];
}

export interface CritiqueDimension {
  dimension: string;
  score: number;
  verdict: string;
  detail: string;
}

export interface CritiqueResult {
  verdict: string;
  overall_score: number;
  dimensions: CritiqueDimension[];
  summary: string;
}

export interface MLPrediction {
  predicted_ic_ir: number;
  predicted_sharpe: number;
  predicted_lifespan_days: number;
  success_probability: number;
  model_version: string;
}

export interface KnowledgeDoc {
  doc_id: string;
  title: string;
  content: string;
  similarity: number;
  category: string;
  metadata: Record<string, any>;
}

export interface AlphaVersion {
  version: number;
  alpha_id: string;
  expression: string;
  action: string;
  parent_version?: number;
  reason: string;
  performance_delta: Record<string, number>;
  market_regime_at_creation: string;
  committed_at: string;
  committed_by: string;
}

export interface ResearchDirection {
  hypothesis: string;
  logic: string;
  category: string;
  regimes: string[];
  features: string[];
  operators: string[];
  windows: number[];
  confidence: number;
  research_id: string;
}

// ── Dashboard / Stats ──────────────────────────────────────────────

export const fetchDashboardStats = () =>
  api.get("/api/stats/dashboard").then((r) => r.data);

export const fetchAlphas = (params?: {
  region?: string;
  stage?: string;
  source?: string;
  limit?: number;
  offset?: number;
}) =>
  api.get("/api/alphas", { params }).then((r) => ({
    total: r.data.total,
    alphas: r.data.alphas as AlphaExpression[],
  }));

export const fetchAlphaDetail = (alphaId: string) =>
  api.get(`/api/alphas/${alphaId}`).then((r) => r.data);

// ── Full Pipeline ──────────────────────────────────────────────────

export interface PipelineRequest {
  hypothesis: string;
  region: string;
  universe: string;
  max_count: number;
  min_ic_ir_threshold: number;
  do_critic: boolean;
  do_evolve: boolean;
  do_predict: boolean;
  data_source?: string;
  symbols?: string[];
  file_path?: string;
  backtest_mode?: string;  // "local" | "wqb" | "hybrid"
  wqb_universe?: string;
  wqb_delay?: number;
  wqb_neutralization?: string;
}

export const runPipeline = (params: PipelineRequest) =>
  api.post("/api/pipeline/run", params).then((r) => r.data);

// ── Alpha Generation ───────────────────────────────────────────────

export interface GenerateAlphaParams {
  region: string;
  universe: string;
  hypothesis?: string;
  max_count?: number;
  exclude_expressions?: string[];
  knowledge_query?: string;
  market_regime?: string;
}

export const generateAlpha = (params: GenerateAlphaParams) =>
  api.post("/api/alpha/generate", params).then((r) => ({
    alphas: r.data.alphas as AlphaExpression[],
    notes: r.data.generation_notes,
  }));

// ── Research Directions ────────────────────────────────────────────

export const fetchResearchDirections = (hypothesis: string, regime: string) =>
  api.post("/api/research/directions", { hypothesis, market_regime: regime })
    .then((r) => r.data as { directions: ResearchDirection[]; market_regime: string });

// ── Backtesting ────────────────────────────────────────────────────

export interface BacktestParams {
  alpha_id: string;
  expression: string;
  start_date: string;
  end_date: string;
  frequency?: string;
  commission?: number;
  slippage?: number;
  do_walk_forward?: boolean;
  do_oos_test?: boolean;
  do_monte_carlo?: boolean;
  monte_carlo_simulations?: number;
  data_source?: string;
  symbols?: string[];
  file_path?: string;
  backtest_mode?: string;
  wqb_universe?: string;
  wqb_delay?: number;
  wqb_neutralization?: string;
  wqb_instrument_type?: string;
  wqb_region?: string;
}

export const runBacktest = (alphaId: string, params: Omit<BacktestParams, "alpha_id">) =>
  api.post(`/api/alpha/${alphaId}/backtest`, { ...params, alpha_id: alphaId } as BacktestParams)
    .then((r) => r.data as { result: BacktestResult; warnings: string[]; source: string });

// Quick local backtest (alias, same as runBacktest with mode=local)
export const quickBacktest = (alphaId: string, params: Omit<BacktestParams, "alpha_id">) =>
  api.post(`/api/alpha/${alphaId}/backtest/quick`, { ...params, alpha_id: alphaId } as BacktestParams)
    .then((r) => r.data as { result: BacktestResult; warnings: string[]; source: string });

// ── WQB Integration ────────────────────────────────────────────────

export interface WQBSubmitParams {
  alpha_id: string;
  expression: string;
  universe?: string;
  delay?: number;
  neutralization?: string;
  instrument_type?: string;
}

export interface WQBSubmitResult {
  success: boolean;
  submission_id?: string;
  alpha_id: string;
  expression: string;
  message: string;
  wqb_metrics?: Record<string, any>;
  status: string;
}

export interface WQBQueryResult {
  alpha_id?: string;
  expression?: string;
  submission_id?: string;
  status: string;
  metrics?: Record<string, any>;
  error?: string;
}

export const submitToWQB = (params: WQBSubmitParams) =>
  api.post("/api/alpha/submit-wqb", params)
    .then((r) => r.data as WQBSubmitResult);

export const queryWQBStatus = (submissionId: string) =>
  api.get(`/api/wqb/status/${submissionId}`).then((r) => r.data as WQBQueryResult);

// ── Scoring ────────────────────────────────────────────────────────

export interface ScoreParams {
  alpha_id: string;
  expression: string;
  backtest_metrics: Record<string, number>;
  correlations?: Record<string, number>;
}

export const scoreAlpha = (params: ScoreParams) =>
  api.post(`/api/alpha/${params.alpha_id}/score`, params)
    .then((r) => r.data as { score: AlphaQualityScore });

// ── Critique ───────────────────────────────────────────────────────

export interface CritiqueParams {
  alpha_id: string;
  expression: string;
  backtest_metrics: Record<string, number>;
  correlations?: Record<string, number>;
}

export const critiqueAlpha = (alphaId: string, params: CritiqueParams) =>
  api.post(`/api/alpha/${alphaId}/critique`, params)
    .then((r) => r.data as { result: CritiqueResult });

// ── Diagnosis ──────────────────────────────────────────────────────

export interface DiagnoseParams {
  alpha_id: string;
  expression: string;
  metrics: Record<string, number>;
}

export interface DiagnoseResult {
  issues: string[];
  suggestions: string[];
  priority: string;
  modified_expression?: string;
}

export const diagnoseAlpha = (params: DiagnoseParams) =>
  api.post(`/api/alpha/${params.alpha_id}/diagnose`, params)
    .then((r) => r.data as DiagnoseResult);

// ── ML Prediction ──────────────────────────────────────────────────

export const predictAlphaQuality = (alphaId: string, expression: string, metrics: Record<string, number>) =>
  api.post(`/api/alpha/${alphaId}/predict`, { backtest_metrics: metrics, expression })
    .then((r) => r.data as MLPrediction);

// ── Embedding ──────────────────────────────────────────────────────

export interface EmbeddingResult {
  alpha_id: string;
  embedding: number[];
  dimension: number;
}

export const embedAlpha = (alphaId: string, expression: string) =>
  api.post(`/api/alpha/${alphaId}/embed`, { expression })
    .then((r) => r.data as EmbeddingResult);

// ── Evolution ──────────────────────────────────────────────────────

export interface EvolveParams {
  population: AlphaExpression[];
  generations: number;
}

export interface EvolveResult {
  best_alpha: AlphaExpression;
  generation_history: any[];
  mutations_applied: number;
  crossovers_applied: number;
  tree?: any;
}

export const evolveAlphas = (params: EvolveParams) =>
  api.post("/api/alpha/evolve", {
    population: params.population.map((a) => ({
      id: a.id, expression: a.expression, region: a.region, universe: a.universe,
    })),
    generations: params.generations,
  }).then((r) => r.data as EvolveResult);

// ── Portfolio ──────────────────────────────────────────────────────

export interface PortfolioParams {
  alphas: string[];
  max_weight?: number;
  long_short?: boolean;
  beta_neutral?: boolean;
  industry_neutral?: boolean;
  method?: string;
}

export interface PortfolioResult {
  allocation: Record<string, number>;
  expected_sharpe: number;
  expected_returns: Record<string, number>;
  cov_matrix_diag: number[];
  method: string;
  diversification_ratio: number;
  risk_contributions: Record<string, number>;
}

export const optimizePortfolio = (params: PortfolioParams) =>
  api.post("/api/portfolio/optimize", params).then((r) => r.data as PortfolioResult);

// ── RL Training ────────────────────────────────────────────────────

export interface RLTrainParams {
  alpha_ids: string[];
  episodes: number;
  algo?: string;
}

export interface RLTrainResult {
  final_sharpe: number;
  final_ic_ir: number;
  training_log: any[];
  best_weights: Record<string, number>;
}

export const trainRLAgent = (params: RLTrainParams) =>
  api.post("/api/rl/train", params).then((r) => r.data as RLTrainResult);

// ── Version Control ────────────────────────────────────────────────

export interface VersionCommitParams {
  new_expression: string;
  reason: string;
  market_regime: string;
}

export const commitAlphaVersion = (alphaId: string, params: VersionCommitParams) =>
  api.post(`/api/alpha/${alphaId}/version/commit`, params)
    .then((r) => r.data as { log: AlphaVersion[] });

export const fetchAlphaVersions = (alphaId: string) =>
  api.get(`/api/alpha/${alphaId}/versions`).then((r) => r.data as { alpha_id: string; versions: AlphaVersion[] });

export const rollbackAlphaVersion = (alphaId: string, targetVersion: number) =>
  api.post(`/api/alpha/${alphaId}/version/rollback`, { target_version: targetVersion })
    .then((r) => r.data as { success: boolean; rolled_back_to: number; new_expression: string; new_version: number });

export const listAllVersions = () =>
  api.get("/api/versions/list").then((r) => r.data as { versions: any[] });

// ── Knowledge Search ───────────────────────────────────────────────

export const searchKnowledge = (query: string, limit = 10) =>
  api.get("/api/knowledge/search", { params: { query, limit } })
    .then((r) => ({ query: r.data.query, results: r.data.results as KnowledgeDoc[] }));

export const fetchLearnedPatterns = (regime?: string) =>
  api.get("/api/knowledge/patterns", { params: { regime } })
    .then((r) => r.data as { patterns: string[]; stats: any });

// ── Health ─────────────────────────────────────────────────────────

export const checkHealth = () => api.get("/health").then((r) => r.data);
