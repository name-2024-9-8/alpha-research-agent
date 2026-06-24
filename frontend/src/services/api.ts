import axios from "axios";

const api = axios.create({
  baseURL: process.env.REACT_APP_API_URL || "http://localhost:8000",
  timeout: 120000,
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

export interface KnowledgeDoc {
  doc_id: string;
  title: string;
  content: string;
  similarity: number;
  category: string;
  metadata: Record<string, any>;
}

// ── Dashboard / Stats ──────────────────────────────────────────────

export const fetchDashboardStats = () =>
  api.get("/api/stats/dashboard").then((r) => r.data);

export const fetchAlphas = (params?: {
  region?: string;
  stage?: string;
  limit?: number;
  offset?: number;
}) =>
  api
    .get("/api/alphas", { params })
    .then((r) => ({
      total: r.data.total,
      alphas: r.data.alphas as AlphaExpression[],
    }));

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
  api
    .post("/api/alpha/generate", params)
    .then((r) => ({
      alphas: r.data.alphas as AlphaExpression[],
      notes: r.data.generation_notes,
    }));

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
}

export const runBacktest = (params: BacktestParams) =>
  api.post(`/api/alpha/${params.alpha_id}/backtest`, params).then((r) => r.data.result as BacktestResult);

// ── Scoring ────────────────────────────────────────────────────────

export interface ScoreParams {
  alpha_id: string;
  expression: string;
  backtest_metrics: Record<string, number>;
  correlations?: Record<string, number>;
}

export const scoreAlpha = (params: ScoreParams) =>
  api.post(`/api/alpha/${params.alpha_id}/score`, params).then((r) => r.data.score as AlphaQualityScore);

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
  api.post(`/api/alpha/${params.alpha_id}/diagnose`, params).then((r) => r.data as DiagnoseResult);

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
}

export const evolveAlphas = (params: EvolveParams) =>
  api
    .post("/api/alpha/evolve", {
      population: params.population.map((a) => ({
        id: a.id,
        expression: a.expression,
        region: a.region,
        universe: a.universe,
      })),
      generations: params.generations,
    })
    .then((r) => r.data as EvolveResult);

// ── Portfolio ──────────────────────────────────────────────────────

export interface PortfolioParams {
  alphas: string[];
  max_weight?: number;
  long_short?: boolean;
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

// ── Knowledge Search ───────────────────────────────────────────────

export const searchKnowledge = (query: string, limit = 10) =>
  api
    .get("/api/knowledge/search", { params: { query, limit } })
    .then((r) => ({
      query: r.data.query,
      results: r.data.results as KnowledgeDoc[],
    }));

// ── Health ─────────────────────────────────────────────────────────

export const checkHealth = () => api.get("/health").then((r) => r.data);
