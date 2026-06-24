-- Alpha Research Agent Platform v2.0 — PostgreSQL Schema
-- Multi-agent system with version control, alpha memory, critique, and RL support.

-- ── Extensions ─────────────────────────────────────────────────────
CREATE EXTENSION IF NOT EXISTS pg_trgm;
CREATE EXTENSION IF NOT EXISTS btree_gin;

-- ── Alphas ─────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS alphas (
    id VARCHAR(16) PRIMARY KEY,
    expression TEXT NOT NULL,
    expression_hash VARCHAR(64) NOT NULL UNIQUE,
    region VARCHAR(20) NOT NULL,
    universe VARCHAR(30) NOT NULL,
    delay INTEGER DEFAULT 0,
    neutralization VARCHAR(20) DEFAULT 'global',
    stage VARCHAR(20) DEFAULT 'idea',
    fitness REAL,
    os_fitness REAL,
    author VARCHAR(200),
    hypothesis TEXT,
    logic_explanation TEXT,
    tags JSONB DEFAULT '[]',
    source VARCHAR(20) DEFAULT 'agent',
    generation_trace JSONB DEFAULT '[]',
    version INTEGER DEFAULT 1,
    parent_id VARCHAR(16),
    date_created TIMESTAMP WITH TIME ZONE DEFAULT NOW(),
    date_modified TIMESTAMP WITH TIME ZONE DEFAULT NOW(),
    date_submitted VARCHAR(20),
    UNIQUE(expression_hash)
);

CREATE INDEX idx_alphas_hash ON alphas(expression_hash);
CREATE INDEX idx_alphas_region_universe ON alphas(region, universe);
CREATE INDEX idx_alphas_stage_created ON alphas(stage, date_created DESC);
CREATE INDEX idx_alphas_source ON alphas(source);
CREATE INDEX idx_alphas_parent ON alphas(parent_id);
CREATE INDEX idx_alphas_fitness ON alphas(fitness DESC) WHERE fitness IS NOT NULL;

-- ── Alpha DNA ──────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS alpha_dna (
    alpha_id VARCHAR(16) PRIMARY KEY REFERENCES alphas(id) ON DELETE CASCADE,
    factor_type VARCHAR(30),
    data_source VARCHAR(30),
    logic TEXT,
    time_window INTEGER DEFAULT 20,
    risk_exposure JSONB DEFAULT '{}',
    generation_method VARCHAR(30),
    operator_chain JSONB DEFAULT '[]',
    complexity_score REAL,
    feature_set JSONB DEFAULT '[]',
    regime_suitability JSONB DEFAULT '[]',
    lifecycle_stage VARCHAR(20) DEFAULT 'new',
    embed_vector JSONB,
    updated_at TIMESTAMP WITH TIME ZONE DEFAULT NOW()
);

CREATE INDEX idx_dna_factor_type ON alpha_dna(factor_type);
CREATE INDEX idx_dna_operators ON alpha_dna USING GIN(operator_chain);

-- ── Backtest Results ───────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS backtest_results (
    id BIGSERIAL PRIMARY KEY,
    alpha_id VARCHAR(16) NOT NULL REFERENCES alphas(id) ON DELETE CASCADE,
    ic_mean REAL, ic_std REAL, ic_ir REAL,
    rank_ic_mean REAL, rank_ic_ir REAL,
    sharpe REAL, sortino REAL, calmar REAL,
    fitness REAL, os_fitness REAL,
    turnover REAL, drawdown REAL,
    returns REAL, volatility REAL,
    annualized_return REAL,
    max_consecutive_losses INTEGER,
    win_rate REAL,
    train_ic_ir REAL, test_ic_ir REAL,
    walk_forward_scores JSONB,
    mc_p_value REAL, mc_confidence REAL,
    regime_ic JSONB DEFAULT '{}',
    data_frequency VARCHAR(10) DEFAULT 'daily',
    start_date DATE, end_date DATE,
    commission REAL, slippage REAL,
    leakage_type VARCHAR(30),
    leakage_severity VARCHAR(20),
    leakage_description TEXT,
    notes TEXT,
    run_at TIMESTAMP WITH TIME ZONE DEFAULT NOW()
);

CREATE INDEX idx_bt_alpha ON backtest_results(alpha_id);
CREATE INDEX idx_bt_ic_ir ON backtest_results(ic_ir DESC);
CREATE INDEX idx_bt_run_at ON backtest_results(run_at DESC);

-- ── Alpha Scores ───────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS alpha_scores (
    id BIGSERIAL PRIMARY KEY,
    alpha_id VARCHAR(16) NOT NULL REFERENCES alphas(id) ON DELETE CASCADE,
    overall_score REAL,
    ic_stability REAL, sharpe_score REAL,
    low_correlation REAL, turnover_score REAL, robustness REAL,
    grade VARCHAR(5),
    feedback JSONB DEFAULT '[]',
    scored_at TIMESTAMP WITH TIME ZONE DEFAULT NOW()
);

CREATE INDEX idx_score_alpha ON alpha_scores(alpha_id);

-- ── Critique Results ───────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS critique_results (
    id BIGSERIAL PRIMARY KEY,
    alpha_id VARCHAR(16) NOT NULL REFERENCES alphas(id) ON DELETE CASCADE,
    verdict VARCHAR(30) NOT NULL,
    overall_score REAL,
    dimensions JSONB NOT NULL DEFAULT '[]',
    summary TEXT,
    critiqued_at TIMESTAMP WITH TIME ZONE DEFAULT NOW()
);

CREATE INDEX idx_critique_alpha ON critique_results(alpha_id);

-- ── ML Predictions ─────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS ml_predictions (
    id BIGSERIAL PRIMARY KEY,
    alpha_id VARCHAR(16) NOT NULL REFERENCES alphas(id) ON DELETE CASCADE,
    predicted_ic_ir REAL,
    predicted_sharpe REAL,
    predicted_lifespan_days INTEGER,
    success_probability REAL,
    model_version VARCHAR(20),
    predicted_at TIMESTAMP WITH TIME ZONE DEFAULT NOW()
);

CREATE INDEX idx_pred_alpha ON ml_predictions(alpha_id);

-- ── Alpha Versions ─────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS alpha_versions (
    id BIGSERIAL PRIMARY KEY,
    alpha_id VARCHAR(16) NOT NULL REFERENCES alphas(id) ON DELETE CASCADE,
    version INTEGER NOT NULL,
    expression TEXT NOT NULL,
    action VARCHAR(30) NOT NULL,
    parent_version INTEGER,
    reason TEXT,
    performance_delta JSONB DEFAULT '{}',
    market_regime_at_creation VARCHAR(20),
    committed_at TIMESTAMP WITH TIME ZONE DEFAULT NOW(),
    committed_by VARCHAR(200),
    UNIQUE(alpha_id, version)
);

CREATE INDEX idx_version_alpha ON alpha_versions(alpha_id, version DESC);

-- ── Evolution Tree ─────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS evolution_tree (
    node_id VARCHAR(32) PRIMARY KEY,
    expression TEXT NOT NULL,
    fitness REAL,
    generation INTEGER,
    parents JSONB DEFAULT '[]',
    children JSONB DEFAULT '[]',
    mutation_history JSONB DEFAULT '[]',
    is_best BOOLEAN DEFAULT FALSE,
    is_alive BOOLEAN DEFAULT TRUE
);

CREATE INDEX idx_evolution_gen ON evolution_tree(generation);
CREATE INDEX idx_evolution_fitness ON evolution_tree(fitness DESC);

-- ── Alpha Memory (Learning Records) ────────────────────────────────
CREATE TABLE IF NOT EXISTS alpha_memories (
    memory_id VARCHAR(32) PRIMARY KEY,
    alpha_expression TEXT NOT NULL,
    outcome VARCHAR(20) NOT NULL,
    ic_ir_peak REAL,
    ic_ir_current REAL,
    lifespan_days INTEGER,
    failure_reasons JSONB DEFAULT '[]',
    success_factors JSONB DEFAULT '[]',
    applicable_regimes JSONB DEFAULT '[]',
    learned_patterns JSONB DEFAULT '[]',
    created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW()
);

CREATE INDEX idx_memory_outcome ON alpha_memories(outcome);
CREATE INDEX idx_memory_regime ON alpha_memories(applicable_regimes) USING GIN;

-- ── Knowledge Cache ────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS knowledge_cache (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    source VARCHAR(50) NOT NULL,
    doc_id VARCHAR(255),
    title TEXT,
    content TEXT,
    category VARCHAR(50),
    embedding VECTOR(768),
    similarity_score REAL,
    cached_at TIMESTAMP WITH TIME ZONE DEFAULT NOW(),
    expires_at TIMESTAMP WITH TIME ZONE
);

CREATE INDEX idx_knowledge_cat ON knowledge_cache(category);
CREATE INDEX idx_knowledge_title ON knowledge_cache USING gin(title gin_trgm_ops);

-- ── Pipeline Runs ──────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS pipeline_runs (
    id VARCHAR(32) PRIMARY KEY,
    status VARCHAR(20) DEFAULT 'pending',
    started_at TIMESTAMP WITH TIME ZONE DEFAULT NOW(),
    completed_at TIMESTAMP WITH TIME ZONE,
    alphas_generated INTEGER DEFAULT 0,
    alphas_backtested INTEGER DEFAULT 0,
    alphas_scored INTEGER DEFAULT 0,
    alphas_approved INTEGER DEFAULT 0,
    best_alpha_id VARCHAR(16) REFERENCES alphas(id),
    notes TEXT
);

CREATE TABLE IF NOT EXISTS pipeline_stages (
    id BIGSERIAL PRIMARY KEY,
    run_id VARCHAR(32) NOT NULL REFERENCES pipeline_runs(id) ON DELETE CASCADE,
    name VARCHAR(50) NOT NULL,
    status VARCHAR(20) DEFAULT 'pending',
    started_at TIMESTAMP WITH TIME ZONE,
    completed_at TIMESTAMP WITH TIME ZONE,
    duration_seconds REAL,
    details JSONB DEFAULT '{}'
);

CREATE INDEX idx_pipeline_run ON pipeline_stages(run_id);

-- ── Agent Messages ─────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS agent_messages (
    id BIGSERIAL PRIMARY KEY,
    sender VARCHAR(30) NOT NULL,
    receiver VARCHAR(30) NOT NULL,
    msg_type VARCHAR(50) NOT NULL,
    payload JSONB NOT NULL DEFAULT '{}',
    timestamp TIMESTAMP WITH TIME ZONE DEFAULT NOW(),
    reply_to BIGINT REFERENCES agent_messages(id)
);

CREATE INDEX idx_msg_sender ON agent_messages(sender, timestamp DESC);
CREATE INDEX idx_msg_receiver ON agent_messages(receiver, timestamp DESC);

-- ── RL Training Log ────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS rl_training_log (
    id BIGSERIAL PRIMARY KEY,
    episode INTEGER NOT NULL,
    step INTEGER NOT NULL,
    state_json JSONB NOT NULL DEFAULT '{}',
    action_json JSONB NOT NULL DEFAULT '{}',
    reward REAL,
    done BOOLEAN DEFAULT FALSE,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW()
);

CREATE INDEX idx_rl_episode ON rl_training_log(episode DESC);

-- ── Audit Log ──────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS audit_log (
    id BIGSERIAL PRIMARY KEY,
    user_id VARCHAR(100),
    action VARCHAR(100) NOT NULL,
    resource_type VARCHAR(50),
    resource_id VARCHAR(100),
    details JSONB,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW()
);

CREATE INDEX idx_audit_action ON audit_log(action, created_at DESC);
