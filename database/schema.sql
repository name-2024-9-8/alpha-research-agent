-- Alpha Research Agent Platform — PostgreSQL Schema v0.2
-- Enhanced with additional metrics, pipeline tracking, and RL state.

-- ── Alphas ────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS alphas (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    expression TEXT NOT NULL,
    expression_hash VARCHAR(64) NOT NULL,
    region VARCHAR(20) NOT NULL,
    universe VARCHAR(30) NOT NULL,
    delay INTEGER DEFAULT 0,
    neutralization VARCHAR(20) DEFAULT 'global',
    stage VARCHAR(20) DEFAULT 'idea',
    fitness REAL,
    os_fitness REAL,
    train_metric REAL,
    test_metric REAL,
    self_correlation REAL,
    peer_correlation REAL,
    author VARCHAR(200),
    hypothesis TEXT,
    logic_explanation TEXT,
    tags JSONB DEFAULT '[]',
    metadata JSONB DEFAULT '{}',
    source VARCHAR(20) DEFAULT 'agent',  -- agent | evolution | manual | rl
    generation_trace JSONB DEFAULT '[]',
    date_created TIMESTAMP WITH TIME ZONE DEFAULT NOW(),
    date_modified TIMESTAMP WITH TIME ZONE DEFAULT NOW(),
    date_submitted VARCHAR(20),
    UNIQUE(expression_hash)
);

CREATE INDEX idx_alphas_hash ON alphas(expression_hash);
CREATE INDEX idx_alphas_region_universe ON alphas(region, universe);
CREATE INDEX idx_alphas_stage_created ON alphas(stage, date_created DESC);
CREATE INDEX idx_alphas_source ON alphas(source);

-- ── Backtest Results ──────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS backtest_results (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    alpha_id UUID NOT NULL REFERENCES alphas(id) ON DELETE CASCADE,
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
    data_frequency VARCHAR(10) DEFAULT 'daily',
    start_date DATE, end_date DATE,
    commission REAL, slippage REAL,
    notes TEXT,
    run_at TIMESTAMP WITH TIME ZONE DEFAULT NOW()
);

CREATE INDEX idx_bt_alpha ON backtest_results(alpha_id);
CREATE INDEX idx_bt_ic_ir ON backtest_results(ic_ir DESC);
CREATE INDEX idx_bt_run_at ON backtest_results(run_at DESC);

-- ── Alpha Scores ──────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS alpha_scores (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    alpha_id UUID NOT NULL REFERENCES alphas(id) ON DELETE CASCADE,
    overall_score REAL,
    ic_stability REAL, sharpe_score REAL,
    low_correlation REAL, turnover_score REAL, robustness REAL,
    grade VARCHAR(5),
    feedback JSONB DEFAULT '[]',
    scored_at TIMESTAMP WITH TIME ZONE DEFAULT NOW()
);

CREATE INDEX idx_score_alpha ON alpha_scores(alpha_id);

-- ── Evolution History ─────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS evolution_history (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    parent_a_id UUID REFERENCES alphas(id),
    parent_b_id UUID REFERENCES alphas(id),
    child_id UUID REFERENCES alphas(id),
    operation VARCHAR(20) NOT NULL,
    generation INTEGER,
    parent_fitness_a REAL, parent_fitness_b REAL,
    child_fitness REAL,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW()
);

-- ── Knowledge Cache ───────────────────────────────────────────────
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
CREATE INDEX idx_knowledge_cached ON knowledge_cache(cached_at DESC);

-- ── Pipeline Runs ─────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS pipeline_runs (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    status VARCHAR(20) DEFAULT 'pending',
    started_at TIMESTAMP WITH TIME ZONE DEFAULT NOW(),
    completed_at TIMESTAMP WITH TIME ZONE,
    alphas_generated INTEGER DEFAULT 0,
    alphas_backtested INTEGER DEFAULT 0,
    alphas_scored INTEGER DEFAULT 0,
    best_alpha_id UUID REFERENCES alphas(id),
    notes TEXT
);

-- ── Portfolios ────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS portfolios (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    name VARCHAR(200) NOT NULL,
    config JSONB NOT NULL DEFAULT '{}',
    created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW(),
    updated_at TIMESTAMP WITH TIME ZONE DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS portfolio_allocations (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    portfolio_id UUID NOT NULL REFERENCES portfolios(id) ON DELETE CASCADE,
    alpha_id UUID NOT NULL REFERENCES alphas(id),
    weight REAL NOT NULL,
    method VARCHAR(30),
    allocated_at TIMESTAMP WITH TIME ZONE DEFAULT NOW(),
    UNIQUE(portfolio_id, alpha_id)
);

-- ── Audit Log ─────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS audit_log (
    id BIGSERIAL PRIMARY KEY,
    user_id UUID,
    action VARCHAR(100) NOT NULL,
    resource_type VARCHAR(50),
    resource_id UUID,
    details JSONB,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW()
);

CREATE INDEX idx_audit_action ON audit_log(action, created_at DESC);
