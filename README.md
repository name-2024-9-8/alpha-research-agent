# Alpha Research Factory v2.0

> Next-generation AI-powered Alpha Research Platform — Multi-Agent System

## Architecture Overview

```
 ┌─────────────────────────────────────────────────────────────────────┐
 │                    Quant IDE Frontend (React + AntD)                 │
 │  Dashboard │ Pipeline │ Alpha Gen │ Evolution Lab │ Portfolio │ KB   │
 └──────────────────────────────────┬──────────────────────────────────┘
                                    │ REST API (FastAPI, :8888)
 ┌──────────────────────────────────▼──────────────────────────────────┐
 │                     Agent Orchestrator                               │
 │  Pipeline: Analyst → Scientist → Generator → Backtest → Critic     │
 │                → Doctor → Evolution → Portfolio                     │
 └──┬───┬───────┬───────┬───────┬──────────┬───────┬──────────────────┘
    │   │       │       │       │          │       │
   ┌▼──┐│  ┌───▼──┐ ┌──▼──┐ ┌─▼───┐  ┌────▼───┐ ┌─▼────┐
   │Market││ │Research│ │Alpha │ │Backtest│  │ Critic │ │Doctor│
   │Analyst││ │Scientist│ │Gen v2│ │Agent   │  │Agent   │ │Agent │
   └─────┘│  └──────┘ └──────┘ └──────┘  └────────┘ └──────┘
          │
   ┌─────▼──────────┐    ┌──────────────────────┐
   │ Evolution Agent │    │ ML Engine            │
   │ GA + Tree       │    │ Predictor + Embedder │
   └────────────────┘    └──────────────────────┘
          │
   ┌─────▼──────────┐    ┌──────────────────────┐
   │ Portfolio Agent │    │ Knowledge Base       │
   │ Risk Controls   │    │ Enhanced RAG + Memory│
   └────────────────┘    └──────────────────────┘
          │
   ┌─────▼──────────┐    ┌──────────────────────┐
   │ RL Agent (PPO)  │    │ Version Control      │
   │ Dynamic Weights │    │ Git-like History     │
   └────────────────┘    └──────────────────────┘
          │
   ┌─────▼──────────────────────────────────────────┐
   │  Storage: PostgreSQL │ Redis │ FAISS │ Polars  │
   └────────────────────────────────────────────────┘
```

## New in v2.0

### 8 Specialized Agents
| Agent | Role |
|-------|------|
| **Market Analyst** | Classify market regime (bull/bear/sideways/high_vol), assess liquidity, detect anomalies |
| **Research Scientist** | Propose financial hypotheses, design factor logic, select research directions |
| **Alpha Generator v2** | Knowledge-driven generation with AlphaDNA tracking and RAG augmentation |
| **Backtest Agent** | Vectorized backtesting with Monte Carlo, leakage detection, regime decomposition |
| **Critic Agent** | Attack alphas: overfitting, beta exposure, industry bias, data leakage, turnover risk |
| **Alpha Doctor** | Deep diagnosis with targeted prescriptions for underperforming alphas |
| **Evolution Agent** | Multi-objective genetic algorithm with evolution tree and diversity preservation |
| **Portfolio Agent** | Multi-method optimization (Markowitz/Risk Parity/Black-Litterman) with risk constraints |

### Key Upgrades
- **AlphaDNA**: Every alpha carries a genetic blueprint (factor type, data source, logic, complexity, regime suitability)
- **Alpha Memory**: Learn from past successes and failures — stores what works, when, and why
- **Version Control**: Git-like tracking with lineage, diffs, and rollback
- **ML Predictor**: Predict future alpha quality, IC decay, and lifespan
- **Alpha Embedding**: Numerical embeddings for similarity search and deduplication
- **RL Agent**: PPO-based dynamic portfolio weight adjustment
- **Data Leakage Detector**: Automatic detection of look-ahead bias and sample contamination
- **Monte Carlo Validation**: Permutation testing for statistical significance
- **Regime-Aware Evaluation**: Performance decomposition by market condition

## Module Structure

```
alpha_agent/
├── agents/                 # 8 specialized agents
│   ├── orchestrator.py     # Pipeline coordinator
│   ├── market_analyst.py   # Market regime analysis
│   ├── research_scientist.py # Hypothesis generation
│   ├── alpha_generator_v2.py # Knowledge-driven generation
│   ├── backtest_agent.py   # Enhanced backtesting
│   ├── critic_agent.py     # Quality gate & leakage detection
│   ├── alpha_doctor.py     # Diagnosis & prescription
│   ├── evolution_agent.py  # Genetic algorithm
│   ├── portfolio_agent.py  # Portfolio optimization
│   └── rl_agent.py         # Reinforcement learning
├── api/                    # FastAPI REST endpoints
├── common/                 # Models, config, utils
├── data_engine/            # OHLCV data + Feature Store
├── evolution_engine/       # Legacy GA (kept for compat)
├── knowledge_base/         # Enhanced RAG + Alpha Memory
├── ml_engine/              # Alpha predictor + embedder
├── optimizer/              # Legacy optimizer (kept for compat)
├── scorer/                 # Quality scoring
├── system/                 # Version control
├── tests/                  # Test suite
├── database/               # PostgreSQL schema
└── frontend/               # React + AntD Quant IDE
```

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Backend | Python 3.11+, FastAPI, Uvicorn |
| Frontend | React 18, Ant Design 5, TypeScript |
| Computation | Polars, NumPy, Pandas |
| ML | LightGBM, scikit-learn |
| RL | Custom PPO (stable-baselines3 optional) |
| Database | PostgreSQL 16 |
| Cache | Redis 7 |
| Vector Search | FAISS |

## Quick Start

```bash
# 1. Configure
cd alpha_agent
cp .env.example .env

# 2. Start backend
python -m uvicorn api.main:app --host 0.0.0.0 --port 8888 --reload

# 3. Start frontend
cd frontend && npm install && npm start

# 4. Open http://localhost:3000
```

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/health` | Health check (v2.0) |
| POST | `/api/pipeline/run` | **NEW** Full research pipeline |
| POST | `/api/alpha/generate` | Generate with research directions |
| POST | `/api/research/directions` | **NEW** Get research hypotheses |
| POST | `/api/alpha/{id}/backtest` | Enhanced backtest (MC + leakage) |
| POST | `/api/alpha/{id}/critique` | **NEW** Comprehensive critique |
| POST | `/api/alpha/{id}/diagnose` | Alpha Doctor diagnosis |
| POST | `/api/alpha/{id}/predict` | **NEW** ML quality prediction |
| POST | `/api/alpha/{id}/embed` | **NEW** Generate embedding |
| POST | `/api/alpha/evolve` | Evolution with tree tracking |
| POST | `/api/portfolio/optimize` | Portfolio with risk constraints |
| POST | `/api/rl/train` | **NEW** RL training |
| POST | `/api/alpha/{id}/version/commit` | **NEW** Version control commit |
| GET | `/api/alpha/{id}/versions` | **NEW** Version history |
| GET | `/api/versions/list` | **NEW** All version logs |
| GET | `/api/knowledge/patterns` | **NEW** Learned patterns |
| GET | `/api/alphas` | List with filters |
| GET | `/api/stats/dashboard` | Overview statistics |

## Pipeline Flow

```
1. Market Analyst → classify regime, assess conditions
2. Research Scientist → propose hypotheses for current regime
3. Alpha Generator → instantiate formulas from hypotheses + knowledge
4. Backtest Agent → vectorized IC/Sharpe/Monte Carlo evaluation
5. Critic Agent → attack: overfitting, leakage, beta exposure
6. Alpha Doctor → diagnose failures, prescribe fixes
7. Evolution Agent → genetic optimization of surviving alphas
8. ML Predictor → predict future quality and lifespan
9. Portfolio Agent → combine top alphas with risk constraints
10. RL Agent → dynamically adjust weights over time
```

## Design Principles

1. **Research-first generation** — Every alpha starts from a financial hypothesis, not random formulas
2. **Multi-agent critique** — Independent agents attack and validate before approval
3. **AlphaDNA tracking** — Full genetic blueprint for every alpha
4. **Continual learning** — Alpha Memory stores what works and what fails
5. **Version control** — Immutable history with lineage and rollback
6. **Anti-overfitting** — Monte Carlo, walk-forward, OOS, complexity penalties
7. **Risk-aware portfolio** — Beta/industry/market-cap neutrality constraints
