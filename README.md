# Alpha Research Agent Platform v0.2

AI-powered Alpha Research Platform — a multi-agent system for automated WorldQuant-style alpha factor discovery, evolution, backtesting, scoring, and portfolio optimization.

## Architecture

```
┌──────────────────────────────────────────────────────────────────────┐
│                     Frontend (React — TBD)                            │
│  Dashboard │ Alpha Explorer │ Backtest Viewer │ Portfolio View        │
└──────────────────────────┬───────────────────────────────────────────┘
                           │ REST API
┌──────────────────────────▼───────────────────────────────────────────┐
│                   API Gateway (FastAPI)                               │
│  /api/alpha/generate    /api/alpha/{id}/backtest                     │
│  /api/alpha/{id}/score  /api/alpha/{id}/diagnose                     │
│  /api/alpha/evolve      /api/portfolio/optimize                      │
│  /api/knowledge/search  /api/alphas  /api/stats/dashboard            │
└──┬───┬──────┬───────┬───────┬──────────┬───────┬─────────────────────┘
   │   │      │       │       │          │       │
  ┌▼──┐│  ┌──▼───┐ ┌─▼──┐ ┌─▼───┐  ┌────▼───┐ ┌─▼────┐
  │Gen ││  │Backtest│ │Score│ │Evo │  │Portfolio│ │Auto │
  │Agent││  │Engine │ │Model│ │Engine│  │Optimizer│ │Optim│
  └────┘│  └──────┘ └──────┘ └─────┘  └────────┘ └──────┘
        │
  ┌─────▼──────────┐
  │  Knowledge Base │ ← IMA OpenAPI RAG
  │  (RAG)         │
  └────────────────┘
        │
  ┌─────▼──────────┐    ┌──────────────────────┐
  │  Data Engine    │    │  Storage Layer        │
  │  Polars/NumPy   │    │  PostgreSQL │ Redis   │
  └────────────────┘    └──────────────────────┘
```

## Module Structure

```
alpha_agent/
├── data_engine/          # Market data ingestion, Polars operator computation
├── alpha_generator/      # Knowledge-driven alpha expression generation
├── evolution_engine/     # Genetic algorithm (mutation + crossover + elitism)
├── backtester/           # Vectorized backtesting with IC/Sharpe/Fitness
├── scorer/               # 5-dimension quality scoring model
├── optimizer/            # Auto-optimizer + portfolio optimization
├── knowledge_base/       # RAG with IMA OpenAPI integration
├── ml_engine/            # XGBoost/LightGBM performance prediction
├── rl_agent/             # PPO/SAC weight optimization
├── api/                  # FastAPI REST endpoints
├── common/               # Models, config, utils
├── database/             # PostgreSQL schema
├── tests/                # Unit + integration tests
├── demo.py               # End-to-end MVP demo
├── docker-compose.yml    # Full stack deployment
├── Dockerfile
├── requirements.txt
└── .env.example
```

## Tech Stack

| Layer        | Technology                                          |
| ------------ | --------------------------------------------------- |
| Backend      | Python 3.11+, FastAPI, Uvicorn                      |
| Computation  | Polars, NumPy, Pandas, Numba                        |
| ML           | PyTorch, XGBoost, LightGBM, scikit-learn            |
| RL           | Stable-Baselines3 (PPO/SAC)                         |
| Database     | PostgreSQL 16                                       |
| Cache        | Redis 7                                             |
| Vector DB    | FAISS / Milvus                                      |
| Knowledge    | IMA OpenAPI (RAG)                                   |
| Infra        | Docker, Docker Compose                              |

## Design Principles

1. **Knowledge-driven generation** — Never random formula generation. Every alpha starts from RAG-retrieved knowledge + market state analysis + structured templates.
2. **Anti-overfitting first** — Walk-forward validation, OOS testing, and complexity penalties built into scoring.
3. **Bracket-safe evolution** — Genetic operators validate expression syntax at every step.
4. **Modular and testable** — Each agent is independently testable with mock data.
5. **Production-ready** — Docker deployment, structured logging, health checks.

## Quick Start

```bash
# 1. Clone and configure
cd alpha_agent
cp .env.example .env
# Edit .env with your IMA/OpenAI keys

# 2. Run demo (no Docker needed)
python demo.py

# 3. Or deploy with Docker
docker-compose up --build

# 4. Access API
curl http://localhost:8000/health
```

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/health` | Health check |
| POST | `/api/alpha/generate` | Generate alpha expressions |
| POST | `/api/alpha/{id}/backtest` | Run backtest |
| POST | `/api/alpha/{id}/score` | Quality score |
| POST | `/api/alpha/{id}/diagnose` | Diagnose & propose fixes |
| POST | `/api/alpha/evolve` | Evolution optimization |
| POST | `/api/portfolio/optimize` | Portfolio weight optimization |
| GET | `/api/alphas` | List alphas |
| GET | `/api/knowledge/search` | Search knowledge base |
| GET | `/api/stats/dashboard` | Dashboard stats |

## Pipeline Flow

```
Generate → Backtest → Score → Rank → Optimize → Evolve → Re-test
                                              ↓
                                        Underperform?
                                              ↓
                                    Diagnose → Modify → Re-test
```
