"""
Configuration for the Alpha Research Agent Platform.
Loads from environment variables + .env file via Pydantic Settings.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

from pydantic import Field
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    # ── General ──────────────────────────────────────────────────
    app_name: str = "Alpha Research Agent"
    debug: bool = False
    api_workers: int = 4

    # ── Database ──────────────────────────────────────────────────
    postgres_host: str = "localhost"
    postgres_port: int = 5432
    postgres_db: str = "alpha_agent"
    postgres_user: str = "alpha"
    postgres_password: str = ""  # Must be set via environment variable

    @property
    def postgres_url(self) -> str:
        return (
            f"postgresql://{self.postgres_user}:{self.postgres_password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )

    @property
    def postgres_async_url(self) -> str:
        return (
            f"postgresql+asyncpg://{self.postgres_user}:{self.postgres_password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )

    # ── Redis / Task Queue ───────────────────────────────────────
    redis_url: str = "redis://localhost:6379/0"
    celery_broker_url: Optional[str] = None

    # ── IMA OpenAPI (Knowledge Base) ─────────────────────────────
    ima_client_id: str = ""
    ima_api_key: str = ""
    ima_knowledge_base_id: str = ""

    # ── WorldQuant Brain API ─────────────────────────────────────
    wqb_base_url: str = "https://api.worldquantbrain.com"
    wqb_token: str = ""

    # ── Vector DB ────────────────────────────────────────────────
    vector_db_provider: str = "faiss"
    faiss_index_path: str = "./data/faiss_alpha_index"
    milvus_uri: str = "http://localhost:19530"
    embedding_dim: int = 768

    # ── LLM ──────────────────────────────────────────────────────
    llm_provider: str = "openai"
    llm_model: str = "claude-sonnet-4-6"
    llm_api_key: str = ""
    llm_base_url: Optional[str] = None
    llm_temperature: float = 0.3
    llm_max_tokens: int = 2048

    # ── ML / RL ──────────────────────────────────────────────────
    ml_device: str = "cpu"
    rl_algo: str = "PPO"
    rl_training_episodes: int = 1000
    rl_gamma: float = 0.99
    rl_tau: float = 0.95

    # ── Storage ──────────────────────────────────────────────────
    data_dir: str = "./data"
    model_dir: str = "./models"
    log_dir: str = "./logs"

    # ── Backtesting Defaults ─────────────────────────────────────
    bt_start_date: str = "2015-01-01"
    bt_end_date: str = "2024-12-31"
    bt_universe_default: str = "USA_3000"
    bt_commission: float = 0.001
    bt_slippage: float = 0.001
    bt_warmup_days: int = 20

    # ── Evolution Engine Defaults ────────────────────────────────
    evol_pop_size: int = 50
    evol_generations: int = 20
    evol_mutation_rate: float = 0.3
    evol_crossover_rate: float = 0.4
    evol_elitism_count: int = 5
    evol_tournament_size: int = 3

    # ── Scoring Weights ──────────────────────────────────────────
    score_ic_weight: float = 0.30
    score_sharpe_weight: float = 0.20
    score_corr_weight: float = 0.20
    score_turnover_weight: float = 0.15
    score_robustness_weight: float = 0.15

    # ── Security ──────────────────────────────────────────────────
    api_key: str = "dev-key-change-in-production"  # API key for authentication
    secret_key: str = ""  # Must be set via environment variable (e.g., pyJWT signing key)
    cors_origins: list[str] = ["http://localhost:3000"]

    # ── API Server ────────────────────────────────────────────────
    api_host: str = ""
    api_port: int = 8888
    api_workers: int = 4

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8"}


# Singleton
settings = Settings()


def get_settings() -> Settings:
    return settings
