"""
RL Agent — Reinforcement learning for alpha portfolio weight optimization.
PPO/SAC agent that adjusts alpha weights to maximize Sharpe ratio.
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

try:
    from stable_baselines3 import PPO, SAC
    from stable_baselines3.common.env_util import make_vec_env
    HAS_SB3 = True
except ImportError:
    HAS_SB3 = False
    PPO = SAC = None


class AlphaEnv:
    """Gymnasium-style environment for RL-based alpha portfolio optimization."""

    def __init__(self, n_alphas: int, historical_returns: Optional[np.ndarray] = None, seed: int = 42):
        self.n_alphas = n_alphas
        self.rng = np.random.RandomState(seed)
        self.max_steps = 252

        if historical_returns is not None:
            self.alpha_returns = historical_returns[:self.max_steps]
        else:
            self.alpha_returns = self.rng.randn(self.max_steps, n_alphas) * 0.01

        self.alpha_vol = self.rng.uniform(0.01, 0.03, n_alphas)
        self.initial_weights = np.ones(n_alphas) / n_alphas
        self.current_weights = self.initial_weights.copy()
        self.step_count = 0

    def reset(self, seed: Optional[int] = None) -> tuple[np.ndarray, dict]:
        if seed is not None:
            self.rng.seed(seed)
        self.current_weights = self.initial_weights.copy()
        self.step_count = 0
        return self._get_state(), {}

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict]:
        self.current_weights += np.tanh(action) * 0.05
        self.current_weights = np.clip(self.current_weights, 0, 0.25)
        total = self.current_weights.sum()
        if total > 0:
            self.current_weights /= total

        step_ret = self.alpha_returns[self.step_count]
        port_ret = float(np.dot(self.current_weights, step_ret))

        weight_change = float(np.sum(np.abs(np.tanh(action)) * 0.05))
        turnover_penalty = weight_change * 0.1

        port_vol = float(np.sqrt(np.dot(self.current_weights ** 2, self.alpha_vol ** 2)))
        instant_sharpe = port_ret / (port_vol + 1e-10)
        reward = instant_sharpe * np.sqrt(252) - turnover_penalty

        self.step_count += 1
        done = self.step_count >= self.max_steps

        return self._get_state(), reward, done, False, {
            "portfolio_return": port_ret,
            "weight_norm": float(np.linalg.norm(self.current_weights)),
        }

    def _get_state(self) -> np.ndarray:
        scores = self.current_weights * 10
        vol = self.alpha_vol / (np.mean(self.alpha_vol) + 1e-10)
        lookback = min(20, self.step_count)
        momentum = np.mean(self.alpha_returns[max(0, self.step_count - lookback):self.step_count], axis=0)
        return np.concatenate([scores, vol, momentum])


class RLAlphaAgent:
    """RL agent for optimizing alpha portfolio weights via PPO/SAC."""

    def __init__(self, n_alphas: int, algo: str = "PPO"):
        self.n_alphas = n_alphas
        self.algo = algo
        self.model = None

    def train(self, episodes: int = 1000, historical_returns: Optional[np.ndarray] = None) -> dict:
        if not HAS_SB3:
            logger.warning("stable-baselines3 not installed — returning equal weights")
            return {
                "status": "skipped",
                "weights": (np.ones(self.n_alphas) / self.n_alphas).tolist(),
                "reason": "Install stable-baselines3 for RL training",
            }

        logger.info("Training %s for %d episodes", self.algo, episodes)
        env = make_vec_env(lambda: AlphaEnv(self.n_alphas, historical_returns), n_envs=4)

        if self.algo == "PPO":
            self.model = PPO("MlpPolicy", env, learning_rate=3e-4, n_steps=2048,
                             batch_size=64, n_epochs=10, gamma=0.99, gae_lambda=0.95,
                             clip_range=0.2, verbose=0)
        else:
            self.model = SAC("MlpPolicy", env, learning_rate=3e-4, buffer_size=100000,
                             batch_size=256, verbose=0)

        self.model.learn(total_timesteps=episodes * 2048)

        state, _ = env.reset()
        action, _ = self.model.predict(state, deterministic=True)
        weights = np.ones(self.n_alphas) / self.n_alphas
        weights += np.tanh(action) * 0.05
        weights = np.clip(weights, 0, 0.25)
        weights /= weights.sum()

        return {"status": "trained", "weights": weights.tolist()}

    def get_weights(self, alpha_scores: list[float]) -> list[float]:
        if self.model is None:
            return [1.0 / self.n_alphas] * self.n_alphas
        state = np.array(alpha_scores, dtype=np.float32).reshape(1, -1)
        action, _ = self.model.predict(state, deterministic=True)
        weights = np.ones(self.n_alphas) / self.n_alphas
        weights += np.tanh(action.flatten()) * 0.05
        weights = np.clip(weights, 0, 0.25)
        weights /= weights.sum()
        return weights.tolist()
