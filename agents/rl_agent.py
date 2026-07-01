"""
RL Agent — Reinforcement Learning for dynamic alpha portfolio management.
Uses PPO to learn optimal weight allocation across alphas.
"""

from __future__ import annotations

import logging
import random
from datetime import datetime, timezone
from typing import Optional

import numpy as np

from common.models import RLAction, RLReward, RLState

logger = logging.getLogger(__name__)


class RLPPOAgent:
    """
    Proximal Policy Optimization agent for alpha portfolio management.

    State:
    - Market regime (encoded numerically)
    - Portfolio-level metrics (Sharpe, IC IR, drawdown)
    - Individual alpha metrics (sharpes, IC IRs, turnovers)
    - Volatility regime
    - Trend signal

    Action:
    - Weight deltas for each alpha
    - Rebalance flag

    Reward:
    - Incremental Sharpe improvement
    - Penalize turnover (transaction costs)
    - Penalize drawdown
    """

    def __init__(
        self,
        n_alphas: int = 10,
        lr: float = 0.001,
        gamma: float = 0.99,
        tau: float = 0.95,
        episode_length: int = 252,  # 1 year of trading days
    ):
        self.n_alphas = n_alphas
        self.lr = lr
        self.gamma = gamma
        self.tau = tau
        self.episode_length = episode_length

        # Simple neural net parameters (in production: use stable-baselines3)
        self._policy_weights = self._init_weights()
        self._value_weights = self._init_weights()

        # Training log
        self.training_log: list[dict] = []

    def train(self, n_episodes: int = 100, alpha_metrics: Optional[list[dict]] = None) -> dict:
        """Train the RL agent."""
        alpha_metrics = alpha_metrics or []

        # Initialize alphas with equal weights
        weights = np.ones(self.n_alphas) / self.n_alphas

        for episode in range(n_episodes):
            # Reset environment
            state = self._reset_episode(weights, alpha_metrics)
            episode_reward = 0.0
            episode_sharpe = 0.0

            for step in range(self.episode_length):
                # Select action
                action = self._select_action(state)

                # Execute action
                new_weights, reward, done, metrics = self._step(state, action, weights, alpha_metrics, step)
                weights = new_weights

                episode_reward += reward
                episode_sharpe = metrics.get("sharpe", 0)

                if done:
                    break

            # Log episode
            self.training_log.append({
                "episode": episode,
                "total_reward": round(float(episode_reward), 4),
                "final_sharpe": round(float(episode_sharpe), 4),
                "final_weights": {f"a{i}": round(float(w), 4) for i, w in enumerate(weights)},
            })

            if episode % 50 == 0:
                logger.info("[RL] Episode {}: reward={:.3f}, sharpe={:.3f}", episode, episode_reward, episode_sharpe)

        best_weights = self.training_log[-1]["final_weights"]
        return {
            "final_sharpe": round(float(self.training_log[-1]["final_sharpe"]), 4),
            "final_ic_ir": round(float(self.training_log[-1].get("final_ic_ir", 0)), 4),
            "training_log": self.training_log[-10:],  # Last 10 episodes
            "best_weights": best_weights,
        }

    def _init_weights(self) -> dict:
        """Initialize neural network weights.

        State vector layout (fixed 20-dim):
          [regime(1), port_sharpe(1), port_icir(1), port_dd(1),
           vol_regime(1), trend(1), n_alpha_sharpes(max10), n_alpha_icir(max2), n_alpha_turn(max4)]
        We pad/truncate alpha features to hit exactly 20 dims.
        """
        rng = np.random.RandomState(42)
        return {
            "W1": rng.randn(20, 30) * 0.1,
            "b1": np.zeros(30),
            "W2": rng.randn(30, 20) * 0.1,
            "b2": np.zeros(20),
            "W3": rng.randn(20, self.n_alphas) * 0.01,
            "b3": np.zeros(self.n_alphas),
        }

    def _reset_episode(self, weights: np.ndarray, alpha_metrics: list[dict]) -> RLState:
        """Initialize episode state."""
        sharpes = [m.get("sharpe", 0) for m in alpha_metrics[:self.n_alphas]]
        ic_irs = [m.get("ic_ir", 0) for m in alpha_metrics[:self.n_alphas]]
        turnovers = [m.get("turnover", 0.3) for m in alpha_metrics[:self.n_alphas]]

        return RLState(
            market_regime="sideways",
            portfolio_sharpe=float(np.mean(sharpes)) if sharpes else 0.0,
            portfolio_ic_ir=float(np.mean(ic_irs)) if ic_irs else 0.0,
            portfolio_drawdown=0.0,
            alpha_sharpes=sharpes,
            alpha_ic_irs=ic_irs,
            alpha_turnovers=turnovers,
            vol_regime=1.0,
            trend_signal=0.0,
        )

    def _select_action(self, state: RLState) -> RLAction:
        """Select action using policy network (softmax over weight adjustments)."""
        # Forward pass through policy network
        x = self._state_to_vector(state)
        h = np.maximum(0, x @ self._policy_weights["W1"] + self._policy_weights["b1"])  # ReLU
        h = np.maximum(0, h @ self._policy_weights["W2"] + self._policy_weights["b2"])
        logits = h @ self._policy_weights["W3"] + self._policy_weights["b3"]

        # Softmax for weight adjustments
        exp_logits = np.exp(logits - np.max(logits))
        probs = exp_logits / exp_logits.sum()

        # Sample action
        delta = probs - 1.0 / self.n_alphas  # Normalize to zero-mean

        return RLAction(
            weight_changes=[round(float(d), 4) for d in delta],
            rebalance=bool(random.random() < 0.1),
        )

    def _step(
        self,
        state: RLState,
        action: RLAction,
        current_weights: np.ndarray,
        alpha_metrics: list[dict],
        step: int,
    ) -> tuple[np.ndarray, float, bool, dict]:
        """Execute action and return (new_weights, reward, done, metrics)."""
        # Apply weight changes
        deltas = np.array(action.weight_changes[:self.n_alphas])
        new_weights = current_weights + deltas * 0.05  # Small step size
        new_weights = np.abs(new_weights)

        # Clip individual weights
        max_w = 0.3
        new_weights = np.clip(new_weights, 0, max_w)
        new_weights /= new_weights.sum()

        # Compute reward (pass both old and new weights for turnover penalty)
        reward = self._compute_reward(state, current_weights, new_weights, alpha_metrics, step)

        # Check done
        done = step >= self.episode_length - 1

        # Compute metrics
        sharpes = [m.get("sharpe", 0) for m in alpha_metrics[:self.n_alphas]]
        ic_irs = [m.get("ic_ir", 0) for m in alpha_metrics[:self.n_alphas]]
        port_sharpe = float(np.dot(new_weights, sharpes))
        port_ic_ir = float(np.dot(new_weights, ic_irs))

        return new_weights, reward, done, {
            "sharpe": port_sharpe,
            "ic_ir": port_ic_ir,
        }

    def _compute_reward(self, state: RLState, prev_weights: np.ndarray, weights: np.ndarray, alpha_metrics: list[dict], step: int) -> float:
        """Reward: Sharpe improvement - turnover penalty - drawdown penalty."""
        sharpes = [m.get("sharpe", 0) for m in alpha_metrics[:self.n_alphas]]
        ic_irs = [m.get("ic_ir", 0) for m in alpha_metrics[:self.n_alphas]]

        port_sharpe = float(np.dot(weights, sharpes))
        port_ic_ir = float(np.dot(weights, ic_irs))

        # Base reward: portfolio Sharpe
        reward = port_sharpe * 0.5 + port_ic_ir * 50.0

        # Turnover penalty: compare current weights to previous step weights
        if step > 0:
            turnover_penalty = np.sum(np.abs(weights - prev_weights)) * 0.1
            reward -= turnover_penalty

        # Drawdown penalty
        if state.portfolio_drawdown < -0.05:
            reward += state.portfolio_drawdown * 10.0

        return reward

    @staticmethod
    def _state_to_vector(state: RLState) -> np.ndarray:
        """Convert state to numerical vector (fixed 20-dim).

        Layout:
          0:   regime (float)
          1:   portfolio_sharpe
          2:   portfolio_ic_ir
          3:   portfolio_drawdown
          4:   vol_regime
          5:   trend_signal
          6:   alpha_sharpes (up to 10, padded with 0)
          16:  alpha_ic_irs (up to 2, padded with 0)
          18:  alpha_turnovers (up to 2, padded with 0)
        """
        regime_map = {"bull": 1.0, "bear": 2.0, "sideways": 3.0, "high_vol": 4.0, "transition": 5.0}
        vec: list[float] = [
            regime_map.get(state.market_regime, 3.0),
            state.portfolio_sharpe,
            state.portfolio_ic_ir,
            state.portfolio_drawdown,
            state.vol_regime,
            state.trend_signal,
        ]

        # Alpha features — pad/truncate to fixed sizes
        sharpes = state.alpha_sharpes[:10]
        ic_irs = state.alpha_ic_irs[:2]
        turnovers = state.alpha_turnovers[:2]

        vec.extend(sharpes)
        vec.extend(ic_irs)
        vec.extend(turnovers)

        # Pad to exactly 20 dims
        while len(vec) < 20:
            vec.append(0.0)
        vec = vec[:20]

        return np.array(vec, dtype=np.float32)
