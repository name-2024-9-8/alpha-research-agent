"""
ML Engine — Alpha Quality Predictor and Alpha Embedding system.
Uses LightGBM to predict future alpha quality from historical features.
Generates embeddings for alpha clustering and deduplication.
"""

from __future__ import annotations

import logging
import re
from datetime import datetime, timezone
from typing import Optional

import numpy as np

from common.models import AlphaExpression, MLPrediction

logger = logging.getLogger(__name__)


class AlphaPredictor:
    """
    Predicts future alpha quality using ML model.

    Input features:
    - Historical IC IR, Sharpe, turnover, drawdown
    - Expression complexity (operator count, nesting depth)
    - Feature set (which price/volume/turnover features used)
    - Market regime at generation time
    - Time since creation

    Predicts:
    - Future IC IR
    - Future Sharpe
    - Expected lifespan (days until IC IR drops below 0.02)
    - Success probability (0-1)
    """

    def __init__(self, model_path: str = "./models/alpha_predictor.pkl"):
        self.model_path = model_path
        self._model = None
        self._trained = False
        self._load_model()

    def _load_model(self) -> None:
        """Attempt to load a trained model from disk."""
        import pickle
        from pathlib import Path
        model_file = Path(self.model_path)
        if model_file.exists():
            try:
                with open(model_file, "rb") as f:
                    self._model = pickle.load(f)
                self._trained = True
                logger.info("Loaded ML model from %s", self.model_path)
            except Exception as e:
                logger.warning("Failed to load model from %s: %s. Using heuristic fallback.", self.model_path, e)
                self._model = None
                self._trained = False
        else:
            logger.debug("No trained model found at %s, using heuristic fallback.", self.model_path)

    def train(self, training_data: list[dict]) -> None:
        """
        Train the ML model on historical alpha data.

        Args:
            training_data: List of dicts with keys:
                features (dict), ic_ir (float), sharpe (float),
                lifespan_days (int), success_probability (float)
        """
        if not training_data:
            logger.warning("No training data provided")
            return

        feature_names = [
            "ic_ir", "sharpe", "turnover", "drawdown", "win_rate", "fitness",
            "operator_count", "nesting_depth", "has_rank", "has_ts_delta",
            "has_ts_std", "has_decay", "has_volume", "days_since_creation", "version",
        ]

        X = []
        y = []
        for item in training_data:
            feats = item.get("features", {})
            row = [feats.get(fn, 0.0) for fn in feature_names]
            target = [
                item.get("ic_ir", 0.0),
                item.get("sharpe", 0.0),
                min(item.get("lifespan_days", 180), 730),
                item.get("success_probability", 0.5),
            ]
            X.append(row)
            y.append(target)

        try:
            from sklearn.ensemble import GradientBoostingRegressor
            self._model = GradientBoostingRegressor(
                n_estimators=100, max_depth=4, learning_rate=0.1,
                random_state=42, validation_fraction=0.1,
            )
            self._model.fit(X, y)
            self._trained = True

            # Persist model
            from pathlib import Path
            Path(self.model_path).parent.mkdir(parents=True, exist_ok=True)
            with open(self.model_path, "wb") as f:
                pickle.dump(self._model, f)
            logger.info("Trained and saved ML model to %s", self.model_path)
        except Exception as e:
            logger.error("Model training failed: %s. Using heuristic fallback.", e)
            self._model = None
            self._trained = False

    def predict(self, alpha: AlphaExpression, backtest_metrics: dict) -> MLPrediction:
        """Predict future quality of an alpha."""
        features = self._extract_features(alpha, backtest_metrics)
        features_vec = np.array([features])

        if self._model is not None and self._trained:
            pred = self._model.predict(features_vec)[0]
            return self._interpret_prediction(pred, features)

        # Fallback: heuristic prediction
        return self._heuristic_prediction(backtest_metrics)

    def predict_batch(self, alphas: list[AlphaExpression], backtests: dict) -> dict[str, MLPrediction]:
        """Predict quality for a batch of alphas."""
        results = {}
        for a in alphas:
            bt = backtests.get(a.id)
            if bt:
                metrics_dict = bt.metrics.model_dump() if hasattr(bt, 'metrics') else bt
                pred = self.predict(a, metrics_dict)
                results[a.id or ""] = pred
        return results

    def _extract_features(self, alpha: AlphaExpression, metrics: dict) -> dict:
        """Extract feature vector from alpha and metrics."""
        expr = alpha.expression
        ops = re.findall(r'\w+\(', expr)
        nesting = expr.count("((")

        return {
            # Performance features
            "ic_ir": abs(metrics.get("ic_ir", 0)),
            "sharpe": abs(metrics.get("sharpe", 0)),
            "turnover": metrics.get("turnover", 0.3),
            "drawdown": abs(metrics.get("drawdown", 0)),
            "win_rate": metrics.get("win_rate", 0.5),
            "fitness": metrics.get("fitness", 0),

            # Expression features
            "operator_count": len(ops),
            "nesting_depth": nesting,
            "has_rank": 1.0 if "rank(" in expr.lower() else 0.0,
            "has_ts_delta": 1.0 if "ts_delta" in expr.lower() else 0.0,
            "has_ts_std": 1.0 if "ts_std_dev" in expr.lower() else 0.0,
            "has_decay": 1.0 if "ts_decay" in expr.lower() else 0.0,
            "has_volume": 1.0 if "volume" in expr.lower() else 0.0,

            # Time features
            "days_since_creation": 0,  # Will be updated when alpha ages
            "version": alpha.version or 1,
        }

    def _interpret_prediction(self, pred: np.ndarray, features: dict) -> MLPrediction:
        """Interpret model output into prediction fields."""
        # Assuming model outputs: [predicted_ic_ir, predicted_sharpe, lifespan_days, success_prob]
        return MLPrediction(
            predicted_ic_ir=round(float(pred[0]), 6),
            predicted_sharpe=round(float(pred[1]), 6),
            predicted_lifespan_days=int(float(pred[2])),
            success_probability=round(float(pred[3]), 4),
            model_version="v1",
        )

    def _heuristic_prediction(self, metrics: dict) -> MLPrediction:
        """Heuristic fallback when model is not trained."""
        ic_ir = abs(metrics.get("ic_ir", 0))
        sharpe = abs(metrics.get("sharpe", 0))
        turnover = metrics.get("turnover", 0.3)
        drawdown = abs(metrics.get("drawdown", 0))

        # Success probability based on current metrics
        success_prob = min(1.0, max(0.0,
            ic_ir * 50 + sharpe * 0.1 - turnover * 20 - drawdown * 10
        ))

        # Lifespan estimation
        if ic_ir > 0.06:
            lifespan = 365 + int((ic_ir - 0.06) * 10000)
        elif ic_ir > 0.03:
            lifespan = 180 + int((ic_ir - 0.03) * 3000)
        else:
            lifespan = max(30, int(ic_ir * 3000))

        return MLPrediction(
            predicted_ic_ir=round(ic_ir * 0.8, 6),  # Expect slight decay
            predicted_sharpe=round(sharpe * 0.85, 6),
            predicted_lifespan_days=lifespan,
            success_probability=round(success_prob, 4),
            model_version="heuristic",
        )


class AlphaEmbedder:
    """
    Generates numerical embeddings for alphas for:
    - Similarity search
    - Clustering
    - Deduplication
    - Diversity measurement
    """

    @staticmethod
    def embed(alpha: AlphaExpression) -> list[float]:
        """Generate a fixed-dimensional embedding for an alpha expression."""
        expr = alpha.expression.lower()

        # Feature 1: Operator fingerprint (one-hot for each operator type)
        operators = [
            "rank", "ts_delta", "ts_mean", "ts_std_dev", "ts_sum",
            "ts_min", "ts_max", "ts_zscore", "ts_ir", "ts_decay_linear",
            "ts_skewness", "scale", "sign", "abs", "group_rank",
        ]
        op_fingerprint = [1.0 if op in expr else 0.0 for op in operators]

        # Feature 2: Complexity features
        nesting = expr.count("((")
        op_count = len(re.findall(r'\w+\(', expr))
        param_count = len(re.findall(r'\b\d{1,3}\b', expr))

        # Feature 3: Feature usage fingerprint
        features = ["close", "open", "high", "low", "volume", "returns", "turnover"]
        feat_fingerprint = [1.0 if f in expr else 0.0 for f in features]

        # Feature 4: Structural features
        has_negation = 1.0 if expr.startswith("-") or "-1 *" in expr else 0.0
        has_division = 1.0 if "/" in expr else 0.0
        has_multiplication = 1.0 if "*" in expr else 0.0

        # Combine into embedding vector
        embedding = op_fingerprint + [nesting, op_count, param_count] + feat_fingerprint + [has_negation, has_division, has_multiplication]

        # Normalize to unit vector
        norm = np.linalg.norm(embedding)
        if norm > 0:
            embedding = [e / norm for e in embedding]

        return embedding

    @staticmethod
    def cosine_similarity(emb_a: list[float], emb_b: list[float]) -> float:
        """Compute cosine similarity between two embeddings."""
        a = np.array(emb_a)
        b = np.array(emb_b)
        norm_a = np.linalg.norm(a)
        norm_b = np.linalg.norm(b)
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return float(a @ b / (norm_a * norm_b))

    @staticmethod
    def find_duplicates(embeddings: dict[str, list[float]], threshold: float = 0.95) -> list[list[str]]:
        """Find groups of near-duplicate alphas."""
        ids = list(embeddings.keys())
        duplicates = []
        used = set()

        for i in range(len(ids)):
            if ids[i] in used:
                continue
            group = [ids[i]]
            for j in range(i + 1, len(ids)):
                if AlphaEmbedder.cosine_similarity(embeddings[ids[i]], embeddings[ids[j]]) > threshold:
                    group.append(ids[j])
                    used.add(ids[j])
            if len(group) > 1:
                duplicates.append(group)

        return duplicates
