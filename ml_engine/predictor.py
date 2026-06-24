"""
ML Engine — Alpha performance prediction + model training pipeline.
Includes feature extraction, training, evaluation, and model management.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Optional

import numpy as np

try:
    import xgboost as xgb
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

try:
    import lightgbm as lgb
    HAS_LGB = True
except ImportError:
    HAS_LGB = False

logger = logging.getLogger(__name__)


class AlphaFeatureExtractor:
    """Extract fixed-length feature vectors from alpha expressions."""

    FEATURE_NAMES = [
        "length", "op_count", "nesting_depth", "numeric_params",
        "has_rank", "has_ts_delta", "has_ts_std", "has_volume",
        "has_momentum", "has_reversal", "has_decay", "complexity_score",
        "has_zscore", "has_ir", "has_group", "has_scale",
        "has_skewness", "has_kurtosis", "has_sum", "has_mean",
    ]

    def extract(self, expression: str) -> np.ndarray:
        """Extract 20-dimensional feature vector."""
        feats = []
        feats.append(len(expression))
        feats.append(len(re.findall(r'ts_|group_|rank|scale', expression)))
        feats.append(expression.count('(') - expression.count(')'))
        feats.append(len(re.findall(r'\b\d+\b', expression)))
        feats.append(1 if 'rank' in expression else 0)
        feats.append(1 if 'ts_delta' in expression else 0)
        feats.append(1 if 'ts_std_dev' in expression else 0)
        feats.append(1 if 'volume' in expression else 0)
        feats.append(1 if 'ts_rank' in expression or 'momentum' in expression.lower() else 0)
        feats.append(1 if '-ts_delta' in expression or ('-' in expression and 'reversal' in expression.lower()) else 0)
        feats.append(1 if 'ts_decay' in expression else 0)
        feats.append(min(expression.count('('), 15))
        feats.append(1 if 'ts_zscore' in expression else 0)
        feats.append(1 if 'ts_ir' in expression else 0)
        feats.append(1 if 'group_' in expression else 0)
        feats.append(1 if 'scale(' in expression else 0)
        feats.append(1 if 'ts_skewness' in expression else 0)
        feats.append(1 if 'ts_kurtosis' in expression else 0)
        feats.append(1 if 'ts_sum' in expression else 0)
        feats.append(1 if 'ts_mean' in expression else 0)
        return np.array(feats, dtype=np.float64).reshape(1, -1)

    def extract_batch(self, expressions: list[str]) -> np.ndarray:
        """Extract features for multiple expressions at once."""
        return np.vstack([self.extract(e) for e in expressions])


class AlphaPerformancePredictor:
    """
    Predicts whether a new alpha will perform well.

    Training pipeline:
      1. Extract features from historical alpha expressions
      2. Label based on backtest IC_IR > threshold
      3. Train XGBoost/LightGBM classifier
      4. Evaluate with cross-validation
      5. Save/load model
    """

    FEATURE_NAMES = AlphaFeatureExtractor.FEATURE_NAMES

    def __init__(self, model_type: str = "xgboost", threshold: float = 0.05):
        self.model_type = model_type
        self.threshold = threshold  # IC_IR threshold for "good" label
        self.model = None
        self.fitted = False
        self.extractor = AlphaFeatureExtractor()

    def train(
        self,
        expressions: list[str],
        ic_ir_values: list[float],
        sample_weight: Optional[np.ndarray] = None,
    ) -> dict:
        """
        Train the performance prediction model.

        Args:
            expressions: Alpha expression strings
            ic_ir_values: Historical IC_IR for each expression
            sample_weight: Optional per-sample weights
        """
        logger.info("Training %s with %d samples (threshold=%.4f)",
                     self.model_type, len(ic_ir_values), self.threshold)

        X = self.extractor.extract_batch(expressions)
        y = np.array([1 if v >= self.threshold else 0 for v in ic_ir_values])

        logger.info("Label distribution: good=%d, bad=%d", int(y.sum()), len(y) - int(y.sum()))

        if self.model_type == "xgboost" and HAS_XGB:
            self.model = xgb.XGBClassifier(
                n_estimators=300, max_depth=6, learning_rate=0.05,
                subsample=0.8, colsample_bytree=0.8,
                eval_metric="logloss", random_state=42,
                class_weight="balanced" if y.sum() > 0 and y.sum() < len(y) else None,
            )
            self.model.fit(X, y, sample_weight=sample_weight, eval_set=[(X, y)], verbose=False)
            self.fitted = True
        elif self.model_type == "lightgbm" and HAS_LGB:
            self.model = lgb.LGBMClassifier(
                n_estimators=300, max_depth=6, learning_rate=0.05,
                subsample=0.8, colsample_bytree=0.8, random_state=42,
                class_weight="balanced" if y.sum() > 0 and y.sum() < len(y) else None,
            )
            self.model.fit(X, y, sample_weight=sample_weight)
            self.fitted = True
        else:
            logger.warning("No ML library available — using heuristic baseline")
            self.fitted = False

        return {
            "status": "trained",
            "model_type": self.model_type,
            "n_samples": len(y),
            "positive_ratio": float(y.mean()),
        }

    def predict(self, X: np.ndarray) -> dict:
        """Predict performance probability for each sample."""
        if self.model is None or not self.fitted:
            return self._heuristic_predict(X)

        probs = self.model.predict_proba(X)[:, 1]
        preds = self.model.predict(X)
        return {
            "probabilities": probs.tolist(),
            "predictions": preds.tolist(),
            "method": self.model_type,
        }

    def _heuristic_predict(self, X: np.ndarray) -> dict:
        probs = np.full(X.shape[0], 0.5)
        for i, row in enumerate(X):
            if row[0] < 30:
                probs[i] += 0.05
            if row[1] < 4:
                probs[i] += 0.05
            if row[4] > 0:
                probs[i] += 0.05
            if row[5] > 0:
                probs[i] += 0.05
        return {
            "probabilities": probs.tolist(),
            "predictions": (probs > 0.5).astype(int).tolist(),
            "method": "heuristic",
        }

    def feature_importance(self) -> dict:
        """Get feature importance scores."""
        if self.model is None or not self.fitted:
            return {}
        if self.model_type == "xgboost" and HAS_XGB:
            importances = self.model.feature_importances_
        else:
            importances = self.model.booster_.feature_importance(importance_type="gain")
        return dict(zip(self.FEATURE_NAMES, importances.tolist()))

    def evaluate(self, X: np.ndarray, y: np.ndarray) -> dict:
        """Evaluate model on held-out data."""
        if self.model is None or not self.fitted:
            return {"status": "skipped", "reason": "model not fitted"}

        preds = self.model.predict(X)
        probs = self.model.predict_proba(X)[:, 1]

        from sklearn.metrics import (
            accuracy_score, precision_score, recall_score,
            f1_score, roc_auc_score, classification_report,
        )
        return {
            "accuracy": float(accuracy_score(y, preds)),
            "precision": float(precision_score(y, preds, zero_division=0)),
            "recall": float(recall_score(y, preds, zero_division=0)),
            "f1": float(f1_score(y, preds, zero_division=0)),
            "roc_auc": float(roc_auc_score(y, probs)) if len(np.unique(y)) > 1 else 0.0,
            "classification_report": str(classification_report(y, preds)),
        }

    def save(self, path: str):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        if self.model and self.fitted:
            if self.model_type == "xgboost" and HAS_XGB:
                self.model.save_model(str(path))
            elif self.model_type == "lightgbm" and HAS_LGB:
                self.model.booster_.save_model(str(path))

        # Save metadata
        meta = {
            "model_type": self.model_type,
            "threshold": self.threshold,
            "fitted": self.fitted,
            "feature_names": self.FEATURE_NAMES,
        }
        with open(str(path) + ".meta.json", "w") as f:
            json.dump(meta, f)
        logger.info("Model saved to %s", path)

    def load(self, path: str):
        path = Path(path)
        # Load metadata
        meta_path = str(path) + ".meta.json"
        if path.exists():
            if self.model_type == "xgboost" and HAS_XGB:
                self.model = xgb.XGBClassifier()
                self.model.load_model(str(path))
            elif self.model_type == "lightgbm" and HAS_LGB:
                self.model = lgb.LGBMClassifier()
                self.model.booster_ = lgb.Booster(model_file=str(path))
            self.fitted = True
        elif meta_path and Path(meta_path).exists():
            with open(meta_path) as f:
                meta = json.load(f)
            logger.info("Loaded metadata: %s", meta)
        else:
            logger.error("Model file not found: %s", path)
