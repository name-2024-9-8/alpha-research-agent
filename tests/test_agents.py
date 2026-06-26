"""Tests for the multi-agent Alpha Research Factory v2.0."""

from __future__ import annotations

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pytest

from common.models import (
    AlphaDNA,
    AlphaExpression,
    AlphaQualityScore,
    BacktestMetrics,
    BacktestRequest,
    CritiqueDimension,
    CritiqueResult,
    CritiqueVerdict,
    DataLeakageReport,
    DataLeakageType,
    DailySeries,
    MarketRegime,
    MarketState,
    MLPrediction,
    PipelineRun,
    PipelineStage,
    PipelineStatus,
    RLAction,
    RLState,
    RLReward,
    VersionAction,
)
from common.utils import estimate_complexity, validate_brackets, extract_operators


# ── Model Tests ────────────────────────────────────────────────────

class TestAlphaExpression:
    def test_create_basic(self):
        alpha = AlphaExpression(
            expression="rank(close)",
            region="USA",
            universe="USA_3000",
        )
        assert alpha.expression == "rank(close)"
        assert alpha.id is None
        assert alpha.dna is None

    def test_expression_hash(self):
        a1 = AlphaExpression(expression="rank(close)", region="USA", universe="USA_3000")
        a2 = AlphaExpression(expression="rank(close)", region="USA", universe="USA_3000")
        assert a1.expression_hash == a2.expression_hash

    def test_invalid_empty_expression(self):
        with pytest.raises(Exception):
            AlphaExpression(expression="", region="USA", universe="USA_3000")

    def test_invalid_unbalanced_parens(self):
        with pytest.raises(Exception):
            AlphaExpression(expression="rank(close", region="USA", universe="USA_3000")

    def test_to_dna(self):
        alpha = AlphaExpression(
            expression="rank(ts_delta(close, 20))",
            region="USA",
            universe="USA_3000",
            logic_explanation="Momentum signal",
        )
        dna = alpha.to_dna()
        assert isinstance(dna, AlphaDNA)
        assert "ts_delta" in dna.operator_chain
        assert "rank" in dna.operator_chain

    def test_dna_regime_suitability(self):
        alpha = AlphaExpression(
            expression="rank(ts_delta(close, 20))",
            region="USA",
            universe="USA_3000",
        )
        dna = alpha.to_dna()
        assert len(dna.regime_suitability) > 0


class TestBacktestMetrics:
    def test_is_overfit(self):
        m = BacktestMetrics(ic_ir=0.05, sharpe=2.0, train_ic_ir=0.1, test_ic_ir=0.01)
        assert m.is_overfit is True

    def test_not_overfit(self):
        m = BacktestMetrics(ic_ir=0.05, sharpe=2.0, train_ic_ir=0.05, test_ic_ir=0.04)
        assert m.is_overfit is False

    def test_is_low_quality(self):
        m = BacktestMetrics(ic_ir=0.01, sharpe=0.3)
        assert m.is_low_quality is True

    def test_is_high_turnover(self):
        m = BacktestMetrics(turnover=0.4)
        assert m.is_high_turnover is True


class TestAlphaQualityScore:
    def test_compute_grade(self):
        s = AlphaQualityScore(
            alpha_id="test",
            ic_stability=90, sharpe=85, low_correlation=80,
            turnover=85, robustness=88,
        )
        assert s.grade == "A"

    def test_compute_grade_b(self):
        s = AlphaQualityScore(
            alpha_id="test",
            ic_stability=75, sharpe=70, low_correlation=72,
            turnover=74, robustness=73,
        )
        assert s.grade == "B"


class TestMarketState:
    def test_default_regime(self):
        ms = MarketState()
        assert ms.regime == MarketRegime.SIDEWAYS

    def test_custom_regime(self):
        ms = MarketState(regime=MarketRegime.BULL, vix_level=14.5)
        assert ms.regime == MarketRegime.BULL
        assert ms.vix_level == 14.5


class TestPipelineRun:
    def test_create_run(self):
        run = PipelineRun()
        assert run.status == PipelineStatus.PENDING
        assert run.id.startswith("run_")

    def test_stage_tracking(self):
        stage = PipelineStage(name="generation")
        assert stage.status == "pending"
        assert stage.started_at is None


# ── Utility Tests ──────────────────────────────────────────────────

class TestUtils:
    def test_validate_brackets_balanced(self):
        assert validate_brackets("rank(ts_delta(close, 20))") is True
        assert validate_brackets("rank(close)") is True

    def test_validate_brackets_unbalanced(self):
        assert validate_brackets("rank(close") is False
        assert validate_brackets("rank((close))") is True

    def test_estimate_complexity(self):
        cx = estimate_complexity("rank(ts_delta(close, 20))")
        assert cx["operator_count"] >= 1
        assert cx["nesting_depth"] >= 1

    def test_extract_operators(self):
        ops = extract_operators("rank(ts_delta(close, 20))")
        assert "rank" in ops or "ts_delta" in ops


# ── Agent Tests ────────────────────────────────────────────────────

class TestMarketAnalystAgent:
    def test_analyze_default(self):
        from agents.market_analyst import MarketAnalystAgent
        analyst = MarketAnalystAgent()
        state = analyst.analyze()
        assert state.regime is not None
        assert state.computed_at is not None

    def test_analyze_bull_market(self):
        from agents.market_analyst import MarketAnalystAgent
        analyst = MarketAnalystAgent()
        state = analyst.analyze(vix=12, trend_strength=0.5)
        assert state.regime == MarketRegime.BULL

    def test_analyze_high_vol(self):
        from agents.market_analyst import MarketAnalystAgent
        analyst = MarketAnalystAgent()
        state = analyst.analyze(vix=35, trend_strength=-0.3)
        assert state.regime == MarketRegime.HIGH_VOL

    def test_detect_anomalies(self):
        from agents.market_analyst import MarketAnalystAgent
        analyst = MarketAnalystAgent()
        anomalies = analyst._detect_anomalies(vix=38, trend=0.6, vol=0.4)
        assert any("fear" in a.lower() or "strong trend" in a.lower() for a in anomalies)


class TestCriticAgent:
    def test_review_pass(self):
        from agents.critic_agent import CriticAgent
        critic = CriticAgent()
        result = critic.review(
            expression="rank(ts_delta(close, 20))",
            metrics={"ic_ir": 0.06, "sharpe": 2.0, "turnover": 0.2},
        )
        assert result.verdict in [CritiqueVerdict.APPROVE, CritiqueVerdict.CONDITIONAL_APPROVE]
        assert result.overall_score > 50

    def test_review_fail_leakage(self):
        from agents.critic_agent import CriticAgent
        critic = CriticAgent()
        result = critic.review(
            expression="rank(adj_close_t1)",
            metrics={"ic_ir": 0.08, "sharpe": 3.0, "turnover": 0.1},
        )
        # Should flag the leakage pattern
        leak_dim = next((d for d in result.dimensions if d.dimension == "data_leakage"), None)
        assert leak_dim is not None

    def test_review_overfitting(self):
        from agents.critic_agent import CriticAgent
        critic = CriticAgent()
        result = critic.review(
            expression="rank(ts_delta(close, 20))",
            metrics={"ic_ir": 0.04, "sharpe": 1.5, "turnover": 0.2, "test_ic_ir": 0.05},
            train_metrics={"ic_ir": 0.15},
        )
        overfit_dim = next((d for d in result.dimensions if d.dimension == "overfitting"), None)
        assert overfit_dim is not None
        assert overfit_dim.score < 50


class TestAlphaDoctorAgent:
    def test_diagnose_low_ic(self):
        from agents.alpha_doctor import AlphaDoctorAgent
        doctor = AlphaDoctorAgent()
        alpha = AlphaExpression(id="test", expression="rank(close)", region="USA", universe="USA_3000")
        metrics = BacktestMetrics(ic_ir=0.01, sharpe=0.3, turnover=0.4, drawdown=-0.15)
        diagnosis = doctor.diagnose(alpha, metrics)
        assert len(diagnosis["findings"]) > 0
        assert len(diagnosis["prescriptions"]) > 0

    def test_prescribe(self):
        from agents.alpha_doctor import AlphaDoctorAgent
        doctor = AlphaDoctorAgent()
        diagnosis = {
            "expression": "rank(close)",
            "prescriptions": ["increase_window", "add_decay_wrapper"],
            "findings": ["Low IC IR"],
        }
        modified = doctor.prescribe(diagnosis)
        assert modified.expression != "rank(close)"


class TestEvolutionAgent:
    def test_evolve_single_gen(self):
        from agents.evolution_agent import EvolutionAgent
        agent = EvolutionAgent(pop_size=10)
        population = [
            AlphaExpression(id=f"a{i}", expression=f"rank(ts_delta(close, {w}))", region="USA", universe="USA_3000")
            for i, w in enumerate([5, 10, 20, 30, 40, 60, 3, 7, 15, 90])
        ]
        result = agent.evolve(population, {}, {}, generations=1)
        assert result["best_alpha"] is not None
        assert len(result["generation_history"]) == 1
        assert result["mutations_applied"] + result["crossovers_applied"] >= 0

    def test_crossover_brackets(self):
        from agents.evolution_agent import EvolutionAgent
        agent = EvolutionAgent()
        result = agent._crossover_expressions(
            "rank(ts_delta(close, 20)) * rank(ts_mean(volume, 10))",
            "rank(ts_delta(open, 30)) * rank(ts_sum(turnover, 5))",
        )
        if result:
            assert validate_brackets(result)


class TestAlphaPredictor:
    def test_heuristic_prediction(self):
        from ml_engine.predictor_v2 import AlphaPredictor
        predictor = AlphaPredictor()
        pred = predictor._heuristic_prediction({
            "ic_ir": 0.05, "sharpe": 2.0, "turnover": 0.2, "drawdown": -0.05,
        })
        assert isinstance(pred, MLPrediction)
        assert 0 <= pred.success_probability <= 1
        assert pred.predicted_lifespan_days > 0


class TestAlphaEmbedder:
    def test_embed(self):
        from ml_engine.predictor_v2 import AlphaEmbedder
        alpha = AlphaExpression(expression="rank(ts_delta(close, 20))", region="USA", universe="USA_3000")
        emb = AlphaEmbedder.embed(alpha)
        assert len(emb) > 0
        # Unit vector
        norm = np.linalg.norm(emb)
        assert abs(norm - 1.0) < 1e-6

    def test_cosine_similarity_identical(self):
        from ml_engine.predictor_v2 import AlphaEmbedder
        alpha = AlphaExpression(expression="rank(close)", region="USA", universe="USA_3000")
        emb = AlphaEmbedder.embed(alpha)
        sim = AlphaEmbedder.cosine_similarity(emb, emb)
        assert abs(sim - 1.0) < 1e-6

    def test_find_duplicates(self):
        from ml_engine.predictor_v2 import AlphaEmbedder
        embs = {
            "a1": AlphaEmbedder.embed(AlphaExpression(expression="rank(close)", region="USA", universe="USA_3000")),
            "a2": AlphaEmbedder.embed(AlphaExpression(expression="rank(close)", region="USA", universe="USA_3000")),
            "a3": AlphaEmbedder.embed(AlphaExpression(expression="rank(open)", region="USA", universe="USA_3000")),
        }
        dups = AlphaEmbedder.find_duplicates(embs, threshold=0.99)
        assert len(dups) >= 1  # a1 and a2 are identical


class TestVersionControl:
    def test_commit_and_get(self):
        from system.version_control import AlphaVersionControl
        vc = AlphaVersionControl()
        alpha = AlphaExpression(id="test1", expression="rank(close)", region="USA", universe="USA_3000")
        v1 = vc.commit(alpha, "rank(close)", VersionAction.CREATE, reason="initial")
        assert v1.version == 1

        v2 = vc.commit(alpha, "rank(ts_delta(close, 20))", VersionAction.MUTATE, reason="add momentum", old_metrics={"ic_ir": 0.01}, new_metrics={"ic_ir": 0.05})
        assert v2.version == 2

        log = vc.get_log("test1")
        assert log is not None
        assert len(log.versions) == 2

    def test_rollback(self):
        from system.version_control import AlphaVersionControl
        vc = AlphaVersionControl()
        alpha = AlphaExpression(id="test2", expression="rank(close)", region="USA", universe="USA_3000")
        vc.commit(alpha, "rank(close)", VersionAction.CREATE)
        vc.commit(alpha, "rank(ts_delta(close, 20))", VersionAction.MUTATE)

        rolled = vc.rollback("test2", 1)
        assert rolled is not None
        assert rolled.action == VersionAction.ROLLBACK


class TestEnhancedKnowledgeBase:
    def test_add_and_search(self):
        from knowledge_base.enhanced_kb import EnhancedKnowledgeBase
        kb = EnhancedKnowledgeBase()
        kb.add_doc(type("KDoc", (), {
            "doc_id": "d1", "title": "Momentum Strategies",
            "content": "Momentum factors show persistence in bull markets",
            "similarity": 0.0, "category": "momentum", "metadata": {},
        })())
        results = kb.search("momentum")
        assert len(results) > 0

    def test_record_success_and_failure(self):
        from knowledge_base.enhanced_kb import EnhancedKnowledgeBase
        kb = EnhancedKnowledgeBase()
        kb.record_success("a1", "rank(close)", {"ic_ir": 0.06, "sharpe": 2.0}, "bull")
        kb.record_failure("a2", "rank(open)", ["low IC", "high turnover"], {"ic_ir": 0.005})
        stats = kb.get_memory_stats()
        assert stats["total_memories"] == 2


class TestDataLeakageDetector:
    def test_no_leakage(self):
        from agents.critic_agent import DataLeakageDetector
        report = DataLeakageDetector.detect("rank(ts_delta(close, 20))")
        assert report.type == DataLeakageType.NONE

    def test_lookahead_detection(self):
        from agents.critic_agent import DataLeakageDetector
        report = DataLeakageDetector.detect("rank(adj_close_forward)")
        assert report.severity != "none"


class TestFeatureStore:
    def test_compute_returns(self):
        import polars as pl
        from data_engine.feature_store import FeatureStore
        df = pl.DataFrame({
            "date": ["2024-01-01"] * 3 + ["2024-01-02"] * 3,
            "symbol": ["A", "B", "C"] * 2,
            "close": [100.0, 200.0, 150.0, 102.0, 198.0, 155.0],
            "volume": [1000, 2000, 1500, 1100, 1900, 1600],
        }).with_columns(pl.col("date").str.to_date())
        result = FeatureStore.compute_batch(df, ["returns"])
        assert "returns" in result.columns
        assert result.select(pl.col("returns").drop_nulls()).shape[0] > 0


class TestBacktestAgent:
    def test_run_basic(self):
        from agents.backtest_agent import BacktestAgent
        engine = BacktestAgent()
        req = BacktestRequest(
            alpha_id="test",
            expression="rank(close)",
            start_date="2020-01-01",
            end_date="2024-12-31",
        )
        result = engine.run(req)
        assert result.result is not None
        assert result.result.metrics is not None


class TestPortfolioAgent:
    def test_optimize_equal_weight(self):
        from agents.portfolio_agent import PortfolioAgent
        from common.models import PortfolioConfig, PortfolioMethod
        agent = PortfolioAgent()
        config = PortfolioConfig(alphas=["a1", "a2", "a3"], method=PortfolioMethod.IC_WEIGHTED)
        result = agent.optimize(
            alpha_ids=["a1", "a2", "a3"],
            backtest_results={},
            config=config,
        )
        assert "allocation" in result
        total_weight = sum(result["allocation"].values())
        assert total_weight > 0


class TestRLAgent:
    def test_train_short(self):
        from agents.rl_agent import RLPPOAgent
        agent = RLPPOAgent(n_alphas=3)
        result = agent.train(n_episodes=5, alpha_metrics=[
            {"sharpe": 1.5, "ic_ir": 0.04, "turnover": 0.2},
            {"sharpe": 2.0, "ic_ir": 0.06, "turnover": 0.15},
            {"sharpe": 0.5, "ic_ir": 0.01, "turnover": 0.4},
        ])
        assert "final_sharpe" in result
        assert len(result["training_log"]) > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
