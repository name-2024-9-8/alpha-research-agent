"""
Validate that backtest metrics meaningfully differentiate between alpha expressions
on real data vs synthetic (random walk) data.

Usage:
    python scripts/validate_backtest_quality.py
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import numpy as np
import polars as pl

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from backtester.engine import BacktestEngine
from common.models import BacktestRequest

# Alpha expressions spanning different strategies — all supported by the backtester engine
ALPHA_EXPRESSIONS = [
    # Baseline: pure rank(close) — should have near-zero IC on random walk, may show structure on real data
    ("rank_close", "rank(close)"),
    # Momentum strategies (using supported operators)
    ("momentum_5d", "ts_decay_linear(ts_delta(close, 5), 5)"),
    ("momentum_20d", "ts_decay_linear(ts_delta(close, 20), 10)"),
    # Mean reversion
    ("reversal_5d", "-ts_delta(close, 5) / close"),
    ("reversal_20d", "-ts_delta(close, 20) / close"),
    # Volume-price interaction
    ("volume_momentum", "ts_mean(volume, 20) / ts_mean(volume, 5) * ts_delta(close, 5) / close"),
    # Low volatility
    ("low_vol", "-ts_std_dev(returns, 20)"),
    # RSI-based reversal
    ("rsi_reversal", "-ts_delta(rsi, 5)"),
    # MACD signal
    ("macd_signal", "ts_delta(macd, 5)"),
    # Bollinger bounce
    ("bollinger_bounce", "ts_delta(close - bollinger_lower, 1)"),
    # Z-score mean reversion
    ("zscore_reversal", "-ts_delta(zscore, 5)"),
    # Volume ratio momentum
    ("vol_ratio_mom", "volume_ratio * ts_delta(close, 5)"),
    # Combined momentum + volatility
    ("mom_vol_combo", "ts_decay_linear(ts_delta(close, 20), 10) / ts_std_dev(returns, 20)"),
]


def run_backtest(engine: BacktestEngine, expression: str, data_source: str, **kwargs) -> dict:
    """Run a single backtest and return metrics as dict."""
    req = BacktestRequest(
        alpha_id="test",
        expression=expression,
        start_date="2020-01-01",
        end_date="2024-12-31",
        data_source=data_source,
        **kwargs,
    )
    resp = engine.run(req)
    m = resp.result.metrics
    return {
        "ic_mean": m.ic_mean,
        "ic_ir": m.ic_ir,
        "rank_ic_mean": m.rank_ic_mean,
        "rank_ic_ir": m.rank_ic_ir,
        "sharpe": m.sharpe,
        "fitness": m.fitness,
        "turnover": m.turnover,
        "drawdown": m.drawdown,
        "win_rate": m.win_rate,
        "sortino": m.sortino_ratio,
        "calmar": m.calmar_ratio,
    }


def main():
    # Clear shared cache to ensure clean separation between real and synthetic runs
    from backtester.engine import BacktestEngine
    BacktestEngine._data_cache = None
    BacktestEngine._data_cache_key = None

    engine = BacktestEngine(commission=0.001, slippage=0.001)

    # --- Part 1: Real data backtest ---
    logger.info("=" * 70)
    logger.info("REAL DATA BACKTEST (data/market_data.parquet)")
    logger.info("=" * 70)

    real_results = {}
    for name, expr in ALPHA_EXPRESSIONS:
        try:
            metrics = run_backtest(engine, expr, "parquet", file_path="data/market_data.parquet")
            real_results[name] = metrics
            logger.info(
                "  %-20s IC_IR=%-8.4f  RankIC_IR=%-8.4f  Sharpe=%-8.3f  Turnover=%-8.4f  Fitness=%-8.4f",
                name,
                metrics["ic_ir"],
                metrics["rank_ic_ir"],
                metrics["sharpe"],
                metrics["turnover"],
                metrics["fitness"],
            )
        except Exception as e:
            logger.warning("  %-20s FAILED: %s", name, e)
            real_results[name] = {"error": str(e)}

    # --- Part 2: Synthetic data backtest ---
    logger.info("")
    logger.info("=" * 70)
    logger.info("SYNTHETIC DATA BACKTEST (random walk, 200 symbols, 500 days)")
    logger.info("=" * 70)

    synth_results = {}
    for name, expr in ALPHA_EXPRESSIONS:
        try:
            metrics = run_backtest(engine, expr, "synthetic")
            synth_results[name] = metrics
            logger.info(
                "  %-20s IC_IR=%-8.4f  RankIC_IR=%-8.4f  Sharpe=%-8.3f  Turnover=%-8.4f  Fitness=%-8.4f",
                name,
                metrics["ic_ir"],
                metrics["rank_ic_ir"],
                metrics["sharpe"],
                metrics["turnover"],
                metrics["fitness"],
            )
        except Exception as e:
            logger.warning("  %-20s FAILED: %s", name, e)
            synth_results[name] = {"error": str(e)}

    # --- Part 3: Statistical comparison ---
    logger.info("")
    logger.info("=" * 70)
    logger.info("STATISTICAL COMPARISON")
    logger.info("=" * 70)

    # Collect IC_IR values for real vs synthetic
    real_ic_ir = []
    synth_ic_ir = []
    real_sharpe = []
    synth_sharpe = []

    for name in ALPHA_EXPRESSIONS:
        key = name[0]
        if key in real_results and "error" not in real_results[key]:
            real_ic_ir.append(real_results[key]["ic_ir"])
            real_sharpe.append(real_results[key]["sharpe"])
        if key in synth_results and "error" not in synth_results[key]:
            synth_ic_ir.append(synth_results[key]["ic_ir"])
            synth_sharpe.append(synth_results[key]["sharpe"])

    if len(real_ic_ir) > 1 and len(synth_ic_ir) > 1:
        print("\n--- IC_IR statistics ---")
        print(f"  Real data:   mean={np.mean(real_ic_ir):.6f}  std={np.std(real_ic_ir):.6f}  "
              f"range=[{np.min(real_ic_ir):.6f}, {np.max(real_ic_ir):.6f}]")
        print(f"  Synthetic:   mean={np.mean(synth_ic_ir):.6f}  std={np.std(synth_ic_ir):.6f}  "
              f"range=[{np.min(synth_ic_ir):.6f}, {np.max(synth_ic_ir):.6f}]")

        print("\n--- Sharpe statistics ---")
        print(f"  Real data:   mean={np.mean(real_sharpe):.6f}  std={np.std(real_sharpe):.6f}  "
              f"range=[{np.min(real_sharpe):.6f}, {np.max(real_sharpe):.6f}]")
        print(f"  Synthetic:   mean={np.mean(synth_sharpe):.6f}  std={np.std(synth_sharpe):.6f}  "
              f"range=[{np.min(synth_sharpe):.6f}, {np.max(synth_sharpe):.6f}]")

        # Coefficient of variation (CV) measures distinguishability
        real_cv_ic = np.std(real_ic_ir) / (abs(np.mean(real_ic_ir)) + 1e-10)
        synth_cv_ic = np.std(synth_ic_ir) / (abs(np.mean(synth_ic_ir)) + 1e-10)
        real_cv_sharpe = np.std(real_sharpe) / (abs(np.mean(real_sharpe)) + 1e-10)
        synth_cv_sharpe = np.std(synth_sharpe) / (abs(np.mean(synth_sharpe)) + 1e-10)

        print("\n--- Distinguishability (Coefficient of Variation) ---")
        print(f"  IC_IR CV:   real={real_cv_ic:.2f}  synthetic={synth_cv_ic:.2f}")
        print(f"  Sharpe CV:  real={real_cv_sharpe:.2f}  synthetic={synth_cv_sharpe:.2f}")
        print()

        # Verdict
        if real_cv_ic > synth_cv_ic * 1.5:
            print("  VERDICT: Real data produces MORE distinguishable metrics across expressions.")
        elif real_cv_ic < synth_cv_ic * 0.5:
            print("  VERDICT: Real data produces LESS variable metrics — expressions are more consistent.")
        else:
            print("  VERDICT: Real and synthetic data show similar metric variability.")

        if np.std(real_ic_ir) < 0.01 and abs(np.mean(real_ic_ir)) < 0.01:
            print("\n  WARNING: All real-data IC_IR values are near zero. "
                      "Expressions may not capture meaningful signals on real data either.")
    else:
        print("  Insufficient data for statistical comparison.")

    # --- Part 4: Save full results ---
    output = {
        "real_data": real_results,
        "synthetic_data": synth_results,
        "comparison": {
            "real_ic_ir_std": round(np.std(real_ic_ir), 6) if real_ic_ir else None,
            "synth_ic_ir_std": round(np.std(synth_ic_ir), 6) if synth_ic_ir else None,
            "real_ic_ir_mean": round(np.mean(real_ic_ir), 6) if real_ic_ir else None,
            "synth_ic_ir_mean": round(np.mean(synth_ic_ir), 6) if synth_ic_ir else None,
        },
    }

    output_path = Path(__file__).parent.parent / "data" / "backtest_validation.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    logger.info("Full results saved to %s", output_path)

    return output


if __name__ == "__main__":
    main()
