"""Common utilities: logging, expression parsing, complexity analysis."""

from __future__ import annotations

import logging
import re
import time
from functools import wraps
from typing import Callable


def setup_logger(name: str, level: str = "INFO") -> logging.Logger:
    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, level.upper()))
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            "[%(asctime)s] %(levelname)s %(name)s: %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger


def timed(func: Callable) -> Callable:
    """Decorator that logs function execution time."""
    logger = logging.getLogger(__name__)

    @wraps(func)
    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        result = func(*args, **kwargs)
        elapsed = time.perf_counter() - start
        logger.debug("%s took %.3fs", func.__name__, elapsed)
        return result

    return wrapper


# ── Expression Tokenizer & Parser ──────────────────────────────────

KNOWN_OPERATORS = {
    # Time-series
    "ts_delta", "ts_max", "ts_min", "ts_mean", "ts_median",
    "ts_std_dev", "ts_skewness", "ts_kurtosis", "ts_sum",
    "ts_prod", "ts_product",
    "ts_rank", "ts_zscore", "ts_log", "ts_exp",
    "ts_arg_max", "ts_arg_min",
    "ts_ir", "ts_information_ratio",
    "ts_decay_linear", "ts_decay_square", "ts_decay_oxide",
    # Cross-sectional
    "rank", "scale", "sign",
    "cross_delta", "cross_rank",
    # Group
    "group_rank", "group_mean", "group_std_dev",
    "group_normalize", "group_center",
    # Math
    "abs", "log", "sqrt", "sign", "floor", "ceil",
    "natural", "delta", "difference",
    # Feature operators
    "feature", "decay",
    # Combining
    "if", "where",
}


def tokenize_expression(expr: str) -> list[str]:
    """Tokenize an alpha expression into operators, functions, and literals."""
    tokens = re.findall(r"[a-z_][a-z0-9_]*|\d+\.?\d*|[+\-*/()<>,.]", expr.lower())
    return tokens


def extract_operators(expr: str) -> set[str]:
    """Extract known operators from an expression."""
    tokens = tokenize_expression(expr)
    return {t for t in tokens if t in KNOWN_OPERATORS}


def extract_operators_with_args(expr: str) -> list[tuple[str, list[int]]]:
    """Extract operators with their numeric argument positions.
    Returns list of (operator_name, [arg_values]).
    """
    results = []
    for op in KNOWN_OPERATORS:
        pattern = rf"{op}\(([^)]+)\)"
        matches = re.findall(pattern, expr, re.IGNORECASE)
        if matches:
            args = []
            for m in matches:
                nums = re.findall(r"\d+\.?\d*", m)
                args.extend([float(n) for n in nums])
            results.append((op, args))
    return results


def estimate_complexity(expr: str) -> dict[str, Any]:
    """Estimate expression complexity with detailed breakdown."""
    ops = extract_operators(expr)
    op_args = extract_operators_with_args(expr)
    depth = _calc_nesting_depth(expr)
    literals = re.findall(r"\d+\.?\d*", expr)
    unique_features = set(re.findall(r"\b(close|open|high|low|volume|returns|turnover|feature\d+)\b", expr.lower()))

    return {
        "total_complexity": len(ops) + depth + len(literals),
        "operator_count": len(ops),
        "operators": list(ops),
        "nesting_depth": depth,
        "numeric_literals": len(literals),
        "features_used": list(unique_features),
        "has_rank": "rank" in ops,
        "has_ts_op": bool(ops & {"ts_" + o for o in ["mean", "rank", "delta", "std_dev", "zscore", "decay_linear"]}),
        "has_cs_op": bool(ops & {"rank", "scale", "sign"}),
    }


def _calc_nesting_depth(expr: str) -> int:
    """Calculate maximum nesting depth of parentheses."""
    depth = 0
    max_depth = 0
    for ch in expr:
        if ch == "(":
            depth += 1
            max_depth = max(max_depth, depth)
        elif ch == ")":
            depth -= 1
    return max_depth


def validate_brackets(expr: str) -> bool:
    """Check balanced parentheses."""
    depth = 0
    for ch in expr:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        if depth < 0:
            return False
    return depth == 0


def classify_alpha_category(expr: str) -> str:
    """Classify alpha into a high-level category based on operators used."""
    ops = extract_operators(expr)
    if ops & {"ts_decay_linear", "ts_decay_square"}:
        return "decay"
    if ops & {"ts_rank", "ts_zscore"} and ops & {"ts_delta"}:
        return "momentum_reversal"
    if ops & {"ts_std_dev"}:
        return "volatility"
    if "volume" in expr.lower() and ops & {"ts_mean", "ts_rank"}:
        return "volume"
    if ops & {"group_rank", "group_normalize"}:
        return "group"
    if ops & {"ts_mean", "ts_sum"}:
        return "mean_reversion"
    return "mixed"


def safe_div(a: float, b: float, default: float = 0.0) -> float:
    """Safe division that returns default when denominator is zero."""
    return a / b if b != 0 else default
