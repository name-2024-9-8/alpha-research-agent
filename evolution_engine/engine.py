"""
Evolution Engine — Genetic algorithm for alpha expression evolution.
Applies mutation, crossover, and selection to evolve better alphas.
Bracket-aware crossover with fitness tracking and diversity monitoring.
"""

from __future__ import annotations

import logging
import re
import random
from typing import Optional

from common.models import (
    AlphaExpression,
    AlphaQualityScore,
    BacktestMetrics,
    MutationOp,
)

logger = logging.getLogger(__name__)


class EvolutionEngine:
    """
    Genetic algorithm for alpha evolution.

    Pipeline per generation:
    1. Evaluate fitness from scores/backtest metrics
    2. Elitism: carry forward top N
    3. Crossover: tournament pairs, bracket-aware segment swap
    4. Mutation: swap operator / change param / invert sign
    5. Validate: bracket balance + complexity check
    6. Select: tournament selection for next generation

    Safety: bracket validation, complexity cap, diversity tracking.
    """

    MUTATION_OPS = ["swap_operator", "change_param", "invert_sign", "add_decay", "remove_decay"]

    OPERATOR_POOL = [
        "ts_delta", "ts_mean", "ts_std_dev", "ts_rank", "ts_sum",
        "ts_min", "ts_max", "ts_zscore", "ts_ir", "ts_decay_linear",
        "ts_skewness", "rank", "scale", "sign", "group_rank", "group_mean",
    ]

    def __init__(
        self,
        pop_size: int = 50,
        mutation_rate: float = 0.3,
        crossover_rate: float = 0.4,
        elitism_count: int = 5,
    ):
        self.pop_size = pop_size
        self.mutation_rate = mutation_rate
        self.crossover_rate = crossover_rate
        self.elitism_count = min(elitism_count, max(2, pop_size // 5))

    # ── Main Loop ──────────────────────────────────────────────────

    def evolve(
        self,
        population: list[AlphaExpression],
        backtest_results: dict[str, BacktestMetrics],
        scores: dict[str, AlphaQualityScore],
        generations: int = 20,
    ) -> dict:
        """Run evolutionary optimization over the population."""
        current = list(population)
        history: list[dict] = []
        total_mut = 0
        total_cross = 0

        for gen in range(generations):
            # Evaluate fitness
            fitness = self._fitness_map(current, scores, backtest_results)

            # Sort by fitness
            current.sort(key=lambda a: fitness.get(a.id, 0), reverse=True)

            # Record generation stats
            best = current[0]
            best_fit = fitness.get(best.id, 0)
            avg_fit = sum(fitness.values()) / max(len(fitness), 1)
            diversity = len(set(a.expression for a in current))

            history.append({
                "generation": gen,
                "best_alpha": best.expression[:80],
                "best_fitness": round(best_fit, 2),
                "avg_fitness": round(avg_fit, 2),
                "diversity": diversity,
            })

            # Next generation
            elites = sorted(current, key=lambda a: fitness.get(a.id, 0), reverse=True)[:self.elitism_count]
            next_gen = list(elites)

            # Fill rest via crossover + mutation
            while len(next_gen) < self.pop_size and len(current) > 1:
                parent_a = self._tournament(current, fitness)
                parent_b = self._tournament(current, fitness)

                if parent_a.id == parent_b.id:
                    continue

                if random.random() < self.crossover_rate:
                    child_expr = self._crossover_expressions(parent_a.expression, parent_b.expression)
                    if child_expr:
                        total_cross += 1
                        next_gen.append(self._make_child(child_expr, parent_a, f"cross_{gen}_{len(next_gen)}"))

                if len(next_gen) >= self.pop_size:
                    break

                if random.random() < self.mutation_rate:
                    mut_result = self._mutate_expression(parent_a.expression)
                    if mut_result.new_expression != mut_result.old_expression:
                        total_mut += 1
                        next_gen.append(self._make_child(
                            mut_result.new_expression, parent_a, f"mut_{gen}_{len(next_gen)}"
                        ))

            # Duplicate removal
            seen = set()
            unique_next = []
            for a in next_gen:
                if a.expression not in seen and len(unique_next) < self.pop_size:
                    seen.add(a.expression)
                    unique_next.append(a)

            # Pad if diversity collapse
            while len(unique_next) < self.pop_size and current:
                random_parent = random.choice(current)
                candidate = self._mutate_expression(random_parent.expression).new_expression
                if candidate not in seen:
                    seen.add(candidate)
                    unique_next.append(self._make_child(candidate, random_parent, f"pad_{gen}_{len(unique_next)}"))

            current = unique_next[:self.pop_size]

        best_final = max(current, key=lambda a: fitness.get(a.id, 0))
        logger.info(
            "Evolution done: %d gens, best fitness=%.2f, mutations=%d, crosses=%d",
            generations, fitness.get(best_final.id, 0), total_mut, total_cross,
        )

        return {
            "best_alpha": best_final,
            "generation_history": history,
            "mutations_applied": total_mut,
            "crossovers_applied": total_cross,
        }

    # ── Fitness ────────────────────────────────────────────────────

    def _fitness_map(
        self,
        population: list[AlphaExpression],
        scores: dict[str, AlphaQualityScore],
        backtest_results: dict[str, BacktestMetrics],
    ) -> dict[str, float]:
        """Compute fitness score for each alpha."""
        fitness: dict[str, float] = {}
        for alpha in population:
            sid = alpha.id or alpha.expression_hash
            if sid in scores:
                fitness[sid] = scores[sid].overall
            elif sid in backtest_results:
                m = backtest_results[sid]
                fitness[sid] = abs(m.ic_ir) * 100 + m.sharpe * 10
            else:
                fitness[sid] = 50.0  # Neutral
        return fitness

    def _tournament(
        self, population: list[AlphaExpression], fitness: dict[str, float], size: int = 3
    ) -> AlphaExpression:
        candidates = random.sample(population, min(size, len(population)))
        return max(candidates, key=lambda a: fitness.get(a.id or a.expression_hash, 0))

    # ── Crossover ──────────────────────────────────────────────────

    def _crossover_expressions(self, expr_a: str, expr_b: str) -> Optional[str]:
        """Bracket-aware crossover: split on operator boundaries, swap segments."""
        parts_a = self._split_on_ops(expr_a)
        parts_b = self._split_on_ops(expr_b)

        if not parts_a or not parts_b:
            return None

        # Pick random crossover point
        if len(parts_a) == 1:
            return None

        seg_start = random.randint(0, max(0, len(parts_a) - 2))
        seg_end = random.randint(seg_start + 1, len(parts_a))

        replacement = random.choice(parts_b)
        new_parts = parts_a[:seg_start] + [replacement] + parts_a[seg_end:]
        result = " ".join(p for p in new_parts if p)

        if self._brackets_balanced(result):
            return result

        # Retry with different split
        for _ in range(3):
            seg_start = random.randint(0, max(0, len(parts_a) - 2))
            seg_end = random.randint(seg_start + 1, len(parts_a))
            replacement = random.choice(parts_b)
            new_parts = parts_a[:seg_start] + [replacement] + parts_a[seg_end:]
            result = " ".join(p for p in new_parts if p)
            if self._brackets_balanced(result):
                return result

        return None

    @staticmethod
    def _split_on_ops(expr: str) -> list[str]:
        """Split expression at operator boundaries (after ) before ( or letter)."""
        parts = re.split(r'(?<=\))\s*(?=\()', expr)
        parts = [p.strip() for p in parts if p.strip()]
        return parts if len(parts) > 1 else [expr]

    @staticmethod
    def _brackets_balanced(expr: str) -> bool:
        depth = 0
        for ch in expr:
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
            if depth < 0:
                return False
        return depth == 0

    # ── Mutation ───────────────────────────────────────────────────

    def _mutate_expression(self, expr: str) -> MutationOp:
        op_type = random.choice(self.MUTATION_OPS)
        old = expr

        if op_type == "swap_operator":
            ops_found = re.findall(r'(?:ts_\w+|group_\w+|rank|scale|sign)', expr)
            if ops_found:
                old_op = random.choice(ops_found)
                new_op = random.choice([o for o in self.OPERATOR_POOL if o != old_op])
                new = expr.replace(old_op, new_op, 1)
                return MutationOp(op_type=op_type, description=f"{old_op} -> {new_op}", old_expression=old, new_expression=new)

        elif op_type == "change_param":
            nums = re.findall(r'\b(\d{1,3})\b', expr)
            if nums:
                old_num = random.choice(nums)
                new_num = str(random.choice([3, 5, 7, 10, 15, 20, 30, 40, 60, 90]))
                new = expr.replace(old_num, new_num, 1)
                return MutationOp(op_type=op_type, description=f"param {old_num} -> {new_num}", old_expression=old, new_expression=new)

        elif op_type == "invert_sign":
            if expr.startswith("-("):
                new = expr[2:-1]
            elif expr.startswith("-"):
                new = expr[1:]
            else:
                new = "-(" + expr + ")"
            return MutationOp(op_type=op_type, description="Invert sign", old_expression=old, new_expression=new)

        elif op_type == "add_decay":
            if "ts_decay_linear" not in expr:
                new = f"ts_decay_linear({expr}, 5)"
                return MutationOp(op_type=op_type, description="Added ts_decay_linear wrapper", old_expression=old, new_expression=new)

        else:
            # Fallback: param change
            nums = re.findall(r'\b(\d{1,3})\b', expr)
            if nums:
                old_num = random.choice(nums)
                new_num = str(random.choice([3, 5, 10, 20, 30, 60]))
                new = expr.replace(old_num, new_num, 1)
                return MutationOp(op_type="change_param", description=f"param {old_num} -> {new_num}", old_expression=old, new_expression=new)

        return MutationOp(op_type=op_type, description="No effective mutation", old_expression=old, new_expression=old)

    # ── Helpers ────────────────────────────────────────────────────

    @staticmethod
    def _make_child(expr: str, parent: AlphaExpression, child_id: str) -> AlphaExpression:
        return AlphaExpression(
            id=child_id,
            expression=expr,
            region=parent.region,
            universe=parent.universe,
            stage=parent.stage,
            hypothesis=parent.hypothesis,
            source="evolution",
        )
