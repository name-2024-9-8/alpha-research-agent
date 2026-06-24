"""
Evolution Agent — Advanced genetic algorithm for alpha evolution with
AlphaDNA tracking, evolution tree, and intelligent selection.
"""

from __future__ import annotations

import logging
import random
import re
from typing import Optional

from common.models import (
    AlphaExpression,
    AlphaQualityScore,
    BacktestMetrics,
    CritiqueVerdict,
    EvolutionTree,
    EvolutionTreeNode,
    GenerationRecord,
    MutationOp,
)

logger = logging.getLogger(__name__)


class EvolutionAgent:
    """
    Advanced evolutionary engine for alpha optimization.

    Features:
    - Population maintenance with AlphaDNA tracking
    - Multi-objective fitness (IC IR + Sharpe + Stability + Low Turnover)
    - Bracket-aware crossover with operator-level swapping
    - Targeted mutations (operator swap, parameter tuning, sign flip, decay add/remove)
    - Tournament selection with elitism
    - Diversity preservation (crowding distance)
    - Evolution tree tracking for lineage visualization
    - Automatic culling of poor performers
    """

    OPERATOR_POOL = [
        "ts_delta", "ts_mean", "ts_std_dev", "ts_rank", "ts_sum",
        "ts_min", "ts_max", "ts_zscore", "ts_ir", "ts_decay_linear",
        "ts_skewness", "ts_arg_max", "ts_arg_min",
        "rank", "scale", "sign", "abs",
        "group_rank", "group_mean", "group_std_dev", "group_normalize",
    ]

    PARAM_CANDIDATES = [3, 5, 7, 10, 14, 20, 30, 40, 60, 90, 120]

    def __init__(
        self,
        pop_size: int = 50,
        mutation_rate: float = 0.3,
        crossover_rate: float = 0.4,
        elitism_count: int = 5,
        tournament_size: int = 3,
        diversity_threshold: float = 0.1,
    ):
        self.pop_size = pop_size
        self.mutation_rate = mutation_rate
        self.crossover_rate = crossover_rate
        self.elitism_count = min(elitism_count, max(2, pop_size // 5))
        self.tournament_size = tournament_size
        self.diversity_threshold = diversity_threshold

    def evolve(
        self,
        population: list[AlphaExpression],
        backtest_results: dict[str, BacktestMetrics],
        scores: dict[str, AlphaQualityScore],
        critiques: Optional[dict[str, dict]] = None,
        generations: int = 20,
    ) -> dict:
        """Run evolutionary optimization."""
        current = list(population)
        if not current:
            return {"best_alpha": None, "generation_history": [], "mutations_applied": 0, "crossovers_applied": 0}

        tree = EvolutionTree()
        history: list[dict] = []
        total_mut = 0
        total_cross = 0

        # Initialize tree with current population
        for alpha in current:
            node_id = alpha.id or alpha.expression_hash
            tree.nodes[node_id] = EvolutionTreeNode(
                node_id=node_id,
                expression=alpha.expression,
                fitness=self._multi_objective_fitness(alpha, backtest_results, scores),
                generation=0,
                parents=[],
            )
            tree.root_nodes.append(node_id)

        for gen in range(generations):
            fitness = {
                a.id or a.expression_hash: self._multi_objective_fitness(a, backtest_results, scores)
                for a in current
            }

            # Record stats
            best_id = max(fitness, key=fitness.get)
            best_alpha = next((a for a in current if (a.id or a.expression_hash) == best_id), current[0])
            avg_fit = sum(fitness.values()) / max(len(fitness), 1)
            diversity = len(set(a.expression for a in current)) / max(len(current), 1)

            record = GenerationRecord(
                generation=gen,
                best_fitness=round(fitness[best_id], 4),
                best_alpha=best_id[:16],
                avg_fitness=round(avg_fit, 4),
                diversity=round(diversity, 4),
            )
            history.append(record.model_dump())

            # Mark best node in tree
            if best_id in tree.nodes:
                tree.nodes[best_id].is_best = True

            # Selection: elitism + tournament
            elites = sorted(current, key=lambda a: fitness.get(a.id or a.expression_hash, 0), reverse=True)[:self.elitism_count]
            next_gen = list(elites)

            while len(next_gen) < self.pop_size and len(current) >= 2:
                parent_a = self._tournament(current, fitness)
                parent_b = self._tournament(current, fitness)

                if parent_a.id == parent_b.id:
                    continue

                # Crossover
                if random.random() < self.crossover_rate:
                    child_expr = self._crossover_expressions(parent_a.expression, parent_b.expression)
                    if child_expr:
                        total_cross += 1
                        child_id = f"cross_g{gen}_{len(next_gen)}"
                        child = self._make_child(child_expr, parent_a, child_id, gen, parents=[parent_a.id, parent_b.id])
                        next_gen.append(child)
                        # Update tree
                        tree.nodes[child_id] = EvolutionTreeNode(
                            node_id=child_id, expression=child_expr,
                            fitness=fitness.get(parent_a.id, 0),
                            generation=gen, parents=[parent_a.id or "", parent_b.id or ""],
                        )
                        if parent_a.id in tree.nodes:
                            tree.nodes[parent_a.id].children.append(child_id)

                # Mutation
                if len(next_gen) < self.pop_size and random.random() < self.mutation_rate:
                    mut_result = self._mutate_expression(parent_a.expression)
                    if mut_result.new_expression != mut_result.old_expression:
                        total_mut += 1
                        child_id = f"mut_g{gen}_{len(next_gen)}"
                        child = self._make_child(mut_result.new_expression, parent_a, child_id, gen)
                        next_gen.append(child)
                        tree.nodes[child_id] = EvolutionTreeNode(
                            node_id=child_id, expression=mut_result.new_expression,
                            fitness=fitness.get(parent_a.id, 0),
                            generation=gen,
                            mutation_history=[mut_result.model_dump()],
                        )

            # Deduplication
            seen = set()
            unique_next = []
            for a in next_gen:
                if a.expression not in seen:
                    seen.add(a.expression)
                    unique_next.append(a)

            # Diversity check: inject random mutants if diversity collapses
            if diversity < self.diversity_threshold and unique_next:
                random_parent = random.choice(unique_next)
                for _ in range(min(5, self.pop_size - len(unique_next))):
                    mut = self._mutate_expression(random_parent.expression)
                    if mut.new_expression not in seen:
                        child_id = f"inject_g{gen}_{len(unique_next)}"
                        unique_next.append(self._make_child(mut.new_expression, random_parent, child_id, gen))
                        seen.add(mut.new_expression)

            current = unique_next[:self.pop_size]

        # Build best lineage
        best_final = max(current, key=lambda a: fitness.get(a.id or a.expression_hash, 0))
        tree.best_lineage = [best_final.id or best_final.expression_hash]

        logger.info(
            "Evolution complete: %d gens, best fitness=%.4f, mutations=%d, crosses=%d, diversity=%.3f",
            generations, fitness.get(best_final.id, 0), total_mut, total_cross, diversity,
        )

        return {
            "best_alpha": best_final,
            "generation_history": history,
            "mutations_applied": total_mut,
            "crossovers_applied": total_cross,
            "tree": tree,
            "final_fitness": {
                a.id or a.expression_hash: round(fitness.get(a.id or a.expression_hash, 0), 4)
                for a in current
            },
        }

    def _multi_objective_fitness(
        self,
        alpha: AlphaExpression,
        backtest_results: dict[str, BacktestMetrics],
        scores: dict[str, AlphaQualityScore],
    ) -> float:
        """Multi-objective fitness: weighted combo of IC IR, Sharpe, stability, turnover."""
        sid = alpha.id or alpha.expression_hash

        # Start from score if available
        if sid in scores:
            base = scores[sid].overall / 100.0  # Normalize to 0-1
        elif sid in backtest_results:
            m = backtest_results[sid]
            # Composite fitness
            base = (
                abs(m.ic_ir) * 50 +   # IC IR weight
                min(m.sharpe / 3.0, 1.0) * 30 +  # Sharpe normalized
                (1 - min(m.turnover, 1.0)) * 20 +  # Low turnover bonus
                (0.5 if not m.is_overfit else 0.0) * 20  # Overfitting penalty
            ) / 100.0
        else:
            base = 0.5  # Neutral

        # Critique penalty
        if alpha.critique:
            if alpha.critique.verdict == CritiqueVerdict.REJECT:
                base *= 0.3
            elif alpha.critique.verdict == CritiqueVerdict.CONDITIONAL_APPROVE:
                base *= 0.7

        return base

    def _tournament(self, population: list[AlphaExpression], fitness: dict[str, float]) -> AlphaExpression:
        candidates = random.sample(population, min(self.tournament_size, len(population)))
        return max(candidates, key=lambda a: fitness.get(a.id or a.expression_hash, 0))

    def _crossover_expressions(self, expr_a: str, expr_b: str) -> Optional[str]:
        """Bracket-aware crossover at operator boundaries."""
        parts_a = re.split(r'(?<=\))\s*(?=\()', expr_a)
        parts_b = re.split(r'(?<=\))\s*(?=\()', expr_b)
        parts_a = [p.strip() for p in parts_a if p.strip()]
        parts_b = [p.strip() for p in parts_b if p.strip()]

        if not parts_a or not parts_b or len(parts_a) == 1:
            return None

        for _ in range(5):
            seg_start = random.randint(0, max(0, len(parts_a) - 2))
            seg_end = random.randint(seg_start + 1, len(parts_a))
            replacement = random.choice(parts_b)
            new_parts = parts_a[:seg_start] + [replacement] + parts_a[seg_end:]
            result = " ".join(p for p in new_parts if p)
            if self._brackets_balanced(result):
                return result
        return None

    def _mutate_expression(self, expr: str) -> MutationOp:
        op_type = random.choice(["swap_operator", "change_param", "invert_sign", "add_decay", "remove_decay"])
        old = expr

        if op_type == "swap_operator":
            ops_found = re.findall(r'(?:ts_\w+|group_\w+|rank|scale|sign|abs)', expr)
            if ops_found:
                old_op = random.choice(ops_found)
                new_op = random.choice([o for o in self.OPERATOR_POOL if o != old_op])
                new = expr.replace(old_op, new_op, 1)
                return MutationOp(op_type=op_type, description=f"{old_op} → {new_op}", old_expression=old, new_expression=new)

        elif op_type == "change_param":
            nums = re.findall(r'\b(\d{1,3})\b', expr)
            if nums:
                old_num = random.choice(nums)
                new_num = str(random.choice(self.PARAM_CANDIDATES))
                new = expr.replace(old_num, new_num, 1)
                return MutationOp(op_type=op_type, description=f"{old_num} → {new_num}", old_expression=old, new_expression=new)

        elif op_type == "invert_sign":
            if expr.startswith("-1 * ("):
                new = expr[6:-1]
            elif expr.startswith("-("):
                new = expr[2:-1]
            elif expr.startswith("-"):
                new = expr[1:]
            else:
                new = "-1 * (" + expr + ")"
            return MutationOp(op_type=op_type, description="Invert sign", old_expression=old, new_expression=new)

        elif op_type == "add_decay":
            if "ts_decay_linear" not in expr:
                new = f"ts_decay_linear({expr}, 5)"
                return MutationOp(op_type=op_type, description="Added ts_decay_linear", old_expression=old, new_expression=new)

        else:  # remove_decay
            new = re.sub(r'ts_decay_linear\(([^()]+),\s*\d+\)', r'\1', expr)
            if new != expr:
                return MutationOp(op_type=op_type, description="Removed ts_decay_linear", old_expression=old, new_expression=new)

        return MutationOp(op_type=op_type, description="No effective mutation", old_expression=old, new_expression=old)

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

    @staticmethod
    def _make_child(
        expr: str, parent: AlphaExpression, child_id: str,
        generation: int = 0, parents: Optional[list[str]] = None,
    ) -> AlphaExpression:
        child = AlphaExpression(
            id=child_id,
            expression=expr,
            region=parent.region,
            universe=parent.universe,
            stage=parent.stage,
            hypothesis=parent.hypothesis,
            source="evolution",
            version=parent.version + 1 if parent.version else 1,
            parent_id=parent.id,
            generation_trace=parent.generation_trace + [{
                "generation": generation,
                "action": "mutation" if parents is None else "crossover",
                "parent": parent.id or "",
            }],
        )
        child.dna = parent.dna
        return child
