"""Semantic-guided MCTS and evolutionary (genetic) path search."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Sequence

from .scoring import CandidatePath, PathEvaluator
from .schema import ACTIONS, ACTION_TO_ID, all_paths


@dataclass
class MCTSConfig:
    simulations: int = 120
    max_depth: int = 3
    c_puct: float = 1.25
    prior_temperature: float = 0.05
    llm_prior_weight: float = 0.35
    seed: int = 2026


@dataclass
class GAConfig:
    population_size: int = 36
    generations: int = 16
    elitism: int = 4
    tournament_size: int = 3
    crossover_rate: float = 0.75
    mutation_rate: float = 0.35
    max_depth: int = 3
    seed: int = 2027


class MCTSNode:
    __slots__ = (
        "prefix",
        "parent",
        "prior",
        "children",
        "visits",
        "value_sum",
        "prior_map",
    )

    def __init__(
        self,
        prefix: tuple[str, ...],
        parent: "MCTSNode | None" = None,
        prior: float = 1.0,
    ):
        self.prefix = prefix
        self.parent = parent
        self.prior = prior
        self.children: dict[str, MCTSNode] = {}
        self.visits = 0
        self.value_sum = 0.0
        self.prior_map: dict[str, float] | None = None


class SemanticMCTS:
    """PUCT search over *action prefixes* with dense semantic potentials.

    Every expanded prefix is a complete executable candidate in KGQA.  Its
    quality (path reward) is evaluated by the same grounded scoring function
    as the evolutionary module; rewards are backed up to guide deeper search.
    """

    def __init__(
        self,
        evaluator: PathEvaluator,
        config: MCTSConfig | None = None,
        use_plan_prior: bool = True,
    ):
        self.ev = evaluator
        self.cfg = config or MCTSConfig()
        self.use_plan_prior = use_plan_prior
        self.rng = random.Random(self.cfg.seed)
        self.root = MCTSNode(())
        self.potential: dict[tuple[str, ...], float] = {}
        self.llm_counts: dict[tuple[str, ...], int] = {}
        self._prepare_potentials()
        self._frontier_cache: dict[tuple[str, ...], frozenset[str]] = {
            (): frozenset((self.ev.start,))
        }
        self.archive: list[tuple[str, ...]] = []

    def _prepare_potentials(self) -> None:
        # V(u) = max over all full paths p extending u of semantic score(p).
        for path in all_paths(self.cfg.max_depth):
            score = self.ev.semantic(path)
            for d in range(1, len(path) + 1):
                prefix = path[:d]
                if prefix not in self.potential or score > self.potential[prefix]:
                    self.potential[prefix] = score
        if self.use_plan_prior:
            for plan in self.ev.plans:
                for d in range(1, len(plan) + 1):
                    prefix = plan[:d]
                    self.llm_counts[prefix] = self.llm_counts.get(prefix, 0) + 1

    def _frontier(self, prefix: tuple[str, ...]) -> frozenset[str]:
        if prefix not in self._frontier_cache:
            parent = prefix[:-1]
            action = prefix[-1]
            prev = self._frontier(parent)
            nxt: set[str] = set()
            for entity in prev:
                nxt.update(self.ev.kg.index.get((entity, action), ()))
            self._frontier_cache[prefix] = frozenset(nxt)
        return self._frontier_cache[prefix]

    def _priors(self, node: MCTSNode) -> dict[str, float]:
        if node.prior_map is not None:
            return node.prior_map
        avail: list[str] = []
        logits: dict[str, float] = {}
        for action in ACTIONS:
            prefix = node.prefix + (action,)
            if not self._frontier(prefix):
                continue
            avail.append(action)
            logits[action] = (
                self.potential.get(prefix, -1.0) / self.cfg.prior_temperature
                + self.cfg.llm_prior_weight * self.llm_counts.get(prefix, 0)
            )
        if not avail:
            node.prior_map = {}
            return node.prior_map
        m = max(logits.values())
        z = sum(math.exp(logits[a] - m) for a in avail)
        node.prior_map = {a: math.exp(logits[a] - m) / z for a in avail}
        return node.prior_map

    def _expand(self, node: MCTSNode, action: str, prior: float) -> MCTSNode:
        child = MCTSNode(node.prefix + (action,), parent=node, prior=prior)
        node.children[action] = child
        return child

    def _choose(self, node: MCTSNode) -> MCTSNode:
        priors = self._priors(node)
        untried = [a for a in priors if a not in node.children]
        if untried:
            # Try the most semantically promising unexplored branch first.
            best_action = max(untried, key=lambda a: (priors[a], -ACTION_TO_ID[a]))
            return self._expand(node, best_action, priors[best_action])
        log_n = math.log(max(1, node.visits))
        best_child, best_val = None, -float("inf")
        for action, child in node.children.items():
            q = child.value_sum / child.visits if child.visits else 0.0
            u = self.cfg.c_puct * child.prior * math.sqrt(log_n) / (1 + child.visits)
            val = q + u
            if val > best_val:
                best_val, best_child = val, child
        assert best_child is not None
        return best_child

    def _reward(self, node: MCTSNode) -> float:
        cand = self.ev.get(node.prefix)
        if cand.path not in self.archive:
            self.archive.append(cand.path)
        # Invalid/dead-end paths receive zero reward; executable paths get
        # their grounded quality score (always positive in this configuration).
        return max(0.0, cand.g_raw) if cand.executable else 0.0

    def search(self) -> list[CandidatePath]:
        for _ in range(self.cfg.simulations):
            node = self.root
            path_nodes: list[MCTSNode] = [node]
            while len(node.prefix) < self.cfg.max_depth:
                priors = self._priors(node)
                if not priors:
                    break
                node = self._choose(node)
                path_nodes.append(node)
                if node.visits == 0:
                    break
            reward = self._reward(node)
            for visited in path_nodes:
                visited.visits += 1
                visited.value_sum += reward
        return [self.ev.get(p) for p in self.archive]

    def diagnostics(self) -> dict:
        children = sorted(self.root.children.values(), key=lambda c: -c.visits)
        return {
            "simulations": self.cfg.simulations,
            "archive_size": len(self.archive),
            "root_visits": {c.prefix[-1]: c.visits for c in children},
            "root_prior": {a: round(p, 4) for a, p in self._priors(self.root).items()},
            "max_tree_depth": self._max_depth(self.root),
        }

    @staticmethod
    def _max_depth(node: MCTSNode) -> int:
        if not node.children:
            return len(node.prefix)
        return max(SemanticMCTS._max_depth(c) for c in node.children.values())


class EvolutionaryPathSearch:
    """Memetic search over action sequences with prefix-suffix recombination."""

    def __init__(
        self,
        evaluator: PathEvaluator,
        config: GAConfig | None = None,
        semantic_bank_paths: Sequence[tuple[str, ...]] | None = None,
    ):
        self.ev = evaluator
        self.cfg = config or GAConfig()
        self.rng = random.Random(self.cfg.seed)
        self.semantic_bank_paths = list(semantic_bank_paths or [])
        self.history: list[dict] = []
        self.evaluated: set[tuple[str, ...]] = set()
        self._action_ids = list(range(len(ACTIONS)))

    def _fitness(self, path: tuple[str, ...]) -> float:
        cand = self.ev.get(path)
        self.evaluated.add(path)
        # Large penalty for non-executable chromosomes so evolution moves
        # towards paths that are actually grounded in the graph.
        return cand.g_raw if cand.executable else cand.g_raw - 1.5

    def initial_population(self, seed_paths: Sequence[Sequence[str]] = ()) -> list[tuple[str, ...]]:
        pop: list[tuple[str, ...]] = []
        seen: set[tuple[str, ...]] = set()

        def add(path: Sequence[str]) -> None:
            p = tuple(path)
            if p and len(p) <= self.cfg.max_depth and p not in seen:
                seen.add(p)
                pop.append(p)

        # 1. LLM proposals and MCTS elites (if supplied as seeds).
        for p in seed_paths:
            add(p)
        for p in self.ev.plans:
            add(p)
        # 2. Top semantic templates from the full bank.
        if self.semantic_bank_paths:
            top_sem = sorted(
                self.semantic_bank_paths,
                key=lambda p: (-self.ev.semantic(p), len(p), p),
            )[: max(8, self.cfg.population_size // 2)]
            for p in top_sem:
                add(p)
        # 3. Diverse semantic-biased random chromosomes.
        all_bank = list(self.semantic_bank_paths) or all_paths(self.cfg.max_depth)
        attempts = 0
        while len(pop) < self.cfg.population_size and attempts < 10000:
            attempts += 1
            depth = self.rng.choices([1, 2, 3], weights=[2, 4, 5])[0]
            p = tuple(self.rng.choice(ACTIONS) for _ in range(depth))
            add(p)
        return pop[: self.cfg.population_size]

    def _tournament(self, pop: list[tuple[str, ...]], fits: dict[tuple[str, ...], float]) -> tuple[str, ...]:
        k = min(self.cfg.tournament_size, len(pop))
        contenders = self.rng.sample(pop, k)
        return max(contenders, key=lambda p: fits[p])

    def _crossover(self, p1: tuple[str, ...], p2: tuple[str, ...]) -> tuple[str, ...]:
        if len(p1) < 2 or self.rng.random() > self.cfg.crossover_rate:
            return p1
        # Prefix of p1 + suffix of p2, possibly with different cut depths.
        cut1 = self.rng.randint(1, len(p1) - 1)
        cut2 = self.rng.randint(0, len(p2) - 1)
        child = (p1[:cut1] + p2[cut2:])[: self.cfg.max_depth]
        return child or p1

    def _mutate(self, p: tuple[str, ...]) -> tuple[str, ...]:
        if self.rng.random() > self.cfg.mutation_rate:
            return p
        result = list(p)
        operation = self.rng.choices(["replace", "insert", "delete"], weights=[6, 2, 2])[0]
        if operation == "replace":
            pos = self.rng.randrange(len(result))
            old = result[pos]
            alternatives = [a for a in ACTIONS if a != old]
            result[pos] = self.rng.choice(alternatives)
        elif operation == "insert" and len(result) < self.cfg.max_depth:
            result.insert(self.rng.randrange(len(result) + 1), self.rng.choice(ACTIONS))
        elif operation == "delete" and len(result) > 1:
            result.pop(self.rng.randrange(len(result)))
        return tuple(result)

    def search(self, seed_paths: Sequence[Sequence[str]] = ()) -> list[CandidatePath]:
        pop = self.initial_population(seed_paths)
        fits = {p: self._fitness(p) for p in pop}
        for gen in range(self.cfg.generations):
            ranked = sorted(pop, key=lambda p: (-fits[p], len(p), p))
            best = ranked[0]
            mean = sum(fits[p] for p in pop) / len(pop)
            best_cand = self.ev.get(best)
            self.history.append(
                {
                    "generation": gen,
                    "best_fitness": fits[best],
                    "mean_fitness": mean,
                    "best_path": list(best),
                    "best_executable": best_cand.executable,
                    "best_sem": best_cand.sem,
                    "valid": sum(1 for p in pop if self.ev.get(p).executable) / len(pop),
                }
            )
            if gen == self.cfg.generations - 1:
                break
            next_pop = ranked[: self.cfg.elitism]
            seen = set(next_pop)
            stalled = 0
            while len(next_pop) < self.cfg.population_size and stalled < 2000:
                stalled += 1
                p1 = self._tournament(pop, fits)
                p2 = self._tournament(pop, fits)
                child = self._mutate(self._crossover(p1, p2))
                if not child or len(child) > self.cfg.max_depth or child in seen:
                    continue
                seen.add(child)
                next_pop.append(child)
            pop = next_pop
            fits = {p: fits.get(p, self._fitness(p)) for p in pop}
            for p in pop:
                if p not in fits:
                    fits[p] = self._fitness(p)
        return [self.ev.get(p) for p in sorted(self.evaluated, key=lambda p: (-self.ev.get(p).g_raw, len(p), p))]

    def diagnostics(self) -> dict:
        return {
            "population_size": self.cfg.population_size,
            "generations": self.cfg.generations,
            "unique_evaluated": len(self.evaluated),
            "final_best_fitness": self.history[-1]["best_fitness"] if self.history else None,
        }

