"""Fast, model-free regression tests for the HybPath core."""
import json
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from hyppath.calibrate import (  # noqa: E402
    FEATURE_NAMES,
    LogisticCalibrator,
    expected_calibration_error,
    feature_vector,
    selective_metrics,
)
from hyppath.kg import KnowledgeGraph  # noqa: E402
from hyppath.pipeline import exact_match, set_f1, run_method  # noqa: E402
from hyppath.rerank import HopwiseReranker, load_reranker  # noqa: E402
from hyppath.scoring import PathEvaluator, ScoringConfig, answer_clusters  # noqa: E402
from hyppath.search import EvolutionaryPathSearch, GAConfig, MCTSConfig, SemanticMCTS  # noqa: E402
from hyppath.schema import ACTIONS, PHRASES, RELATIONS, all_paths, split_action, verbalize_path  # noqa: E402
from hyppath.planner import parse_plan_response  # noqa: E402
from analyze_results import paired_mcnemar  # noqa: E402


def toy_graph():
    return KnowledgeGraph([
        ("A", "directed_by", "D"), ("B", "directed_by", "D"),
        ("A", "has_genre", "G"), ("B", "has_genre", "G"),
        ("C", "has_genre", "H"),
    ])


class SchemaAndKGTests(unittest.TestCase):
    def test_action_and_template_space(self):
        self.assertEqual(len(ACTIONS), 18)
        self.assertEqual(len(set(ACTIONS)), 18)
        paths = all_paths(3)
        self.assertEqual(len(paths), 6174)
        self.assertEqual(len(set(paths)), 6174)
        self.assertTrue(all(1 <= len(p) <= 3 for p in paths))
        self.assertEqual(set(PHRASES), set(RELATIONS))
        self.assertEqual({split_action(a)[0] for a in ACTIONS}, set(RELATIONS))
        self.assertEqual(split_action("written_by-"), ("written_by", -1))
        self.assertIn("director", verbalize_path(("directed_by+",)).lower())

    def test_forward_inverse_execute_and_seed_exclusion(self):
        kg = toy_graph()
        self.assertEqual(kg.execute("A", ("directed_by+",)), frozenset({"D"}))
        self.assertEqual(kg.execute("D", ("directed_by-",)), frozenset({"A", "B"}))
        self.assertEqual(kg.execute("A", ("directed_by+", "directed_by-")), frozenset({"B"}))
        # The default excludes the topic entity from the final answer set.
        self.assertEqual(kg.execute("D", ("directed_by-", "directed_by+")), frozenset())
        self.assertEqual(kg.execute("D", ("directed_by-", "directed_by+"), exclude_start=False), frozenset({"D"}))
        # "share a genre" returns the other film; the topic film is excluded.
        self.assertEqual(kg.execute("A", ("has_genre+", "has_genre-")), frozenset({"B"}))
        self.assertEqual(kg.neighbours("A", "has_genre+"), ("G",))
        self.assertEqual(kg.one_hop_profile("A")["directed_by+"], 1)


class ScoringSearchTests(unittest.TestCase):
    def setUp(self):
        self.kg = toy_graph()
        self.sem = {("directed_by-",): .60, ("has_genre+",): .55,
                    ("directed_by-", "has_genre+"): .80}
        self.ev = PathEvaluator(self.kg, "D", self.sem, [["directed_by-", "has_genre+"]])

    def test_scoring_depth_and_plan_features(self):
        ev = self.ev
        c = ev.get(("directed_by-", "has_genre+"))
        # A and B share genre G; only B survives? No: A is the topic only when
        # start=A. For start=D both films remain intermediate, answer is G.
        self.assertEqual(c.answers, frozenset({"G"}))
        self.assertAlmostEqual(c.sem, .80 - .02 * 2)
        self.assertEqual(c.plan_exact, 1.0)
        self.assertEqual(c.plan_soft, 1.0)
        self.assertEqual(ev.best().path, ("directed_by-", "has_genre+"))
        clusters = answer_clusters([ev.get(("directed_by-",)), ev.get(("directed_by-", "has_genre+"))])
        self.assertEqual(clusters[0]["answers"], frozenset({"G"}))
        self.assertEqual(clusters[0]["support"], 1)

    def test_mcts_and_ga_return_grounded_candidates(self):
        ev = self.ev
        m = SemanticMCTS(ev, MCTSConfig(simulations=30, seed=2026))
        mc = m.search()
        self.assertTrue(mc)
        self.assertTrue(any(c.executable for c in mc))
        self.assertTrue(any(c.path == ("directed_by-", "has_genre+") for c in mc))
        # New goal path: director D -> movies -> genres.
        ev2 = PathEvaluator(self.kg, "D", self.sem, [])
        g = EvolutionaryPathSearch(ev2, GAConfig(population_size=24, generations=6, seed=2027))
        seeded = [("directed_by-", "has_genre+")]
        ga = g.search(seed_paths=seeded)
        self.assertTrue(ga)
        self.assertTrue(any(c.executable for c in ga))
        self.assertIn(seeded[0], [c.path for c in ga])

    def test_metrics_and_planner(self):
        self.assertEqual(exact_match(["A", "B"], ["B", "A"]), 1.0)
        self.assertEqual(exact_match(["A"], ["A", "B"]), 0.0)
        self.assertAlmostEqual(set_f1(["A"], ["A", "B"]), 2 / 3)
        self.assertEqual(parse_plan_response('{"plans":[["has_genre+"]]}')["plans"], [["has_genre+"]])


class CalibrationTests(unittest.TestCase):
    def test_logreg_probabilities_and_metrics(self):
        X = [[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [3.0, 3.0], [4.0, 4.0]]
        y = [0, 0, 1, 1, 1]
        c = LogisticCalibrator(l2=1.0)
        c.fit(X, y)
        p = c.predict_proba(X)
        self.assertEqual(p.shape, (5,))
        self.assertTrue(np.all((p > 0) & (p < 1)))
        self.assertGreater(p[-1], p[0])
        self.assertGreaterEqual(expected_calibration_error(y, p), 0)
        self.assertGreaterEqual(selective_metrics(y, p, .5)["coverage"], 0)
        f = {"g_top": .5}
        self.assertEqual(len(feature_vector(f)), len(FEATURE_NAMES))
        self.assertEqual(feature_vector(f)[0], .5)

    def test_hopwise_checkpoint_roundtrip(self):
        payload = {"kind": "hopwise_standardized_logistic", "models": {}}
        for h in (1, 2, 3):
            c = LogisticCalibrator(l2=1.0, feature_names=list(FEATURE_NAMES))
            r = np.random.default_rng(h)
            c.fit(r.normal(size=(30, len(FEATURE_NAMES))), r.integers(0, 2, size=30))
            payload["models"][str(h)] = c.to_dict()
        m = HopwiseReranker.from_dict(payload)
        p = m.predict_proba_for_hop([[0.01] * len(FEATURE_NAMES)], 2)
        self.assertEqual(len(p), 1)
        self.assertTrue(0 < p[0] < 1)
        self.assertEqual(paired_mcnemar([1, 0, 1], [1, 1, 1])["b_only_correct"], 1)


if __name__ == "__main__":
    unittest.main()
