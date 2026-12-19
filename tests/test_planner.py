import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hyppath.planner import build_messages, parse_plan_response


class PlannerParsingTests(unittest.TestCase):
    def test_direct_plans_with_leading_role_text(self):
        parsed = parse_plan_response('\nassistant\n{"plans":[["starred_actors+"],["written_by+"]]}')
        self.assertEqual(parsed["plans"], [["starred_actors+"], ["written_by+"]])
        self.assertTrue(parsed["parse_ok"])

    def test_wrapper_shapes(self):
        self.assertEqual(
            parse_plan_response('{"plans":[{"actions":["starred_actors+"],"hops":2}]}')["plans"],
            [["starred_actors+"]],
        )
        self.assertEqual(
            parse_plan_response('{"plans":[{"action":["starred_actors+","written_by+"],"x":"y"}]}')["plans"],
            [["starred_actors+", "written_by+"]],
        )

    def test_malformed_json_recovers_only_schema_valid_arrays(self):
        raw = '{"plans":[{"["written_by+","has_genre+"],"written_by-","has_genre+"},{"written_by+","has_genre+"}]}'
        parsed = parse_plan_response(raw)
        self.assertEqual(parsed["plans"], [["written_by+", "has_genre+"]])
        self.assertEqual(
            parse_plan_response('{"plans":[{"["written_by+","release_year+"]"}]}')["plans"],
            [["written_by+", "release_year+"]],
        )

    def test_invalid_actions_and_depth_rejected(self):
        parsed = parse_plan_response('{"plans":[["unknown+"],["release_year+","release_year+","release_year+","release_year+"]]}')
        self.assertEqual(parsed["plans"], [])
        self.assertFalse(parsed["parse_ok"])

    def test_profile_is_only_in_last_user_message(self):
        msgs = build_messages("who acted in [The Last Supper]?", topic_profile={"starred_actors+": 4})
        self.assertIn("starred_actors+ (4)", msgs[-1]["content"])
        self.assertTrue(msgs[-2]["role"] == "assistant")
        self.assertTrue(json.loads(msgs[-2]["content"])["plans"])


if __name__ == "__main__":
    unittest.main()
