"""The shared saved-byte margin gate used by the CLI, MCP and Web console."""
import unittest

from machaon.check import apply_margin_gate


class TestMarginGate(unittest.TestCase):
    def test_single_fact_above_policy_passes(self):
        payload = {
            "passed": True,
            "metrics": {"min_margin": 0.375},
        }
        result = apply_margin_gate(payload, 0.25)
        self.assertTrue(result["margin_passed"])
        self.assertTrue(result["overall_passed"])
        self.assertEqual(result["min_margin"], 0.25)
        self.assertEqual(result["observed_min_margin"], 0.375)
        self.assertEqual(result["status"], "pass")

    def test_single_fact_below_policy_fails(self):
        payload = {
            "passed": True,
            "metrics": {"min_margin": 0.125},
        }
        result = apply_margin_gate(payload, 0.25)
        self.assertFalse(result["margin_passed"])
        self.assertFalse(result["overall_passed"])
        self.assertTrue(result["passed"])
        self.assertEqual(result["observed_min_margin"], 0.125)
        self.assertEqual(result["status"], "margin_failed")

    def test_a_missing_margin_fails_the_gate(self):
        payload = {"passed": True, "metrics": {"accuracy": 1.0}}
        result = apply_margin_gate(payload, 0.25)
        self.assertFalse(result["margin_passed"])
        self.assertFalse(result["overall_passed"])
        self.assertIsNone(result["observed_min_margin"])

    def test_every_fact_must_keep_the_margin(self):
        payload = {
            "passed": True,
            "facts": [
                {"passed": True, "metrics": {"min_margin": 0.5}},
                {"passed": True, "metrics": {"min_margin": 0.1}},
            ],
        }
        result = apply_margin_gate(payload, 0.25)
        self.assertFalse(result["margin_passed"])
        self.assertFalse(result["overall_passed"])
        self.assertTrue(result["facts"][0]["overall_passed"])
        self.assertFalse(result["facts"][1]["overall_passed"])
        self.assertEqual(result["facts"][0]["status"], "pass")
        self.assertEqual(result["facts"][1]["status"], "margin_failed")

    def test_one_fact_without_a_margin_fails_the_gate(self):
        payload = {
            "passed": True,
            "facts": [
                {"passed": True, "metrics": {"min_margin": 0.5}},
                {"passed": True, "metrics": {"accuracy": 1.0}},
            ],
        }
        result = apply_margin_gate(payload, 0.25)
        self.assertFalse(result["margin_passed"])
        self.assertEqual(result["facts"][1]["status"], "margin_failed")

    def test_no_policy_keeps_the_accuracy_verdict(self):
        payload = {"passed": True, "metrics": {"min_margin": 0.1}}
        result = apply_margin_gate(payload)
        self.assertNotIn("margin_passed", result)
        self.assertTrue(result["overall_passed"])
        self.assertEqual(result["status"], "pass")


if __name__ == "__main__":
    unittest.main()
