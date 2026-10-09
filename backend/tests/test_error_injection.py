import unittest
from unittest.mock import patch

import pandas as pd

from backend.experiments.error_injection import (
    _was_caught,
    inject_wrong_amount,
    run_experiment,
)


class WrongAmountInjectionTests(unittest.TestCase):
    def test_replaces_repeated_and_comma_formatted_amounts_only(self):
        report = {
            "summary": "Transferred ₹73,328.47, then repeated 73328.47; step 120.",
            "pattern": "Para 23 and account C7332847 are unrelated.",
            "reasoning": "The amount was 73,328.47.",
            "evidence": ["Amount: ₹73,328.47", "Other amount: 83,328.47"],
        }

        corrupted = inject_wrong_amount(report, 73328.47)

        self.assertEqual(
            corrupted["summary"],
            "Transferred ₹83,328.47, then repeated 83328.47; step 120.",
        )
        self.assertEqual(corrupted["reasoning"], "The amount was 83,328.47.")
        self.assertEqual(corrupted["evidence"][0], "Amount: ₹83,328.47")
        self.assertEqual(corrupted["evidence"][1], "Other amount: 83,328.47")
        self.assertEqual(
            report["summary"],
            "Transferred ₹73,328.47, then repeated 73328.47; step 120.",
        )
        self.assertEqual(
            corrupted["pattern"], "Para 23 and account C7332847 are unrelated."
        )

    def test_rejects_report_without_a_safe_amount_token(self):
        with self.assertRaisesRegex(ValueError, "Could not safely inject wrong amount"):
            inject_wrong_amount({"summary": "Para 23", "evidence": []}, 73328.47)

    def test_was_caught_accepts_comma_formatted_unsupported_claim(self):
        claims = [
            {
                "claim_text": "Amount: ₹83,328.47",
                "verification_status": "Unsupported",
                "failure_type": "Contradicted by Evidence",
            }
        ]
        self.assertTrue(_was_caught(claims, 83328.47)["caught"])

    @patch("backend.experiments.error_injection.time.sleep")
    @patch("backend.experiments.error_injection.verify")
    @patch("backend.experiments.error_injection.draft")
    @patch("backend.experiments.error_injection.retrieve")
    @patch("backend.experiments.error_injection.detect")
    @patch("backend.experiments.error_injection.pd.read_csv")
    def test_experiment_records_verifier_omission_as_a_miss(
        self, read_csv, detect, retrieve, draft, verify, _sleep
    ):
        read_csv.return_value = pd.DataFrame(
            [{"amount": 73328.47, "nameOrig": "C111", "nameDest": "M222", "isFraud": 1}]
        )
        detect.return_value = {"suspicious": True, "fraud_category": "account_drained"}
        retrieve.return_value = []
        draft.return_value = {
            "summary": "Cash-out of ₹73,328.47 from ACC_masked.",
            "pattern": "account draining",
            "reasoning": "The amount 73,328.47 drained the account.",
            "evidence": ["Amount: 73,328.47"],
        }
        verify.side_effect = [
            [],  # clean report
            [
                {
                    "claim_text": "amount 73,328.47",
                    "verification_status": "Supported",
                    "failure_type": None,
                }
            ],
            [],  # fake relationship
            [],  # bad citation
        ]

        result = run_experiment(n_transactions=1)[0]

        self.assertFalse(result["wrong_amount"]["caught"])
        self.assertIn("83,328.47", result["corrupted_amount_report"]["summary"])
        self.assertEqual(result["amount_claims"][0]["verification_status"], "Supported")
        self.assertIn("original_report", result)


if __name__ == "__main__":
    unittest.main()
