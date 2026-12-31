"""Evaluate the saved detection model on the project's sample transactions."""

import unittest
from pathlib import Path

import joblib
import pandas as pd

from backend.agents.detection import MODEL_PATH, detect

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "backend" / "data" / "flagged_transactions.csv"


class SavedModelTests(unittest.TestCase):
    def test_saved_model_on_sample_transactions(self):
        # Load the real artifact directly; this test deliberately uses no mock.
        bundle = joblib.load(MODEL_PATH)
        print(f"Model: {bundle.get('name', type(bundle['model']).__name__)}")
        print(f"Feature set: {bundle.get('feature_set', 'unspecified')}")
        print(f"Threshold: {bundle['threshold']:.6f}")

        rows = pd.read_csv(DATA_PATH).to_dict("records")
        rows_checked = 0
        fraud_total = 0
        fraud_caught = 0
        genuine_total = 0
        genuine_flagged = 0

        for row in rows:
            # Keep the label solely for scoring; detect() receives no isFraud.
            actual_fraud = bool(row.pop("isFraud"))
            predicted_fraud = bool(detect(row)["suspicious"])
            rows_checked += 1

            if actual_fraud:
                fraud_total += 1
                fraud_caught += int(predicted_fraud)
            else:
                genuine_total += 1
                genuine_flagged += int(predicted_fraud)

        print(f"Rows checked: {rows_checked}")
        print(f"Fraud caught: {fraud_caught} / {fraud_total}")
        print(f"Genuine rows flagged: {genuine_flagged} / {genuine_total}")
        self.assertGreater(rows_checked, 0)


if __name__ == "__main__":
    unittest.main()
