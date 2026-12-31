import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from backend.agents import detection
from backend.ml.features import FEATURE_SETS, build_features


class FakeModel:
    def __init__(self, score):
        self.score = score

    def predict_proba(self, x):
        return np.array([[1 - self.score, self.score]])


def bundle(score):
    return {"model": FakeModel(score), "features": FEATURE_SETS["pre_balance"], "threshold": 0.5}


TXN = {"type": "TRANSFER", "amount": 1000.0, "oldbalanceOrg": 1000.0, "newbalanceOrig": 0.0,
       "oldbalanceDest": 0.0, "newbalanceDest": 0.0}


class DetectionTests(unittest.TestCase):
    def test_high_score_is_suspicious(self):
        with patch.object(detection, "_bundle", return_value=bundle(0.9)):
            result = detection.detect(TXN)
        self.assertEqual(result, {"suspicious": True, "fraud_category": "balance_inconsistency", "confidence": 0.9})

    def test_low_score_is_not_suspicious(self):
        with patch.object(detection, "_bundle", return_value=bundle(0.1)):
            self.assertFalse(detection.detect(TXN)["suspicious"])

    def test_other_types_skip_the_model(self):
        self.assertFalse(detection.detect({**TXN, "type": "PAYMENT"})["suspicious"])

    def test_labels_are_never_features(self):
        for columns in FEATURE_SETS.values():
            self.assertFalse({"isFraud", "isFlaggedFraud"} & set(columns))

    def test_pre_balance_ignores_after_values(self):
        changed = {**TXN, "newbalanceOrig": 999, "newbalanceDest": 999}
        a = build_features(pd.DataFrame([TXN]))[FEATURE_SETS["pre_balance"]]
        b = build_features(pd.DataFrame([changed]))[FEATURE_SETS["pre_balance"]]
        pd.testing.assert_frame_equal(a, b)


if __name__ == "__main__":
    unittest.main()