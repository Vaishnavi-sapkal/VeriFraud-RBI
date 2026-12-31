"""Features shared by training and serving, so the two can never drift apart."""

import numpy as np
import pandas as pd

FRAUD_TYPES = ("TRANSFER", "CASH_OUT")  # PaySim has fraud only in these two types

# Three feature sets, from most cautious to most generous.
_TRANSACTION = ["amount", "log_amount", "is_transfer"]
_PRE_BALANCE = _TRANSACTION + [
    "oldbalanceOrg", "oldbalanceDest", "amount_to_balance", "covers_balance", "dest_empty_before",
]
_ALL_BALANCES = _PRE_BALANCE + [
    "newbalanceOrig", "newbalanceDest", "origin_error", "dest_error",
]
FEATURE_SETS = {
    "transaction_only": _TRANSACTION,
    "pre_balance": _PRE_BALANCE,        # known BEFORE the transaction completes
    "all_balances": _ALL_BALANCES,      # includes after-the-fact values (leaky)
}

_RAW = ["amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest"]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Turn raw PaySim columns into model features. Missing numbers become 0."""
    x = pd.DataFrame(index=df.index)
    for column in _RAW:
        values = df[column] if column in df else pd.Series(0.0, index=df.index)
        x[column] = pd.to_numeric(values, errors="coerce").fillna(0.0).astype("float64")

    x["log_amount"] = np.log1p(x["amount"].clip(lower=0))
    x["is_transfer"] = (df["type"] == "TRANSFER").astype("int8")
    x["amount_to_balance"] = x["amount"] / (x["oldbalanceOrg"] + 1.0)
    x["covers_balance"] = ((x["oldbalanceOrg"] > 0) & (x["amount"] >= x["oldbalanceOrg"])).astype("int8")
    x["dest_empty_before"] = (x["oldbalanceDest"] == 0).astype("int8")
    x["origin_error"] = x["newbalanceOrig"] + x["amount"] - x["oldbalanceOrg"]
    x["dest_error"] = x["oldbalanceDest"] + x["amount"] - x["newbalanceDest"]
    return x