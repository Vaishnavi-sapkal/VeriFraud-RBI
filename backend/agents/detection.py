from typing import Any


def detect(transaction: dict[str, Any]) -> dict[str, bool | str | float]:
    is_fraud = transaction.get("isFraud", 0) == 1
    is_flagged = transaction.get("isFlaggedFraud", 0) == 1
    suspicious = is_fraud or is_flagged

    amount = _number(transaction.get("amount"))
    old_origin = _number(transaction.get("oldbalanceOrg"))
    new_origin = _number(transaction.get("newbalanceOrig"))
    old_destination = _number(transaction.get("oldbalanceDest"))
    new_destination = _number(transaction.get("newbalanceDest"))

    origin_drained = old_origin > 0 and new_origin == 0 and amount >= old_origin
    destination_unchanged = amount > 0 and new_destination == old_destination

    if is_flagged:
        category = "flagged_transfer"
    elif origin_drained and destination_unchanged:
        category = "balance_inconsistency"
    elif origin_drained:
        category = "account_drained"
    elif suspicious:
        category = "reported_fraud"
    else:
        category = "none"

    confidence = 0.99 if is_flagged else 0.95 if is_fraud else 0.0
    return {
        "suspicious": suspicious,
        "fraud_category": category,
        "confidence": confidence,
    }


def _number(value: Any) -> float:
    try:
        return float(value or 0)
    except (TypeError, ValueError):
        return 0.0
