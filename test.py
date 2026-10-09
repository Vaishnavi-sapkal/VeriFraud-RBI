import json

import pandas as pd

from backend.agents.detection import detect
from backend.agents.investigation import draft
from backend.agents.retrieval import retrieve
from backend.agents.verification import verify
from backend.utils.privacy import mask_pii


def test_full_chain(transaction: dict):
    print("=== STEP 1: detect() ===")
    flags = detect(transaction)
    print(json.dumps(flags, indent=2))

    if not flags["suspicious"]:
        print("\nTransaction not flagged as suspicious — stopping here.")
        return None

    print("\n=== STEP 2: retrieve() ===")
    provisions = retrieve(flags["fraud_category"])
    for p in provisions:
        print(f"- {p['citation']}")

    print("\n=== STEP 3: mask_pii() ===")
    masked_txn = mask_pii(transaction)

    print("Original nameOrig:", transaction.get("nameOrig"))
    print("Masked nameOrig:", masked_txn.get("nameOrig"))
    print("Original nameDest:", transaction.get("nameDest"))
    print("Masked nameDest:", masked_txn.get("nameDest"))
    llm_txn = masked_txn.copy()
    llm_txn.pop("isFraud", None)

    print("\n=== STEP 4: draft() ===")
    report = draft(llm_txn, provisions)
    print(json.dumps(report, indent=2))

    print("\n=== STEP 5: verify() ===")
    claims = verify(report, llm_txn, provisions)
    print("\n=== CLAIMS EXTRACTED ===")
    for i, c in enumerate(claims, 1):
        print(f"\n{i}. [{c['claim_type']}] {c['claim_text']}")
        print(f"   Status: {c['verification_status']}", end="")
        if c.get("failure_type"):
            print(f" - {c['failure_type']}")
        else:
            print()

    return claims


if __name__ == "__main__":
    mixed_df = pd.read_csv("backend/data/flagged_transactions.csv")
    outcomes = {
        "true_positive": 0,
        "false_positive": 0,
        "true_negative": 0,
        "false_negative": 0,
    }

    for _, row in mixed_df.iterrows():
        transaction = row.to_dict()
        predicted_fraud = bool(detect(transaction)["suspicious"])
        actual_fraud = bool(transaction["isFraud"])

        if predicted_fraud and actual_fraud:
            outcomes["true_positive"] += 1
        elif predicted_fraud:
            outcomes["false_positive"] += 1
        elif actual_fraud:
            outcomes["false_negative"] += 1
        else:
            outcomes["true_negative"] += 1

    print(f"Transactions evaluated: {len(mixed_df)}")
    print(f"True Positives:  {outcomes['true_positive']}")
    print(f"False Positives: {outcomes['false_positive']}")
    print(f"True Negatives:  {outcomes['true_negative']}")
    print(f"False Negatives: {outcomes['false_negative']}")

    print("FULL PIPELINE TEST")
    transaction = mixed_df.iloc[10].to_dict()
    test_full_chain(transaction)
