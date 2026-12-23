import json

import pandas as pd

from backend.agents.detection import detect
from backend.agents.investigation import draft
from backend.agents.retrieval import retrieve
from backend.agents.verification import verify
from backend.experiments.error_injection import (
    inject_bad_citation,
    inject_fake_relationship,
    inject_wrong_amount,
)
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

    print("\n=== ERROR INJECTION TESTS ===")

    wrong_amount_report = inject_wrong_amount(report, transaction["amount"])

    print("\n--- WRONG AMOUNT ---")
    print(json.dumps(wrong_amount_report, indent=2))

    fake_relationship_report = inject_fake_relationship(
        report, llm_txn["nameOrig"], llm_txn["nameDest"]
    )

    print("\n--- FAKE RELATIONSHIP ---")
    print(json.dumps(fake_relationship_report, indent=2))

    bad_citation_report = inject_bad_citation(report, provisions)

    print("\n--- BAD CITATION ---")
    print(json.dumps(bad_citation_report, indent=2))

    print("\n=== STEP 5: VERIFY CLEAN REPORT ===")

    clean_claims = verify(report, llm_txn, provisions)

    print("\n--- CLEAN REPORT CLAIMS ---")
    for i, c in enumerate(clean_claims, 1):
        print(f"\n{i}. [{c['claim_type']}] {c['claim_text']}")
        print(f"   Status: {c['verification_status']}", end="")
        if c.get("failure_type"):
            print(f" - {c['failure_type']}")
        else:
            print()

    print("\n=== STEP 6: VERIFY INJECTED ERRORS ===")

    def show_verification_result(error_name, corrupted_report):
        print(f"\n--- {error_name} ---")

        claims = verify(corrupted_report, llm_txn, provisions)

        for i, c in enumerate(claims, 1):
            print(f"\n{i}. [{c['claim_type']}] {c['claim_text']}")
            print(f"   Status: {c['verification_status']}", end="")

            if c.get("failure_type"):
                print(f" - {c['failure_type']}")
            else:
                print()

    show_verification_result("WRONG AMOUNT", wrong_amount_report)

    show_verification_result("FAKE RELATIONSHIP", fake_relationship_report)

    show_verification_result("BAD CITATION", bad_citation_report)

    return {
        "clean": clean_claims,
        "wrong_amount": verify(wrong_amount_report, llm_txn, provisions),
        "fake_relationship": verify(fake_relationship_report, llm_txn, provisions),
        "bad_citation": verify(bad_citation_report, llm_txn, provisions),
    }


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
    transaction = mixed_df.iloc[0].to_dict()
    test_full_chain(transaction)
