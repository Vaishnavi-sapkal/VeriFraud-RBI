"""
End-to-end test of the 4-agent fraud detection pipeline:
detect() -> retrieve() -> draft() -> verify()
"""

import json

from backend.agents.detection import detect
from backend.agents.retrieval import retrieve
from backend.agents.investigation import draft
from backend.agents.verification import verify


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

    print("\n=== STEP 3: draft() ===")
    report = draft(transaction, provisions)
    print(json.dumps(report, indent=2))

    print("\n=== STEP 4: verify() ===")
    claims = verify(report, transaction, provisions)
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
    sample_transaction = {
        "step": 1,
        "type": "TRANSFER",
        "amount": 50000.00,
        "nameOrig": "C123456789",
        "oldbalanceOrg": 50000.00,
        "newbalanceOrig": 0.00,
        "nameDest": "C987654321",
        "oldbalanceDest": 10000.00,
        "newbalanceDest": 60000.00,
        "isFraud": 1,
        "isFlaggedFraud": 0,
    }

    test_full_chain(sample_transaction)