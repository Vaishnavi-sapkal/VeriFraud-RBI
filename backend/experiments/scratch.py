import pandas as pd

from backend.agents.detection import detect
from backend.agents.investigation import draft
from backend.agents.retrieval import retrieve
from backend.agents.verification import verify
from backend.experiments.error_injection import inject_wrong_amount
from backend.utils.privacy import mask_pii

df = pd.read_csv("backend/data/flagged_transactions.csv")

for idx in [19, 97, 120]:
    transaction = df.iloc[idx].to_dict()
    flags = detect(transaction)
    provisions = retrieve(flags["fraud_category"])
    masked_txn = mask_pii(transaction)
    llm_txn = masked_txn.copy()
    llm_txn.pop("isFraud", None)

    report = draft(llm_txn, provisions)
    wrong_amount = round(transaction["amount"] + 10000, 2)
    corrupted = inject_wrong_amount(report, transaction["amount"])
    claims = verify(corrupted, llm_txn, provisions)

    print(
        f"\n{'=' * 20} Transaction {idx} — real amount: {transaction['amount']}, wrong_amount target: {wrong_amount} {'=' * 20}"
    )
    for c in claims:
        print(
            f"  [{c['claim_type']}] {c['claim_text']} -> {c['verification_status']} ({c['failure_type']})"
        )
