import pandas as pd
from backend.agents.detection import detect
from backend.agents.retrieval import retrieve
from backend.agents.investigation import draft
from backend.utils.privacy import mask_pii

df = pd.read_csv('backend/data/flagged_transactions.csv')

transaction = df.iloc[0].to_dict()
detection = detect(transaction)
provisions = retrieve(detection['fraud_category'])
masked_txn = mask_pii(transaction)
report = draft(masked_txn, provisions)
print(report)
print(provisions)