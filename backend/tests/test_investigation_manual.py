import pandas as pd
from backend.agents.detection import detect
from backend.agents.retrieval import retrieve
from backend.agents.investigation import draft

df = pd.read_csv('backend/data/flagged_transactions.csv')

transaction = df.iloc[0].to_dict()
detection = detect(transaction)
provisions = retrieve(detection['fraud_category'])
report = draft(transaction, provisions)
print(report)
print(provisions)