import pandas as pd
from backend.agents.detection import detect

df = pd.read_csv('backend/data/flagged_transactions.csv')

for _, row in df.iterrows():
    transaction = row.to_dict()
    result = detect(transaction)
    print(transaction['nameOrig'], transaction['type'], '->', result)