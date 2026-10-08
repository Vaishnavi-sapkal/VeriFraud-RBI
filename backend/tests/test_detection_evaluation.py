import pandas as pd

from backend.agents.detection import detect


if __name__ == "__main__":
    df = pd.read_csv("backend/data/flagged_transactions.csv")
    tp = fp = tn = fn = 0

    for _, row in df.iterrows():
        txn = row.to_dict()
        result = detect(txn)
        predicted = result["suspicious"]
        actual = bool(txn["isFraud"])

        if predicted and actual:
            tp += 1
        elif predicted and not actual:
            fp += 1
        elif not predicted and not actual:
            tn += 1
        elif not predicted and actual:
            fn += 1

    print(f"TP={tp} FP={fp} TN={tn} FN={fn}")
    precision = tp / (tp + fp) if (tp + fp) else 0
    recall = tp / (tp + fn) if (tp + fn) else 0
    print(f"Precision={precision:.2f} Recall={recall:.2f}")
