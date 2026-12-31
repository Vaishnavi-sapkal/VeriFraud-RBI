"""Train and compare fraud classifiers on the full PaySim dataset.

Run from the project root:
    python -m backend.ml.train --data backend/data/raw/paysim.csv
"""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_curve
from xgboost import XGBClassifier

from backend.ml.features import FEATURE_SETS, FRAUD_TYPES, build_features

ROOT = Path(__file__).resolve().parents[1]
DEMO_CSV = ROOT / "data" / "flagged_transactions.csv"
MODEL_PATH = ROOT / "models" / "detector.joblib"
METRICS_PATH = ROOT / "models" / "metrics.json"
SEED = 42


def load_data(path: Path) -> pd.DataFrame:
    """Read in chunks and keep only the types where fraud can occur."""
    chunks = pd.read_csv(path, chunksize=500_000)
    df = pd.concat((c[c["type"].isin(FRAUD_TYPES)] for c in chunks), ignore_index=True)
    return df.drop(columns=["nameDest"])


def drop_demo_rows(df: pd.DataFrame) -> pd.DataFrame:
    """The dashboard's 180 rows must never be seen during training."""
    if not DEMO_CSV.exists():
        return df
    def key(frame):
        return pd.MultiIndex.from_arrays([frame["step"], frame["amount"].round(2), frame["nameOrig"]])
    keep = ~key(df).isin(key(pd.read_csv(DEMO_CSV)))
    print(f"Held out {(~keep).sum()} rows that appear in the demo CSV")
    return df[keep]


def time_split(df: pd.DataFrame):
    """Oldest ~70% to train, next ~15% to validate, newest ~15% to test."""
    first, second = df["step"].quantile([0.70, 0.85])
    return (
        df[df["step"] <= first],
        df[(df["step"] > first) & (df["step"] <= second)],
        df[df["step"] > second],
    )


def best_threshold(y_true, scores) -> float:
    """Threshold with the best F1, chosen on VALIDATION data only."""
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    f1 = 2 * precision[:-1] * recall[:-1] / np.clip(precision[:-1] + recall[:-1], 1e-12, None)
    return float(thresholds[int(np.argmax(f1))])


def evaluate(y_true, predicted, scores=None) -> dict:
    tn, fp, fn, tp = confusion_matrix(y_true, predicted, labels=[0, 1]).ravel()
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    result = {
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1": round(float(2 * precision * recall / (precision + recall)) if precision + recall else 0.0, 4),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
    }
    if scores is not None:
        result["average_precision"] = round(float(average_precision_score(y_true, scores)), 4)
    return result


def make_models(positive: int, negative: int) -> dict:
    return {
        "random_forest": RandomForestClassifier(
            n_estimators=100, max_depth=12, min_samples_leaf=5, max_samples=0.3,
            class_weight="balanced_subsample", n_jobs=-1, random_state=SEED,
        ),
        "xgboost": XGBClassifier(
            n_estimators=500, max_depth=6, learning_rate=0.05, subsample=0.8,
            colsample_bytree=0.8, scale_pos_weight=float(np.sqrt(negative / positive)),
            eval_metric="aucpr", early_stopping_rounds=30, tree_method="hist",
            n_jobs=-1, random_state=SEED,
        ),
    }


def rule_baseline(df: pd.DataFrame) -> np.ndarray:
    """The old detect() logic, so old and new are compared on the same rows."""
    drained = (df["oldbalanceOrg"] > 0) & (df["newbalanceOrig"] == 0) & (df["amount"] >= df["oldbalanceOrg"])
    return (drained | (df["isFlaggedFraud"] == 1)).astype(int).to_numpy()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--deploy", choices=list(FEATURE_SETS), default="pre_balance",
                        help="feature set used by the saved model")
    args = parser.parse_args()

    df = drop_demo_rows(load_data(args.data))
    train, val, test = time_split(df)
    for name, part in (("train", train), ("val", val), ("test", test)):
        print(f"{name}: {len(part):,} rows, {int(part['isFraud'].sum()):,} fraud")
        if part["isFraud"].nunique() < 2:
            raise SystemExit(f"The {name} split needs both fraud and genuine rows. Use the full dataset.")

    x = {name: build_features(part) for name, part in (("train", train), ("val", val), ("test", test))}
    y = {name: part["isFraud"].to_numpy() for name, part in (("train", train), ("val", val), ("test", test))}

    report = {
        "rows": {"train": len(train), "val": len(val), "test": len(test)},
        "baselines_on_test": {
            "old_rule": evaluate(y["test"], rule_baseline(test)),
            "isFlaggedFraud": evaluate(y["test"], test["isFlaggedFraud"].to_numpy()),
        },
        "models": {},
    }
    best = None

    for set_name, columns in FEATURE_SETS.items():
        for model_name, model in make_models(int(y["train"].sum()), int((y["train"] == 0).sum())).items():
            print(f"Training {model_name} on {set_name} ...", flush=True)
            extra = {}
            if model_name == "xgboost":
                extra = {"eval_set": [(x["val"][columns], y["val"])], "verbose": False}
            model.fit(x["train"][columns], y["train"], **extra)

            val_scores = model.predict_proba(x["val"][columns])[:, 1]
            test_scores = model.predict_proba(x["test"][columns])[:, 1]
            threshold = best_threshold(y["val"], val_scores)
            val_ap = float(average_precision_score(y["val"], val_scores))
            metrics = evaluate(y["test"], (test_scores >= threshold).astype(int), test_scores)
            report["models"][f"{model_name}__{set_name}"] = {
                **metrics, "threshold": threshold, "val_average_precision": round(val_ap, 4),
            }

            # Pick the winner on validation, never on test.
            if set_name == args.deploy and (best is None or val_ap > best["val_ap"]):
                if model_name == "random_forest":
                    model.set_params(n_jobs=1)  # much faster for one row at a time
                best = {"model": model, "name": model_name, "features": columns,
                        "feature_set": set_name, "threshold": threshold, "val_ap": val_ap}

    report["deployed"] = f"{best['name']}__{best['feature_set']}"
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")

    table = pd.DataFrame({**report["baselines_on_test"], **report["models"]}).T
    print("\nTEST RESULTS")
    print(table[["precision", "recall", "f1", "average_precision", "fp", "fn"]].to_string())
    print(f"\nSaved {best['name']} ({best['feature_set']}) to {MODEL_PATH}")


if __name__ == "__main__":
    main()