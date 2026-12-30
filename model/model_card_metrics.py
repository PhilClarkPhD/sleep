"""
Compute the numbers for a model card: held-out metrics (from train.py's saved test
predictions) plus leave-one-animal-out (LOO) metrics with the model's tuned
hyperparameters. LOO is the honest estimate for a new animal.

Usage (repo root, venv active, feature store present):

    python -m model.model_card_metrics XGBoost_1.3.0

Writes model_artifacts/<model_id>/<model_id>_model_card_metrics.json and prints a
summary. Takes a minute or two (one model fit per animal). Then update
docs/MODEL_CARD.md by hand from the JSON.
"""

import argparse
import json
import os
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier

REPO_ROOT = Path(__file__).resolve().parent.parent
LABELS = ["Wake", "Non REM", "REM"]
META_KEYS = [
    "model_version", "timestamp", "feature_store_table", "feature_cols",
    "n_total_rows", "n_train_rows", "n_test_rows", "best_params", "normalization",
    "feature_code_version", "use_rule_based_filter", "feature_importances", "label_encoder",
]


def summarize(y_true, y_pred) -> dict:
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=LABELS, zero_division=0)
    return {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "kappa": float(cohen_kappa_score(y_true, y_pred)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted")),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro")),
        "per_class": {
            label: {
                "precision": float(p[i]),
                "recall": float(r[i]),
                "f1": float(f[i]),
                "support": int(s[i]),
            }
            for i, label in enumerate(LABELS)
        },
        "confusion": confusion_matrix(y_true, y_pred, labels=LABELS).tolist(),
    }


def run(model_id: str, feature_store_dir: str = "feature_store", group_col: str = "ID_day") -> dict:
    os.chdir(REPO_ROOT)
    model_dir = Path("model_artifacts") / model_id
    model, meta, _ = joblib.load(model_dir / f"{model_id}.pkl")
    cols = meta["feature_cols"]

    store_path = Path(feature_store_dir) / meta["feature_store_table"]
    if not store_path.exists():
        sys.exit(
            f"Feature store {store_path} not found. Rebuild it (docs/guides/RETRAIN_MODEL.md, step 1) "
            "or pass --feature-store-dir."
        )
    df = pd.read_csv(store_path)
    df = df[df["score"] != "Unscored"].reset_index(drop=True)

    out = {"model_id": model_id, "metadata": {k: meta.get(k) for k in META_KEYS}}

    # 1. Held-out time split: train.py's saved test predictions (last 25% of each animal's day).
    test_path = model_dir / f"{model_id}_test_data.csv"
    if test_path.exists():
        test = pd.read_csv(test_path)
        out["holdout"] = summarize(test["score"].values, test["predicted_score"].values)
    else:
        print(f"No {test_path.name}; skipping held-out metrics")

    # 2. Leave-one-animal-out with the tuned hyperparameters.
    params = dict(meta["best_params"])
    params.pop("tree_method", None)
    groups = df[group_col].values
    y_all = df["score"].values
    loo_pred = np.empty(len(df), dtype=object)
    per_animal = {}
    for g in np.unique(groups):
        test_mask = groups == g
        train_mask = ~test_mask
        enc = LabelEncoder().fit(y_all[train_mask])
        m = XGBClassifier(**params, tree_method="hist")
        m.fit(df.loc[train_mask, cols], enc.transform(y_all[train_mask]))
        pred = enc.inverse_transform(m.predict(df.loc[test_mask, cols]))
        loo_pred[test_mask] = pred
        per_animal[g] = summarize(y_all[test_mask], pred)
        rem = per_animal[g]["per_class"]["REM"]
        print(f"{g:16s} kappa={per_animal[g]['kappa']:.3f}  REM recall={rem['recall']:.3f}  REM precision={rem['precision']:.3f}", flush=True)

    out["loo_pooled"] = summarize(y_all, loo_pred)
    out["loo_per_animal"] = per_animal
    out["label_distribution"] = {label: int((y_all == label).sum()) for label in LABELS}

    out_path = model_dir / f"{model_id}_model_card_metrics.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)

    pooled = out["loo_pooled"]
    print("\nLOO pooled: accuracy %.3f  kappa %.3f  balanced acc %.3f" % (pooled["accuracy"], pooled["kappa"], pooled["balanced_accuracy"]))
    for label in LABELS:
        c = pooled["per_class"][label]
        print(f"  {label:8s} precision {c['precision']:.3f}  recall {c['recall']:.3f}  f1 {c['f1']:.3f}")
    print(f"\nSaved {out_path}")
    return out


def main():
    parser = argparse.ArgumentParser(description="Held-out + leave-one-animal-out metrics for a model card")
    parser.add_argument("model_id", help="e.g. XGBoost_1.3.0 (folder name under model_artifacts/)")
    parser.add_argument("--feature-store-dir", default="feature_store")
    parser.add_argument("--group-col", default="ID_day")
    args = parser.parse_args()
    run(args.model_id, args.feature_store_dir, args.group_col)


if __name__ == "__main__":
    main()
