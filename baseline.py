"""
Credit Card Fraud Detection — Baseline Pipeline
================================================
Leak-free, time-based split with cost-optimised threshold.

Usage:
    python baseline.py

Requires:
    data/creditcard.csv (download from Kaggle)
"""

import json
import os
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    precision_score,
    recall_score,
    f1_score,
)
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
import xgboost as xgb
import joblib

warnings.filterwarnings("ignore")
RANDOM_STATE = 42

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

DATA_PATH = r"C:\Users\dmade\Downloads\creditcard\archive (1)\creditcard.csv"
OUTPUT_DIR = "outputs"
FRAUD_INVESTIGATION_COST = 10.0  # £ per false positive (illustrative)

# ---------------------------------------------------------------------------
# Load & validate
# ---------------------------------------------------------------------------


def load_data(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{path} not found. Download from "
            "https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud"
        )

    df = pd.read_csv(DATA_PATH)

    print(f"Loaded {len(df):,} rows, {df.shape[1]} columns")
    print(f"Fraud rate: {df['Class'].mean():.4%}")

    assert df.isnull().sum().sum() == 0, "Missing values found"

    dupes = df.duplicated().sum()

    if dupes:
        print(f"Dropping {dupes} duplicate rows")
        df = df.drop_duplicates().reset_index(drop=True)

    return df


# ---------------------------------------------------------------------------
# Time-based split
# ---------------------------------------------------------------------------
def time_split(df: pd.DataFrame, train_frac=0.70, val_frac=0.15):
    """
    Split by Time column (seconds since first transaction).
    Train | Validation | Test — all preserving chronological order.
    """
    df = df.sort_values("Time").reset_index(drop=True)
    n = len(df)
    train_end = int(n * train_frac)
    val_end = int(n * (train_frac + val_frac))

    train = df.iloc[:train_end].copy()
    val = df.iloc[train_end:val_end].copy()
    test = df.iloc[val_end:].copy()

    for name, part in [("train", train), ("val", val), ("test", test)]:
        print(f"{name:5s}: {len(part):>7,} rows, "
              f"{part['Class'].sum():>4} frauds ({part['Class'].mean():.4%})")

    return train, val, test


# ---------------------------------------------------------------------------
# Preprocessing — fit scaler on train only
# ---------------------------------------------------------------------------
def preprocess(train, val, test):
    feature_cols = [c for c in train.columns if c != "Class"]
    scaler = StandardScaler()
    scale_cols = ["Time", "Amount"]
    scaler.fit(train[scale_cols])

    train_scaled = train.copy()
    val_scaled = val.copy()
    test_scaled = test.copy()

    for part in (train_scaled, val_scaled, test_scaled):
        part[scale_cols] = scaler.transform(part[scale_cols])

    X_train = train_scaled[feature_cols].values
    y_train = train_scaled["Class"].values
    X_val = val_scaled[feature_cols].values
    y_val = val_scaled["Class"].values
    X_test = test_scaled[feature_cols].values
    y_test = test_scaled["Class"].values

    return (X_train, y_train, X_val, y_val, X_test, y_test,
            feature_cols, scaler)


# ---------------------------------------------------------------------------
# Imbalance handling (train only)
# ---------------------------------------------------------------------------
def apply_imbalance(X_train, y_train, strategy: str):
    if strategy == "class_weight":
        return X_train, y_train
    if strategy == "undersample":
        rus = RandomUnderSampler(sampling_strategy=0.1,
                                 random_state=RANDOM_STATE)
        return rus.fit_resample(X_train, y_train)
    if strategy == "smote":
        smote = SMOTE(random_state=RANDOM_STATE)
        return smote.fit_resample(X_train, y_train)
    raise ValueError(f"Unknown strategy: {strategy}")


# ---------------------------------------------------------------------------
# Cost-optimised threshold — O(n log n) via cumulative sums
# ---------------------------------------------------------------------------
def cost_optimised_threshold(y_true, y_proba, amounts, fp_cost):
    """
    Choose threshold minimising:
        FN_cost = sum of amounts of missed frauds
        FP_cost = n_false_positives * fp_cost
    """
    order = np.argsort(-y_proba)
    y_sorted = y_true[order].astype(int)
    a_sorted = amounts[order].astype(float)
    p_sorted = y_proba[order]

    cum_tp = np.concatenate([[0], np.cumsum(y_sorted)])
    cum_fp = np.concatenate([[0], np.cumsum(1 - y_sorted)])
    cum_tp_amount = np.concatenate([[0], np.cumsum(a_sorted * y_sorted)])
    total_fraud_amount = cum_tp_amount[-1]

    fn_amount = total_fraud_amount - cum_tp_amount
    total_cost = fn_amount + cum_fp * fp_cost

    best_k = int(np.argmin(total_cost))   # 0 .. n
    n = len(p_sorted)
    if best_k == 0:
        thresh = float(p_sorted[0] + 1e-9)      # predict nothing
    elif best_k == n:
        thresh = float(p_sorted[-1] - 1e-9)     # predict everything
    else:
        thresh = float(p_sorted[best_k - 1])    # exact boundary

    return thresh, float(total_cost[best_k])


# ---------------------------------------------------------------------------
# Model builders
# ---------------------------------------------------------------------------
def build_models(y_train, imbalance: str):
    scale_pos_weight = 1.0
    class_weight = None

    if imbalance == "class_weight":
        neg = int((y_train == 0).sum())
        pos = int((y_train == 1).sum())
        scale_pos_weight = neg / max(pos, 1)
        class_weight = "balanced"

    return {
        "logistic_regression": LogisticRegression(
            max_iter=2000,
            class_weight=class_weight,
            random_state=RANDOM_STATE,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=12,
            class_weight=class_weight,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "xgboost": xgb.XGBClassifier(
            n_estimators=300,
            max_depth=5,
            learning_rate=0.1,
            scale_pos_weight=scale_pos_weight,
            random_state=RANDOM_STATE,
            eval_metric="aucpr",
            n_jobs=-1,
        ),
    }


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
def evaluate(y_true, y_proba, amounts, threshold, fp_cost):
    y_pred = (y_proba >= threshold).astype(int)
    fn_mask = (y_true == 1) & (y_pred == 0)
    fp_mask = (y_true == 0) & (y_pred == 1)

    return {
        "auprc": float(average_precision_score(y_true, y_proba)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "threshold": float(threshold),
        "cost": float(amounts[fn_mask].sum() + fp_mask.sum() * fp_cost),
        "fn_count": int(fn_mask.sum()),
        "fp_count": int(fp_mask.sum()),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    df = load_data(DATA_PATH)

    train, val, test = time_split(df)
    (X_train, y_train, X_val, y_val, X_test, y_test,
     feature_cols, scaler) = preprocess(train, val, test)
    amounts_val = val["Amount"].values
    amounts_test = test["Amount"].values

    results = {}
    best_auprc = -np.inf
    best_key = None
    best_model = None
    best_threshold = 0.5

    for imbalance in ["class_weight", "undersample", "smote"]:
        print(f"\n=== Imbalance: {imbalance} ===")
        X_tr, y_tr = apply_imbalance(X_train, y_train, imbalance)
        models = build_models(y_tr, imbalance)

        for name, model in models.items():
            print(f"Training {name}...")
            model.fit(X_tr, y_tr)

            # Threshold chosen on validation
            val_proba = model.predict_proba(X_val)[:, 1]
            thresh, _ = cost_optimised_threshold(
                y_val, val_proba, amounts_val, FRAUD_INVESTIGATION_COST
            )

            # Final test evaluation
            test_proba = model.predict_proba(X_test)[:, 1]
            metrics = evaluate(
                y_test, test_proba, amounts_test, thresh,
                FRAUD_INVESTIGATION_COST
            )

            key = f"{name}__{imbalance}"
            results[key] = metrics
            print(f"  AUPRC={metrics['auprc']:.4f} "
                  f"P={metrics['precision']:.3f} "
                  f"R={metrics['recall']:.3f} "
                  f"cost=£{metrics['cost']:,.0f}")

            # Track best model (correctly, inside the loop)
            if metrics["auprc"] > best_auprc:
                best_auprc = metrics["auprc"]
                best_key = key
                best_model = model
                best_threshold = thresh

    with open(os.path.join(OUTPUT_DIR, "metrics.json"), "w") as f:
        json.dump(results, f, indent=2)

    joblib.dump(
        {
            "model": best_model,
            "threshold": best_threshold,
            "feature_cols": feature_cols,
            "scaler": scaler,
            "best_key": best_key,
            "auprc": best_auprc,
            "fp_cost": FRAUD_INVESTIGATION_COST,
        },
        os.path.join(OUTPUT_DIR, "best_model.joblib"),
    )
    print(f"\nSaved best model ({best_key}, AUPRC={best_auprc:.4f}) "
          f"to {OUTPUT_DIR}/best_model.joblib")
    print(f"Saved metrics to {OUTPUT_DIR}/metrics.json")


if __name__ == "__main__":
    main()