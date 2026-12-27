"""
SHAP explanations for the best model from baseline.py.

Outputs:
  outputs/shap_global_bar.png        — mean |SHAP| per feature
  outputs/shap_beeswarm.png          — SHAP value distribution
  outputs/shap_waterfall_fraud.png   — local explanation, highest-risk fraud
  outputs/shap_waterfall_genuine.png — local explanation, highest-risk genuine
  outputs/shap_importance.json       — ranked feature importance
  outputs/pr_curve.png               — precision-recall curve on test set
  outputs/confusion_matrix.png       — confusion matrix at chosen threshold

Caveat: V1–V28 are PCA components. SHAP shows *which components* drive
predictions, not the underlying customer behaviour. Time and Amount are
directly interpretable.
"""

import json
import os

import joblib
import matplotlib
matplotlib.use("Agg")  # headless
import matplotlib.pyplot as plt
import numpy as np
import shap
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    ConfusionMatrixDisplay,
)

from baseline import load_data, time_split, DATA_PATH, OUTPUT_DIR, RANDOM_STATE

ARTIFACTS = os.path.join(OUTPUT_DIR, "best_model.joblib")
MAX_SAMPLES = 2000  # subsample for speed; raise for full fidelity


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _normalise_shap_output(explainer, shap_values):
    """
    Return (shap_values_2d, base_value_scalar).

    Handles:
      - TreeExplainer binary RF → list of two arrays or 3-D array (n, f, 2)
      - TreeExplainer XGB binary → 2-D array
      - LinearExplainer → 2-D array, scalar expected_value
    """
    if isinstance(shap_values, list):
        # older shap: [class0_array, class1_array]
        sv = shap_values[1]
        ev = explainer.expected_value
        base = float(np.ravel(ev)[-1])
    elif shap_values.ndim == 3:
        # newer shap: (n_samples, n_features, n_classes)
        sv = shap_values[:, :, 1]
        base = float(np.ravel(explainer.expected_value)[-1])
    else:
        sv = shap_values
        ev = explainer.expected_value
        base = float(ev) if np.isscalar(ev) else float(np.ravel(ev)[-1])
    return sv, base


def _waterfall(shap_values, base_value, X_sample, feature_cols,
               pick, label, out_path):
    exp = shap.Explanation(
        values=shap_values[pick],
        base_values=base_value,
        data=X_sample[pick],
        feature_names=feature_cols,   # list is fine here
    )
    plt.figure()
    shap.plots.waterfall(exp, max_display=12, show=False)
    plt.title(label)
    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.close()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    if not os.path.exists(ARTIFACTS):
        raise FileNotFoundError(
            f"{ARTIFACTS} not found. Run baseline.py first."
        )

    art = joblib.load(ARTIFACTS)
    model = art["model"]
    scaler = art["scaler"]
    feature_cols = art["feature_cols"]                # list — for pandas
    feature_cols_arr = np.array(feature_cols)         # ndarray — for shap
    threshold = float(art["threshold"])
    best_key = art["best_key"]
    auprc_meta = float(art["auprc"])
    print(f"Loaded {best_key} (AUPRC={auprc_meta:.4f}, "
          f"threshold={threshold:.3f})")

    # Re-create the test split exactly as baseline did
    df = load_data(DATA_PATH)
    _, _, test = time_split(df)

    # Scale Time and Amount with the train-fitted scaler
    test_scaled = test.copy()
    test_scaled[["Time", "Amount"]] = scaler.transform(
        test[["Time", "Amount"]]
    )
    X_test_scaled = test_scaled[feature_cols].values   # list, safe
    y_test = test["Class"].values
    amounts_test = test["Amount"].values

    # ---------- PR curve + confusion matrix ----------
    test_proba = model.predict_proba(X_test_scaled)[:, 1]

    prec, rec, _ = precision_recall_curve(y_test, test_proba)
    plt.figure(figsize=(6, 5))
    plt.plot(rec, prec, lw=2,
             label=f"AUPRC = {average_precision_score(y_test, test_proba):.3f}")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(f"Precision-Recall curve — {best_key}")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "pr_curve.png"), dpi=120)
    plt.close()

    y_pred = (test_proba >= threshold).astype(int)
    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay.from_predictions(
        y_test, y_pred, ax=ax, values_format="d"
    )
    ax.set_title(f"Confusion matrix @ threshold={threshold:.3f}")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "confusion_matrix.png"), dpi=120)
    plt.close()
    print("Saved PR curve and confusion matrix.")

    # ---------- Subsample for SHAP ----------
    fraud_idx = np.where(y_test == 1)[0]
    genuine_idx = np.where(y_test == 0)[0]
    n_gen = min(MAX_SAMPLES - len(fraud_idx), len(genuine_idx))
    rng = np.random.RandomState(RANDOM_STATE)
    sample_idx = np.concatenate([
        fraud_idx,
        rng.choice(genuine_idx, n_gen, replace=False),
    ])
    X_sample = X_test_scaled[sample_idx]
    y_sample = y_test[sample_idx]
    amounts_sample = amounts_test[sample_idx]

    print(f"Computing SHAP for {len(X_sample)} samples...")

    # ---------- SHAP values ----------
    try:
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_sample)
        shap_values, base_value = _normalise_shap_output(explainer, shap_values)
    except Exception:
        background = shap.sample(X_sample, 100, random_state=RANDOM_STATE)
        explainer = shap.LinearExplainer(model, background)
        shap_values = explainer.shap_values(X_sample)
        shap_values, base_value = _normalise_shap_output(explainer, shap_values)

    # ---------- Global bar (ndarray feature_names → fixes IndexError) ----------
    plt.figure()
    shap.summary_plot(
        shap_values, X_sample, feature_names=feature_cols_arr,
        plot_type="bar", show=False, max_display=15,
    )
    plt.title(f"Global feature importance — {best_key}")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "shap_global_bar.png"), dpi=120)
    plt.close()

    # ---------- Beeswarm ----------
    plt.figure()
    shap.summary_plot(
        shap_values, X_sample, feature_names=feature_cols_arr,
        show=False, max_display=15,
    )
    plt.title(f"SHAP value distribution — {best_key}")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "shap_beeswarm.png"), dpi=120)
    plt.close()

    # ---------- Importance ranking ----------
    mean_abs = np.abs(shap_values).mean(axis=0)
    order = np.argsort(mean_abs)[::-1]
    importance = [
        {"feature": feature_cols[i], "mean_abs_shap": float(mean_abs[i])}
        for i in order
    ]
    with open(os.path.join(OUTPUT_DIR, "shap_importance.json"), "w") as f:
        json.dump(importance, f, indent=2)
    print("Top 10 features:")
    for row in importance[:10]:
        print(f"  {row['feature']:>8s}  {row['mean_abs_shap']:.4f}")

    # ---------- Local waterfall: highest-risk fraud ----------
    proba_sample = model.predict_proba(X_sample)[:, 1]

    fraud_positions = np.where(y_sample == 1)[0]
    if len(fraud_positions):
        pick = fraud_positions[np.argmax(proba_sample[fraud_positions])]
        _waterfall(
            shap_values, base_value, X_sample, feature_cols,
            pick,
            f"Local explanation — fraud (p={proba_sample[pick]:.3f}, "
            f"amount=£{amounts_sample[pick]:.2f})",
            os.path.join(OUTPUT_DIR, "shap_waterfall_fraud.png"),
        )

    # ---------- Local waterfall: highest-risk genuine ----------
    genuine_positions = np.where(y_sample == 0)[0]
    if len(genuine_positions):
        pick = genuine_positions[np.argmax(proba_sample[genuine_positions])]
        _waterfall(
            shap_values, base_value, X_sample, feature_cols,
            pick,
            f"Local explanation — genuine but high-risk "
            f"(p={proba_sample[pick]:.3f}, "
            f"amount=£{amounts_sample[pick]:.2f})",
            os.path.join(OUTPUT_DIR, "shap_waterfall_genuine.png"),
        )

    print(f"\nSaved all SHAP outputs to {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()