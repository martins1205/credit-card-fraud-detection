# Credit Card Fraud Detection

Detecting fraudulent credit card transactions in a severely imbalanced dataset (**0.172% fraud rate**).

A leak-free, cost-sensitive pipeline comparing three imbalance strategies and three model families, with SHAP explainability and a FastAPI scoring endpoint.

---

## Overview

A naive model predicting “genuine” for every transaction achieves **99.83% accuracy** while catching **zero fraud**. This project addresses:

1. **Class imbalance** — only 1 fraud per ~578 genuine transactions
2. **Evaluation** — AUPRC instead of accuracy (per dataset authors’ recommendation)
3. **Data leakage** — time-based splits instead of random splits
4. **Cost sensitivity** — decision thresholds optimised for financial loss
5. **Explainability** — SHAP global and local explanations
6. **Deployment** — FastAPI scoring service with Docker support

---

## Dataset

- **Source:** [Kaggle — Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
- **Size:** 284,807 transactions, 31 columns
- **Fraud cases:** 492 (0.172%)
- **Features:** `Time`, `V1`–`V28` (PCA-transformed), `Amount`, `Class` (target)
- **Time span:** 2 days, September 2013, European cardholders
- **Duplicates:** 1,081 duplicate rows removed after full-row check

### Observed data characteristics

- Severe imbalance: 0.1727% positive class
- Long tails in several PCA components (e.g. `V7` ranges from about -44 to +121)
- Diurnal pattern: two busy periods with a quiet stretch between
- Fraud rate drifts between day 1 (train) and day 2 (test)

---

## Project Structure

```
credit-card-fraud/
├── README.md
├── requirements.txt
├── baseline.py          # Training, comparison, threshold optimisation
├── shap_explain.py      # PR curve, confusion matrix, SHAP explanations
├── app.py               # FastAPI scoring endpoint
├── test_api.py          # API smoke test
├── Dockerfile           # Container for the scoring API
├── data/
│   └── creditcard.csv   # Download from Kaggle
└── outputs/
    ├── metrics.json
    ├── best_model.joblib
    ├── pr_curve.png
    ├── confusion_matrix.png
    ├── shap_global_bar.png
    ├── shap_beeswarm.png
    ├── shap_waterfall_fraud.png
    ├── shap_waterfall_genuine.png
    └── shap_importance.json
```

---

## Methodology

```
creditcard.csv
  → data checks (missing values, duplicates)
  → time-based split: train (70%) | validation (15%) | test (15%)
  → scale Time and Amount (fit on train only)
  → imbalance handling (train only): class weights / undersampling / SMOTE
  → models: Logistic Regression, Random Forest, XGBoost
  → threshold chosen on validation set (cost-optimised)
  → final evaluation on test set (AUPRC, precision, recall, cost)
  → SHAP explanations
  → FastAPI scoring endpoint
```

### Key design decisions

| Decision | Rationale |
|---|---|
| **Time-based split** | Random splits leak future information; fraud patterns evolve |
| **Scale on train only** | Prevents leakage from validation/test statistics |
| **AUPRC as primary metric** | Accuracy is meaningless at 0.17% positive rate |
| **Cost-based threshold** | Default 0.5 is arbitrary; optimise for financial loss |
| **No SMOTE on test** | Resampling test data distorts evaluation |
| **Chronological split** | Train on day 1; validate/test on later day-2 periods |

### Splits (actual run)

| Split | Transactions | Frauds | Fraud rate |
|---|---:|---:|---:|
| Train | 198,608 | 366 | 0.1843% |
| Validation | 42,559 | 55 | 0.1292% |
| Test | 42,559 | 52 | 0.1222% |

### Imbalance handling (train only)

| Strategy | Description |
|---|---|
| **Class weights** | `class_weight='balanced'` in sklearn / `scale_pos_weight` in XGBoost |
| **Random undersampling** | Reduce majority class to 10:1 ratio |
| **SMOTE** | Synthetic minority oversampling |

### Cost-based threshold

The default threshold of 0.5 is arbitrary. Thresholds are chosen on the validation set to minimise:

```
Cost = sum(amount of missed frauds) + (number of false positives × investigation cost)
```

Assumptions: missed fraud costs the full transaction `Amount`; each false positive costs **£10** to investigate. These costs are illustrative — real values vary by issuer.

### Metrics

- **AUPRC** (primary) — recommended by dataset authors
- **Precision, Recall, F1** at the chosen threshold
- **Financial cost** on the test set

---

## Results

**Best model:** `random_forest__smote`  
**AUPRC:** **0.7857** · **Threshold:** **0.566** (cost-optimised on validation)

### Full model comparison (test set)

| Model | Imbalance | AUPRC | Precision | Recall | Cost |
|---|---|---:|---:|---:|---:|
| Logistic Regression | class_weight | 0.7102 | 0.943 | 0.635 | £3,090 |
| Random Forest | class_weight | 0.7784 | 0.582 | 0.750 | £2,652 |
| XGBoost | class_weight | 0.7598 | 0.619 | 0.750 | £2,612 |
| Logistic Regression | undersample | 0.5884 | 0.614 | 0.673 | £2,959 |
| Random Forest | undersample | 0.7469 | 0.672 | 0.750 | £2,562 |
| XGBoost | undersample | 0.7422 | 0.526 | 0.769 | £2,725 |
| Logistic Regression | smote | 0.7202 | 0.943 | 0.635 | £3,090 |
| **Random Forest** | **smote** | **0.7857** | **0.844** | **0.731** | **£2,443** |
| XGBoost | smote | 0.7672 | 0.783 | 0.692 | £2,800 |

### Confusion matrix — best model @ threshold 0.566

| | Predicted genuine | Predicted fraud |
|---|---:|---:|
| **True genuine** | 42,500 | 7 |
| **True fraud** | 14 | 38 |

- **Precision:** 84.4%
- **Recall:** 73.1%
- **F1:** ≈ 0.784
- **Cost breakdown:** missed fraud **£2,373** (97.1%) + false positives **£70** (2.9%) = **£2,443**
- **Cost per 1,000 transactions:** ≈ **£57.4**

### Key observations

- Random Forest + SMOTE achieves the best AUPRC and lowest cost.
- Logistic Regression with class weights or SMOTE gives high precision (0.943) but lower recall (0.635).
- Undersampling hurts Logistic Regression badly (AUPRC 0.588).
- **97% of total cost comes from the 14 missed frauds, not the 7 false alarms.** This justifies lowering the threshold if investigation cost is low.
- The test-set fraud rate is lower than train (0.122% vs 0.184%), confirming why a time-based split is essential.

### Precision–Recall curve

See `outputs/pr_curve.png` — precision holds near 1.0 up to about 0.60 recall, then falls steeply between 0.70 and 0.85 recall. AUPRC = 0.786.

---

## Explainability (SHAP)

Outputs generated by `shap_explain.py`:

- `outputs/shap_global_bar.png`
- `outputs/shap_beeswarm.png`
- `outputs/shap_waterfall_fraud.png`
- `outputs/shap_waterfall_genuine.png`
- `outputs/shap_importance.json`

### Top 10 features by mean |SHAP|

| Rank | Feature | Mean \|SHAP\| |
|---:|---|---:|
| 1 | V12 | 0.0864 |
| 2 | V4 | 0.0757 |
| 3 | V11 | 0.0614 |
| 4 | V14 | 0.0600 |
| 5 | V10 | 0.0465 |
| 6 | V17 | 0.0333 |
| 7 | V3 | 0.0226 |
| 8 | V16 | 0.0187 |
| 9 | Time | 0.0157 |
| 10 | V1 | 0.0139 |

`Amount` ranks near the bottom globally, but can matter in boundary cases.

### Directional patterns (beeswarm)

- **V4:** high values push toward fraud
- **V14, V10, V17, V3:** low values push toward fraud
- **V11:** high values push toward fraud
- **Amount:** high values push slightly toward fraud, with small magnitude

### Local explanations

**Fraud case — p = 0.975, amount = £0.77**

Classic micro-transaction / card-testing pattern. Flagged by the PCA signature:

- `V14 = -13.011` → +0.13
- `V10 = -5.946` → +0.10
- `V12 = -7.607` → +0.07
- `V4 = 7.757` → +0.06
- `V17 = -2.871` → +0.05

**Genuine but high-risk — p = 0.660, amount = £333.77**

This is one of the 7 false positives. `V14` (+0.14), `V17` (+0.06) and `Amount` (+0.04) raise risk, while `V11` (-0.09) and `V12` (-0.07) pull it back — ending just above the 0.566 threshold.

> **Caveat:** `V1`–`V28` are PCA components. SHAP shows which components drive predictions, not the underlying customer behaviour. `Time` and `Amount` are directly interpretable.

---

## Scoring API

`app.py` serves the best model from `outputs/best_model.joblib`.

### Endpoints

- `GET /health` — service and model status
- `GET /model-info` — threshold, feature list, model name
- `POST /predict` — score a single transaction

### Run

Terminal 1:

```bash
uvicorn app:app --port 8000
```

Terminal 2:

```bash
python test_api.py
```

### Example request

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "Time": 0, "Amount": 149.62,
    "V1": -1.3598, "V2": -0.0728, "V3": 2.5363, "V4": 1.3782,
    "V5": -0.3383, "V6": 0.4624, "V7": 0.2396, "V8": 0.0987,
    "V9": 0.3638, "V10": 0.0908, "V11": -0.5516, "V12": -0.6178,
    "V13": -0.9914, "V14": -0.3111, "V15": 1.4682, "V16": -0.4704,
    "V17": 0.2080, "V18": 0.0258, "V19": 0.4040, "V20": 0.2514,
    "V21": -0.0183, "V22": 0.2778, "V23": -0.1105, "V24": 0.0669,
    "V25": 0.1285, "V26": -0.1891, "V27": 0.1336, "V28": -0.0211
  }'
```

### Response shape (illustrative values)

```json
{
  "fraud_probability": 0.0,
  "is_fraud": false,
  "threshold": 0.566,
  "model": "random_forest__smote",
  "model_auprc": 0.7857,
  "amount": 149.62,
  "expected_loss_if_approved": 0.0
}
```

---

## Quick Start / Reproducibility

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Download the dataset

Download from Kaggle and place it at:

```
data/creditcard.csv
```

### 3. Train and evaluate

```bash
python baseline.py
```

Produces:

- `outputs/metrics.json`
- `outputs/best_model.joblib`

### 4. Generate explanations and curves

```bash
python shap_explain.py
```

Produces SHAP plots, `pr_curve.png`, and `confusion_matrix.png`.

### 5. Run the scoring API

```bash
uvicorn app:app --port 8000
python test_api.py
```

### Optional: Docker

```bash
docker build -t fraud-api .
docker run -p 8000:8000 fraud-api
```

### Environment notes

This project was tested with:

- Python 3.11+
- scikit-learn ≥ 1.7
- imbalanced-learn ≥ 0.14
- shap ≥ 0.47
- xgboost ≥ 2.0

If you see:

- `ImportError: cannot import name '_safe_tags' from 'sklearn.utils._tags'` → upgrade `imbalanced-learn` (≥ 0.14) and/or `scikit-learn` (≥ 1.7).
- `TypeError: only integer scalar arrays can be converted to a scalar index` in `shap.summary_plot` → upgrade `shap` (≥ 0.47).

`requirements.txt`:

```text
pandas>=2.0
numpy>=1.24
scikit-learn>=1.7
imbalanced-learn>=0.14
xgboost>=2.0
joblib>=1.3
shap>=0.47
matplotlib>=3.7
fastapi>=0.110
uvicorn[standard]>=0.29
pydantic>=2.6
requests>=2.31
```

---

## Model Card (short)

**Intended use:** Educational and portfolio benchmarking of imbalanced binary classification, offline fraud-detection experimentation, decision support with human review.

**Out of scope:** Direct production authorisation decisions, regulatory or credit decisions, use without validation on current data.

**Metrics:** AUPRC 0.786; precision 0.844; recall 0.731; cost-optimised threshold 0.566 (with £10 false-positive investigation cost).

**Ethical considerations:**

- PCA anonymity prevents explaining decisions in customer-facing terms.
- False positives can decline legitimate purchases.
- No demographic attributes are available, so fairness across groups cannot be assessed.
- Data is from 2013 European cardholders; performance may drift on other populations and periods.

**Data limitations:** Two days of transactions cannot capture seasonal or long-term fraud drift.

---

## Limitations

- **PCA features** are uninterpretable — SHAP explains component importance, not business meaning.
- **Two days of data** cannot capture seasonal or long-term fraud drift.
- **No metadata** (merchant, location, device) limits feature engineering.
- **Static threshold** — real systems need online threshold adaptation.
- **Cost assumptions** (£10 FP investigation) are illustrative.

---

## Future Work

- **Streaming evaluation** (Carcillo et al., 2018)
- **Active learning** — label only uncertain transactions
- **Domain adaptation** — transfer across time periods (Lebichot et al., 2019)
- **Unsupervised comparison** — isolation forest for label-free anomaly detection
- **Online threshold adaptation** — update cost-based threshold as drift occurs
- **Model monitoring** — track score distribution and fraud rate drift

---

## Conclusion

Accuracy is misleading for fraud detection. A leak-free pipeline with time-based splits, AUPRC evaluation, and cost-optimised thresholds provides a realistic assessment. **Random Forest with SMOTE** achieves **AUPRC 0.786**, **precision 0.844**, and **recall 0.731** at threshold 0.566. At this operating point, **97% of financial loss comes from missed frauds**, highlighting the value of cost-sensitive threshold selection.

---

## References

1. Dal Pozzolo, A., Caelen, O., Johnson, R. A., & Bontempi, G. (2015). Calibrating Probability with Undersampling for Unbalanced Classification. *IEEE CIDM*.
2. Dal Pozzolo, A., Caelen, O., Le Borgne, Y.-A., Waterschoot, S., & Bontempi, G. (2014). Learned lessons in credit card fraud detection from a practitioner perspective. *Expert Systems with Applications*, 41(10), 4915–4928.
3. Carcillo, F., Dal Pozzolo, A., Le Borgne, Y.-A., Caelen, O., Mazzer, Y., & Bontempi, G. (2018). Scarff: a scalable framework for streaming credit card fraud detection with Spark. *Information Fusion*, 41, 182–194.
4. Lebichot, B., Le Borgne, Y.-A., He, L., Oblé, F., & Bontempi, G. (2019). Deep-Learning Domain Adaptation Techniques for Credit Cards Fraud Detection. *INNSBDDL*.
5. Le Borgne, Y.-A., & Bontempi, G. *Reproducible Machine Learning for Credit Card Fraud Detection — Practical Handbook.*
