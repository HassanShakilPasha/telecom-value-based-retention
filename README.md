# From Prediction to Prescription: Explainable Value-Based Customer Retention (Telecom)

**AI2002 Artificial Intelligence, Track A (R&D), Group F26-11**
Saqib Qazi, Hassan Shakil, Ammara Saleem

An end-to-end framework that goes from churn prediction to a retention decision: calibrated churn probabilities, a customer-value (CLV) proxy, a cost-sensitive decision rule, SHAP explanations grouped by actionable driver, a budget optimizer that picks customers and offers, and a fairness audit of the resulting decisions. Built on the Maven Analytics Telecom Customer Churn dataset (7,043 customers, 26.5% churners).

**Hosted app:** https://f26-11-retention.streamlit.app/
**Final report:** `F26-11.pdf` (LaTeX source `F26-11.tex`)

## Key results (held-out test set, 1,057 customers)

| Model | ROC-AUC | PR-AUC | F1 (thr. 0.5) | Brier |
|---|---|---|---|---|
| Logistic Regression | 0.899 | 0.762 | 0.689 | 0.142 |
| Random Forest | 0.885 | 0.736 | 0.683 | 0.128 |
| **XGBoost** | **0.908** | **0.788** | **0.701** | **0.124** |

- Isotonic calibration lowers the XGBoost Brier score from 0.124 to 0.108.
- The cost-sensitive rule beat a fixed 0.5 threshold in all 12 offer-cost / save-rate scenarios.
- The budget optimizer earned about 8% to 20% more net value than ranking by churn probability at the same budget.
- All dollar figures use assumed margin (30%), horizon (12 months), offer costs and save rates, because the dataset has no cost or intervention data. See the report for limitations.

## Repository layout

```
data/processed/      saved train/val/test splits, readable copies and metadata
src/                 configuration and preprocessing code
Notebook/F26-11.ipynb  modelling, evaluation, calibration, CLV, SHAP, optimizer, fairness, exports
models/              saved model files (see below)
app/                 Streamlit app (app.py, requirements.txt, customers.csv)
F26-11.pdf / .tex    final report
```

## Setup

Python 3.10+ is recommended.

```
git clone https://github.com/HassanShakilPasha/telecom-value-based-retention
cd telecom-value-based-retention
git checkout saqib-phase3
pip install pandas numpy scikit-learn xgboost shap matplotlib joblib streamlit jupyter
```

## Reproduce the analysis

1. Start Jupyter **from the `Notebook` folder** (the notebook locates the repository root as its parent folder):
   ```
   cd Notebook
   jupyter notebook
   ```
2. Open `F26-11.ipynb` and choose Kernel, Restart & Run All. The seed is 42 and the splits are read from `data/processed`.
3. The last cells write `models/` and `app/customers.csv`.

## Run the app locally

```
cd app
streamlit run app.py
```

The app recomputes CLV, offers, the optimizer and the fairness tables from `customers.csv` and the assumptions set in the sidebar. With the default settings (budget $6,000, margin 0.30, horizon 12 months) it shows 198 contacted customers and a realised net value of $10,636.

## Saved models

| File | Contents |
|---|---|
| `models/xgboost.json` | final XGBoost churn model (native format) |
| `models/isotonic_calibrator.pkl` | isotonic calibrator fitted on validation probabilities |
| `models/logistic_regression.pkl` | Logistic Regression baseline |
| `models/random_forest.pkl` | Random Forest baseline |

Loading:

```python
import joblib
from xgboost import XGBClassifier

xgb = XGBClassifier()
xgb.load_model("models/xgboost.json")
iso = joblib.load("models/isotonic_calibrator.pkl")

p_raw = xgb.predict_proba(X)[:, 1]   # X: the 82 preprocessed features
p = iso.predict(p_raw)               # calibrated churn probability
```

## Notes and limitations

- City and Zip Code are dropped because the target encoder leaked labels in Phase 2.
- Customers with status "Joined" are treated as not churned although their outcome is unknown.
- Explanations show what drives the model, not causal effects; offers in the data were not randomised.
- Fairness results are indicative: some subgroups have very few churners.
