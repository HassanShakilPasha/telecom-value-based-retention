from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Value-Based Customer Retention", page_icon=":telephone_receiver:", layout="wide")

DATA_PATH = Path(__file__).parent / "customers.csv"


@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


def compute_clv(monthly_charge: np.ndarray, margin: float, horizon: int) -> np.ndarray:
    """Estimate customer lifetime value over the horizon, clipping negative charges to zero."""
    return np.clip(np.asarray(monthly_charge, dtype=float), 0.0, None) * margin * horizon


def allocate_by_value(gain: np.ndarray, cost: np.ndarray, budget: float) -> np.ndarray:
    """Greedy 0/1 knapsack: select positive-gain offers by expected gain per dollar within budget."""
    chosen = np.zeros(len(gain), dtype=bool)
    if budget <= 0 or len(gain) == 0:
        return chosen
    gain_per_dollar = np.where(cost > 0, gain / np.where(cost > 0, cost, 1.0), -np.inf)
    order = np.argsort(-gain_per_dollar)
    spent = 0.0
    for j in order:
        if gain[j] <= 0 or cost[j] <= 0:
            break
        if spent + cost[j] <= budget:
            chosen[j] = True
            spent += cost[j]
    return chosen


def allocate_by_probability(prob: np.ndarray, cost: np.ndarray, budget: float) -> np.ndarray:
    """Baseline allocator: select highest churn-probability customers until the budget is spent."""
    chosen = np.zeros(len(prob), dtype=bool)
    if budget <= 0 or len(prob) == 0:
        return chosen
    order = np.argsort(-prob)
    spent = 0.0
    for j in order:
        if cost[j] <= 0:
            continue
        if spent + cost[j] <= budget:
            chosen[j] = True
            spent += cost[j]
    return chosen


df = load_data()

# ---------------- sidebar: assumptions ----------------
st.sidebar.header("Assumptions")
budget = st.sidebar.slider("Retention budget ($)", 500, 15000, 6000, step=500)
margin = st.sidebar.slider("Profit margin on monthly charge", 0.10, 0.60, 0.30, step=0.05)
horizon = st.sidebar.slider("Value horizon (months)", 6, 36, 12, step=6)

st.sidebar.subheader("Offers (cost per offer, save rate)")
c_contract = st.sidebar.number_input("Contract incentive: cost ($)", 1, 200, 30)
s_contract = st.sidebar.slider("Contract incentive: save rate", 0.05, 0.80, 0.35, step=0.05)
c_price = st.sidebar.number_input("Price discount: cost ($)", 1, 200, 40)
s_price = st.sidebar.slider("Price discount: save rate", 0.05, 0.80, 0.40, step=0.05)
c_bundle = st.sidebar.number_input("Service bundle trial: cost ($)", 1, 200, 10)
s_bundle = st.sidebar.slider("Service bundle trial: save rate", 0.05, 0.80, 0.20, step=0.05)

# ---------------- per-customer economics ----------------
clv = compute_clv(df["monthly_charge"].values, margin, horizon)
prob = df["churn_prob"].values
prob_raw = df["churn_prob_raw"].values
y = df["churned"].values

is_contract = (df["top_driver"] == "Contract").values
is_price = (df["top_driver"] == "Monthly Charge").values
offer_name = np.where(is_contract, "Contract incentive", np.where(is_price, "Price discount", "Service bundle trial"))
cost = np.where(is_contract, c_contract, np.where(is_price, c_price, c_bundle)).astype(float)
save = np.where(is_contract, s_contract, np.where(is_price, s_price, s_bundle))

gain = prob * clv * save - cost

chosen = allocate_by_value(gain, cost, budget)
baseline = allocate_by_probability(prob_raw, cost, budget)

expected_net = gain[chosen].sum()
realised_net = (y[chosen] * save[chosen] * clv[chosen]).sum() - cost[chosen].sum()
baseline_net = (y[baseline] * save[baseline] * clv[baseline]).sum() - cost[baseline].sum()

# ---------------- header ----------------
st.title("From Prediction to Prescription")
st.caption("Explainable, value-based customer retention for a telecom operator. Group F26-11, AI2002. "
           "Churn probabilities come from a calibrated XGBoost model; the optimizer decides whom to contact and with which offer.")

k1, k2, k3, k4 = st.columns(4)
k1.metric("Customers to contact", f"{int(chosen.sum()):,}")
k2.metric("Budget spent", f"${cost[chosen].sum():,.0f}")
k3.metric("Expected net value", f"${expected_net:,.0f}")
k4.metric("Realised net value (test set)", f"${realised_net:,.0f}",
          delta=f"{realised_net - baseline_net:+,.0f} vs ranking by probability")

tab1, tab2, tab3, tab4 = st.tabs(["Who to contact", "Budget curve", "Fairness check", "About"])

# ---------------- tab 1 ----------------
with tab1:
    st.write("Customers selected by the optimizer, ranked by expected net gain. "
             "The reason is the actionable feature that pushes this customer's churn risk up the most (from SHAP).")
    out = pd.DataFrame({
        "Customer ID": df["Customer ID"],
        "Contract": df["Contract"],
        "Tenure (months)": df["Tenure in Months"],
        "Churn probability": prob.round(3),
        "CLV ($)": clv.round(0),
        "Main reason": df["top_driver"],
        "Recommended offer": offer_name,
        "Offer cost ($)": cost,
        "Expected net gain ($)": gain.round(0),
    })[chosen].sort_values("Expected net gain ($)", ascending=False)
    st.dataframe(out, hide_index=True)
    st.download_button("Download contact list (CSV)", out.to_csv(index=False), "contact_list.csv", "text/csv")

    st.write("Offers recommended")
    st.bar_chart(out["Recommended offer"].value_counts())

# ---------------- tab 2 ----------------
with tab2:
    st.write("Net value on the test set as the budget grows, for the optimizer and for the simple approach "
             "of contacting the highest-probability customers first.")
    budgets = list(range(500, 15001, 500))
    rows = []
    for b in budgets:
        m_opt = allocate_by_value(gain, cost, b)
        m_base = allocate_by_probability(prob_raw, cost, b)
        rows.append({
            "Budget ($)": b,
            "Optimizer": (y[m_opt] * save[m_opt] * clv[m_opt]).sum() - cost[m_opt].sum(),
            "Rank by probability": (y[m_base] * save[m_base] * clv[m_base]).sum() - cost[m_base].sum(),
        })
    curve = pd.DataFrame(rows).set_index("Budget ($)")
    st.line_chart(curve)
    st.caption("Net value = margin saved from contacted churners (churn label x save rate x CLV) minus the cost of all offers sent.")

# ---------------- tab 3 ----------------
with tab3:
    st.write("Who actually receives offers at the current settings. "
             "Contact rate: share of the group offered. Reach rate: share of the group's churners offered. "
             "Waste rate: share of the group's non-churners offered.")
    rows = []
    for col in ["Gender", "Age_Band", "Married", "Has_Dependents"]:
        for val in sorted(df[col].astype(str).unique()):
            m = (df[col].astype(str) == val).values
            churners = m & (y == 1)
            stayers = m & (y == 0)
            rows.append({
                "Attribute": col,
                "Group": val,
                "Customers": int(m.sum()),
                "Churn rate": round(y[m].mean(), 3),
                "Contact rate": round(chosen[m].mean(), 3),
                "Reach rate": round(chosen[churners].mean(), 3) if churners.sum() > 0 else np.nan,
                "Waste rate": round(chosen[stayers].mean(), 3) if stayers.sum() > 0 else np.nan,
            })
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    st.caption("Groups are small, so these gaps are indicative, not conclusive. Customers with dependents have few churners; "
               "check their reach rate in particular.")

# ---------------- tab 4 ----------------
with tab4:
    st.markdown("""
**How it works**

1. A class-weighted XGBoost model predicts each customer's churn risk. Its probabilities are calibrated with isotonic regression.
2. Customer value: CLV = monthly charge x margin x horizon (both set in the sidebar).
3. SHAP explains each customer's risk. The actionable feature with the largest push toward churn selects the offer: contract incentive, price discount, or service bundle trial.
4. Expected net gain of an offer = churn probability x CLV x save rate - offer cost.
5. The optimizer picks customers by gain per dollar until the budget is spent (greedy knapsack).

**Important**

- Margin, horizon, offer costs and save rates are assumptions; the dataset has no cost or intervention data. Change them in the sidebar to see how decisions move.
- Results are computed on a held-out test set of 1,057 customers (Maven Analytics telecom dataset).
- Explanations show what drives the model, not what causes churn; offers in the data were not randomised.
""")
