import numpy as np
import pandas as pd


def label_risk(proba: float) -> str:
    """Assign a human-readable risk tier to a churn probability."""
    if proba >= 0.70:
        return "🔴 High"
    if proba >= 0.40:
        return "🟡 Medium"
    return "🟢 Low"


def build_predictions_df(df_raw: pd.DataFrame, churn_proba: np.ndarray) -> pd.DataFrame:
    """
    Merge raw customer data with model predictions.

    Adds:
    - OriginalIndex  : position in X_all (for SHAP look-up)
    - ChurnProbability, RiskLevel
    - AnnualValue    : MonthlyCharges × 12
    - ChurnActual    : 0/1 from the raw 'Churn' column

    Sorted by ChurnProbability descending (highest risk first).
    """
    df = df_raw[[
        "customerID", "MonthlyCharges", "TotalCharges", "tenure", "Contract", "Churn",
    ]].copy()

    df["OriginalIndex"]    = df.index                        # keep row position in X_all
    df["ChurnProbability"] = churn_proba                     # numpy array aligns by position
    df["RiskLevel"]        = df["ChurnProbability"].apply(label_risk)
    df["AnnualValue"]      = df["MonthlyCharges"] * 12
    df["ChurnActual"]      = (df["Churn"] == "Yes").astype(int)
    df = df.drop(columns=["Churn"])

    return df.sort_values("ChurnProbability", ascending=False).reset_index(drop=True)


def compute_business_impact(predictions_df: pd.DataFrame, threshold: float = 0.50) -> dict:
    """Compute key financial metrics for the current risk threshold."""
    at_risk       = predictions_df[predictions_df["ChurnProbability"] >= threshold]
    total         = len(predictions_df)
    n_at_risk     = len(at_risk)
    rev_at_risk   = at_risk["AnnualValue"].sum()
    total_rev     = predictions_df["AnnualValue"].sum()

    return {
        "total_customers":      total,
        "n_at_risk":            n_at_risk,
        "pct_at_risk":          n_at_risk / total * 100,
        "revenue_at_risk":      rev_at_risk,
        "pct_revenue_at_risk":  rev_at_risk / total_rev * 100 if total_rev else 0,
        "total_annual_revenue": total_rev,
        "avg_monthly_at_risk":  at_risk["MonthlyCharges"].mean() if n_at_risk else 0,
    }


def retention_scenarios(revenue_at_risk: float) -> pd.DataFrame:
    """Return a DataFrame with revenue saved for various retention rates."""
    rates = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30]
    return pd.DataFrame([
        {
            "Retention Rate": f"{int(r * 100)}%",
            "Revenue Saved":  revenue_at_risk * r,
            "Monthly Impact": revenue_at_risk * r / 12,
        }
        for r in rates
    ])