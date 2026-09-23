"""
train.py — Run this once to train the model and save all artefacts.
Usage:  python train.py
"""

import os
import json
import numpy as np
import joblib
from sklearn.model_selection import train_test_split

from src.data_loader   import load_data
from src.preprocessing import preprocess_data, get_X_y
from src.model         import train_all_models, compute_shap


def main():
    os.makedirs("models", exist_ok=True)

    sep = "─" * 52
    print(f"\n{'═'*52}")
    print("  🛡️  ChurnGuard — Training Pipeline")
    print(f"{'═'*52}")

    # ── 1. Load ───────────────────────────────────────────────────
    print("\n[1/5]  Loading dataset …")
    df_raw     = load_data()
    churn_rate = (df_raw["Churn"] == "Yes").mean()
    print(f"       ✔  {len(df_raw):,} customers  |  Churn rate: {churn_rate:.1%}")

    # ── 2. Preprocess ─────────────────────────────────────────────
    print("\n[2/5]  Preprocessing …")
    df_proc = preprocess_data(df_raw)
    X, y    = get_X_y(df_proc)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    print(f"       ✔  Train: {len(X_train):,}  |  Test: {len(X_test):,}")
    print(f"       ✔  {X_train.shape[1]} features after encoding")

    # ── 3. Train ──────────────────────────────────────────────────
    print("\n[3/5]  Training models …")
    results, scaler = train_all_models(X_train, y_train, X_test, y_test)

    # ── 4. Save artefacts ─────────────────────────────────────────
    print(f"\n[4/5]  Saving artefacts …")
    xgb_model     = results["XGBoost"]["model"]
    feature_names = list(X_train.columns)

    joblib.dump(xgb_model, "models/xgb_model.pkl")
    joblib.dump(scaler,    "models/scaler.pkl")

    with open("models/feature_names.json", "w") as f:
        json.dump(feature_names, f)

    metrics_out = {
        name: {
            "accuracy":  float(m["accuracy"]),
            "precision": float(m["precision"]),
            "recall":    float(m["recall"]),
            "f1":        float(m["f1"]),
            "roc_auc":   float(m["roc_auc"]),
        }
        for name, m in results.items()
    }
    with open("models/metrics.json", "w") as f:
        json.dump(metrics_out, f, indent=2)

    print("       ✔  xgb_model.pkl  |  scaler.pkl  |  metrics.json")

    # ── 5. SHAP explainer ─────────────────────────────────────────
    print("\n[5/5]  Computing SHAP explainer …")
    sample        = X_train.sample(n=min(1000, len(X_train)), random_state=42)
    explainer, sv = compute_shap(xgb_model, sample)

    joblib.dump(explainer, "models/shap_explainer.pkl")

    import pandas as pd  # local import to keep top clean
    mean_shap = (
        pd.Series(np.abs(sv).mean(axis=0), index=feature_names)
        .sort_values(ascending=False)
    )
    mean_shap.to_json("models/shap_importance.json")

    print("       ✔  shap_explainer.pkl  |  shap_importance.json")

    # ── Summary ───────────────────────────────────────────────────
    xgb = results["XGBoost"]
    print(f"\n{sep}")
    print("  ✅  TRAINING COMPLETE")
    print(sep)
    print(f"  XGBoost  ROC-AUC  : {xgb['roc_auc']:.4f}")
    print(f"  XGBoost  F1 Score : {xgb['f1']:.4f}")
    print(f"  XGBoost  Recall   : {xgb['recall']:.4f}")
    print(f"\n  ▶  Launch dashboard:")
    print("     streamlit run dashboard/app.py\n")


if __name__ == "__main__":
    main()