import numpy as np
import shap
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix,
)
from xgboost import XGBClassifier


def train_all_models(X_train, y_train, X_test, y_test):
    """
    Train Logistic Regression, Random Forest and XGBoost.

    Returns
    -------
    results : dict  – per-model metrics + artefacts
    scaler  : StandardScaler fitted on training data (for LR)
    """
    scaler = StandardScaler()
    X_tr_sc = scaler.fit_transform(X_train)
    X_te_sc = scaler.transform(X_test)

    # Handle class imbalance for XGBoost
    scale_pos = float((y_train == 0).sum()) / float((y_train == 1).sum())

    configs = {
        "Logistic Regression": (
            LogisticRegression(max_iter=1000, random_state=42, class_weight="balanced"),
            X_tr_sc, X_te_sc,
        ),
        "Random Forest": (
            RandomForestClassifier(
                n_estimators=200, max_depth=10,
                random_state=42, class_weight="balanced",
            ),
            X_train, X_test,
        ),
        "XGBoost": (
            XGBClassifier(
                n_estimators=200, max_depth=5, learning_rate=0.05,
                subsample=0.8, colsample_bytree=0.8,
                scale_pos_weight=scale_pos,
                random_state=42, eval_metric="logloss",
            ),
            X_train, X_test,
        ),
    }

    results = {}

    for name, (model, Xtr, Xte) in configs.items():
        model.fit(Xtr, y_train)
        y_pred  = model.predict(Xte)
        y_proba = model.predict_proba(Xte)[:, 1]

        results[name] = {
            "model":            model,
            "accuracy":         accuracy_score(y_test, y_pred),
            "precision":        precision_score(y_test, y_pred, zero_division=0),
            "recall":           recall_score(y_test, y_pred, zero_division=0),
            "f1":               f1_score(y_test, y_pred, zero_division=0),
            "roc_auc":          roc_auc_score(y_test, y_proba),
            "y_pred":           y_pred,
            "y_proba":          y_proba,
            "confusion_matrix": confusion_matrix(y_test, y_pred),
        }

        print(
            f"  {name:22s} | "
            f"Accuracy={results[name]['accuracy']:.3f}  "
            f"F1={results[name]['f1']:.3f}  "
            f"ROC-AUC={results[name]['roc_auc']:.3f}"
        )

    return results, scaler


def compute_shap(xgb_model, X_background):
    """
    Build a SHAP TreeExplainer on the XGBoost model.

    Returns the explainer (saved to disk later) and the SHAP values
    matrix computed on X_background — shape (n_samples, n_features).
    """
    explainer   = shap.TreeExplainer(xgb_model)
    shap_values = explainer.shap_values(X_background)

    # Some SHAP versions return a list [neg_class, pos_class] for binary clf
    if isinstance(shap_values, list):
        shap_values = shap_values[1]

    return explainer, shap_values