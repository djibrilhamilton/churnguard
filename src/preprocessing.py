import pandas as pd


def preprocess_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Full feature-engineering pipeline for the Telco Churn dataset.

    Transformations applied:
    - Drop non-feature columns (customerID)
    - Binary-encode the target (Churn: Yes/No → 1/0)
    - Binary-encode simple Yes/No columns
    - Collapse 'No internet/phone service' → 'No' before encoding
    - One-hot encode multi-class categoricals
    - Sanitise column names (spaces, hyphens, parentheses → underscores)
    """
    df = df.copy()

    # ── Drop non-features ─────────────────────────────────────────
    df = df.drop(columns=["customerID"], errors="ignore")

    # ── Target ───────────────────────────────────────────────────
    df["Churn"] = (df["Churn"] == "Yes").astype(int)

    # ── Simple binary columns ─────────────────────────────────────
    df["gender"] = (df["gender"] == "Male").astype(int)

    for col in ["Partner", "Dependents", "PhoneService", "PaperlessBilling"]:
        df[col] = (df[col] == "Yes").astype(int)

    # ── Service columns (collapse 'No X service' → 'No') ─────────
    service_cols = [
        "MultipleLines", "OnlineSecurity", "OnlineBackup",
        "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
    ]
    for col in service_cols:
        df[col] = df[col].replace(
            {"No internet service": "No", "No phone service": "No"}
        )
        df[col] = (df[col] == "Yes").astype(int)

    # ── One-hot encode remaining categoricals ─────────────────────
    df = pd.get_dummies(
        df,
        columns=["InternetService", "Contract", "PaymentMethod"],
        drop_first=False,
        dtype=int,
    )

    # ── Clean column names ────────────────────────────────────────
    df.columns = (
        df.columns
        .str.replace(" ", "_", regex=False)
        .str.replace("-", "_", regex=False)
        .str.replace("(", "", regex=False)
        .str.replace(")", "", regex=False)
    )

    return df


def get_X_y(df_processed: pd.DataFrame):
    """Split a processed DataFrame into features X and target y."""
    X = df_processed.drop(columns=["Churn"])
    y = df_processed["Churn"]
    return X, y