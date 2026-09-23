import pandas as pd

DATA_URL = (
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d"
    "/master/data/Telco-Customer-Churn.csv"
)


def load_data() -> pd.DataFrame:
    """
    Load the IBM Telco Customer Churn dataset directly from GitHub.
    Fixes TotalCharges (some rows contain whitespace instead of a number)
    and resets the index so it aligns with model predictions.
    """
    df = pd.read_csv(DATA_URL)

    # Coerce spaces → NaN, then cast to float
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

    # Drop the ~11 rows where TotalCharges is NaN (tenure = 0, new customers)
    df = df.dropna(subset=["TotalCharges"]).reset_index(drop=True)

    return df