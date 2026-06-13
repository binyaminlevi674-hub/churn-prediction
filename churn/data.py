"""Load and clean the Telco customer-churn dataset."""
import pandas as pd

TARGET = "Churn"
DROP_COLS = ["customerID"]


def load_clean(path: str = "data/telco_churn.csv") -> pd.DataFrame:
    """Load the raw CSV and return a cleaned dataframe ready for modelling.

    Cleaning steps:
      * drop the customer ID (an identifier, not a feature)
      * coerce TotalCharges to numeric (it ships as text and is blank for
        brand-new customers with tenure 0) and fill those blanks with 0
      * map the target Churn from Yes/No to 1/0
    """
    df = pd.read_csv(path)
    df = df.drop(columns=[c for c in DROP_COLS if c in df.columns])

    # TotalCharges is stored as object because rows with tenure 0 have a blank.
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"] = df["TotalCharges"].fillna(0.0)

    # SeniorCitizen is 0/1 numeric; treat it as categorical for clarity.
    df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"})

    df[TARGET] = (df[TARGET] == "Yes").astype(int)
    return df


def split_feature_types(df: pd.DataFrame):
    """Return (numeric_cols, categorical_cols) for the feature columns."""
    features = df.drop(columns=[TARGET])
    numeric = features.select_dtypes(include=["number"]).columns.tolist()
    categorical = features.select_dtypes(exclude=["number"]).columns.tolist()
    return numeric, categorical
