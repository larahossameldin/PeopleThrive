"""Data loading, anonymisation and preprocessing for the attrition model.

Single source of truth for: file paths, which columns are dropped (and why),
the train/test split and the scikit-learn preprocessing transformer.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ML_DIR = Path(__file__).resolve().parent
DATA_PATH = ML_DIR / "data" / "employee_attrition.csv"
MODEL_PATH = ML_DIR / "models" / "attrition_pipeline.pkl"

SEED = 42
TEST_SIZE = 0.20
TARGET = "Attrition"

IDENTIFIERS = ["EmployeeNumber"]                            # anonymisation
CONSTANTS = ["EmployeeCount", "Over18", "StandardHours"]    # same value for everyone
SENSITIVE = ["Age", "Gender", "MaritalStatus"]              # protected attributes (fairness / legal risk)
NOISE = ["DailyRate", "HourlyRate", "MonthlyRate"]          # random numbers in this dataset
EXCLUDED = IDENTIFIERS + CONSTANTS + SENSITIVE + NOISE

# Facts the agent MUST obtain before an estimate is produced (otherwise it asks the user)
CORE_FIELDS = ["OverTime", "JobRole", "Department", "JobLevel", "MonthlyIncome",
               "JobSatisfaction", "StockOptionLevel", "YearsAtCompany", "BusinessTravel"]
# Fields HR can realistically influence (used to flag what-if changes)
ACTIONABLE_FIELDS = ["OverTime", "BusinessTravel", "StockOptionLevel", "TrainingTimesLastYear",
                     "JobSatisfaction", "WorkLifeBalance", "EnvironmentSatisfaction", "JobInvolvement",
                     "YearsSinceLastPromotion", "MonthlyIncome", "PercentSalaryHike", "JobLevel"]


#loading
def load_data(path: str | Path | None = None) -> pd.DataFrame:
    """Read the raw IBM HR CSV and check that the expected columns exist."""
    path = Path(path) if path else DATA_PATH
    if not path.is_file():
        raise FileNotFoundError(
            f"Dataset not found at {path}. Put the IBM HR CSV there "
            f"(ml/data/employee_attrition.csv) or pass --data /path/to/file.csv")
    df = pd.read_csv(path)
    missing = [c for c in [TARGET] + EXCLUDED if c not in df.columns]
    if missing:
        raise ValueError(f"CSV is missing expected columns: {missing}")
    return df


def split_xy(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Anonymise (drop excluded columns) and separate features X from target y (1 = left)."""
    y = (df[TARGET] == "Yes").astype(int)
    X = df.drop(columns=[TARGET] + EXCLUDED)
    return X, y


def split_train_test(X: pd.DataFrame, y: pd.Series):
    """Stratified 80/20 split (keeps the ~16% attrition rate in both parts)."""
    return train_test_split(X, y, test_size=TEST_SIZE, stratify=y, random_state=SEED)


def column_types(X: pd.DataFrame) -> tuple[list[str], list[str]]:
    numeric = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
    categorical = [c for c in X.columns if c not in numeric]
    return numeric, categorical


def build_preprocessor(numeric: list[str], categorical: list[str]) -> ColumnTransformer:
    """Scale numbers, one-hot encode categories. Unknown categories are ignored, never crash."""
    return ColumnTransformer([
        ("num", StandardScaler(), numeric),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
    ])


#schema
def build_schema(df: pd.DataFrame, X_train: pd.DataFrame) -> dict:
    """Describe the inputs (allowed values, ranges, typical values) so the tools can validate
    requests WITHOUT needing the dataset at prediction time."""
    numeric, categorical = column_types(X_train)
    numeric_ranges, defaults, categories = {}, {}, {}
    for c in numeric:
        col = X_train[c]
        integer = bool((col % 1 == 0).all())
        ordinal = bool(col.nunique() <= 6 and integer)     
        numeric_ranges[c] = {"min": float(col.min()), "max": float(col.max()),
                             "ordinal": ordinal, "integer": integer}
        defaults[c] = int(col.mode()[0]) if ordinal else (int(round(col.median())) if integer else float(col.median()))
    for c in categorical:
        categories[c] = sorted(X_train[c].unique().tolist())
        defaults[c] = X_train[c].mode()[0]
    role_to_departments = {r: sorted(d) for r, d in df.groupby("JobRole")["Department"].unique().items()}
    return {
        "features": list(X_train.columns), "numeric_features": numeric, "categorical_features": categorical,
        "excluded_columns": EXCLUDED, "sensitive_excluded": SENSITIVE,
        "categories": categories, "numeric_ranges": numeric_ranges, "defaults": defaults,
        "role_to_departments": role_to_departments,
        "core_fields": CORE_FIELDS, "actionable_fields": ACTIONABLE_FIELDS,
    }
