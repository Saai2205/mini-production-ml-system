"""Ingestion, cleaning and leak-free splitting."""
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "creditcard.csv"
FEATURES = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]
TARGET = "Class"
SEED = 42


def load_data(path=DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = set(FEATURES + [TARGET]) - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing columns: {sorted(missing)}")
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Drop exact duplicates before splitting so copies cannot cross partitions."""
    return df.drop_duplicates(keep="first").reset_index(drop=True)


def split(df: pd.DataFrame):
    """Stratified 70/15/15 split. Returns {name: (X, y)}."""
    X, y = df[FEATURES], df[TARGET].astype(int)
    X_train, X_tmp, y_train, y_tmp = train_test_split(
        X, y, test_size=0.30, random_state=SEED, stratify=y)
    X_val, X_test, y_val, y_test = train_test_split(
        X_tmp, y_tmp, test_size=0.50, random_state=SEED, stratify=y_tmp)
    return {"train": (X_train, y_train), "val": (X_val, y_val), "test": (X_test, y_test)}
