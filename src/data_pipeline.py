"""Ingestion, cleaning and leak-free temporal split for the fraud pipeline."""
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.preprocessing import RobustScaler

DATA_PATH = Path("data/creditcard.csv")
ARTIFACT_DIR = Path("artifacts")
TARGET = "Class"
# Time is used only to order rows; as a feature it is an offset from the
# dataset's first transaction and would be meaningless on live traffic.
SCALE_COLS = ["Amount"]
DROP_FROM_FEATURES = ["Time"]
TRAIN_FRAC, VAL_FRAC = 0.70, 0.15


def load_and_clean(path: Path = DATA_PATH) -> tuple[pd.DataFrame, dict]:
    df = pd.read_csv(path)
    n_raw = len(df)
    # Duplicates must go before splitting, otherwise the same row can land
    # in both train and test and inflate the test score.
    df = df.drop_duplicates().reset_index(drop=True)
    audit = {"rows_raw": n_raw, "duplicates_removed": n_raw - len(df)}
    return df, audit


def temporal_split(df: pd.DataFrame):
    # Position-based cut on time-sorted rows; a random split would let the
    # model train on transactions that happened after the ones it is tested on.
    df = df.sort_values("Time", kind="stable").reset_index(drop=True)
    n = len(df)
    i_train = int(n * TRAIN_FRAC)
    i_val = int(n * (TRAIN_FRAC + VAL_FRAC))
    return df.iloc[:i_train], df.iloc[i_train:i_val], df.iloc[i_val:]


def split_features_target(part: pd.DataFrame):
    X = part.drop(columns=[TARGET] + DROP_FROM_FEATURES)
    return X, part[TARGET]


def fit_scaler(X_train: pd.DataFrame) -> RobustScaler:
    # Fitted on train only; val, test and live requests only ever call transform.
    return RobustScaler().fit(X_train[SCALE_COLS])


def apply_scaler(X: pd.DataFrame, scaler: RobustScaler) -> pd.DataFrame:
    X = X.copy()
    X[SCALE_COLS] = scaler.transform(X[SCALE_COLS])
    return X


def build_datasets(path: Path = DATA_PATH, artifact_dir: Path = ARTIFACT_DIR, save: bool = True):
    df, audit = load_and_clean(path)
    train, val, test = temporal_split(df)

    # Chronological order must hold across partitions, or the split leaks.
    assert train["Time"].max() <= val["Time"].min()
    assert val["Time"].max() <= test["Time"].min()

    parts = {}
    for name, part in {"train": train, "val": val, "test": test}.items():
        X, y = split_features_target(part)
        parts[name] = (X, y)
        audit[f"{name}_rows"] = len(part)
        audit[f"{name}_fraud"] = int(y.sum())
        audit[f"{name}_fraud_rate"] = round(float(y.mean()), 6)

    scaler = fit_scaler(parts["train"][0])
    parts = {k: (apply_scaler(X, scaler), y) for k, (X, y) in parts.items()}

    if save:
        artifact_dir.mkdir(exist_ok=True)
        joblib.dump(scaler, artifact_dir / "scaler.joblib")
        # The API must reorder incoming fields to this exact order before scoring.
        joblib.dump(list(parts["train"][0].columns), artifact_dir / "feature_order.joblib")
        (artifact_dir / "split_audit.json").write_text(json.dumps(audit, indent=2))
    return parts, audit


if __name__ == "__main__":
    _, audit = build_datasets()
    print(json.dumps(audit, indent=2))
