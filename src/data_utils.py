from pathlib import Path
import json

import numpy as np
import pandas as pd
from ucimlrepo import fetch_ucirepo

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
REPORT_DIR = PROJECT_ROOT / "reports"

NUMERIC_COLUMNS = ["age", "trestbps", "chol", "thalach", "oldpeak"]
CATEGORICAL_COLUMNS = ["sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"]


def load_raw_uci() -> pd.DataFrame:
    dataset = fetch_ucirepo(id=45)
    features = dataset.data.features.copy()
    targets = dataset.data.targets.copy()

    target_col = targets.columns[0]
    df = pd.concat([features, targets], axis=1)
    df = df.rename(columns={target_col: "target_raw"})
    return df


def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    clean = df.copy()
    clean = clean.replace("?", np.nan)

    for col in clean.columns:
        clean[col] = pd.to_numeric(clean[col], errors="coerce")

    clean = clean.dropna(subset=["target_raw"]).reset_index(drop=True)
    clean["target"] = (clean["target_raw"] > 0).astype(int)
    clean = clean.drop(columns=["target_raw"])

    expected = NUMERIC_COLUMNS + CATEGORICAL_COLUMNS + ["target"]
    present = [col for col in expected if col in clean.columns]
    clean = clean[present]
    return clean


def save_datasets() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    raw_df = load_raw_uci()
    clean_df = clean_dataframe(raw_df)

    raw_path = RAW_DIR / "heart_disease_raw.csv"
    clean_path = PROCESSED_DIR / "heart_disease_clean.csv"
    summary_path = REPORT_DIR / "data_summary.json"

    raw_df.to_csv(raw_path, index=False)
    clean_df.to_csv(clean_path, index=False)

    summary = {
        "raw_shape": list(raw_df.shape),
        "clean_shape": list(clean_df.shape),
        "missing_values_after_cleaning": clean_df.isna().sum().to_dict(),
        "target_distribution": clean_df["target"].value_counts().sort_index().to_dict(),
        "columns": list(clean_df.columns),
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"Saved raw dataset to: {raw_path}")
    print(f"Saved cleaned dataset to: {clean_path}")
    print(f"Saved summary to: {summary_path}")


if __name__ == "__main__":
    save_datasets()
