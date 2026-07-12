from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.data_utils import save_datasets

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "heart_disease_clean.csv"
FIG_DIR = PROJECT_ROOT / "reports" / "figures"


def main():
    if not DATA_PATH.exists():
        save_datasets()

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    df = pd.read_csv(DATA_PATH)

    plt.figure(figsize=(6, 4))
    sns.countplot(x="target", data=df)
    plt.title("Class Balance")
    plt.xlabel("Target")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "class_balance.png", dpi=200)
    plt.close()

    numeric_cols = [col for col in 
                    ["age", "trestbps", "chol", "thalach", "oldpeak"]
                     if col in df.columns]
    df[numeric_cols].hist(figsize=(12, 8), bins=20)
    plt.suptitle("Numeric Feature Histograms")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "histograms.png", dpi=200)
    plt.close()

    plt.figure(figsize=(10, 8))
    corr = df.corr(numeric_only=True)
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="Blues")
    plt.title("Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "correlation_heatmap.png", dpi=200)
    plt.close()

    missing = df.isna().sum().sort_values(ascending=False)
    plt.figure(figsize=(8, 4))
    sns.barplot(x=missing.index, y=missing.values)
    plt.title("Missing Values by Column")
    plt.xticks(rotation=45, ha="right")
    plt.ylabel("Missing Count")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "missing_values.png", dpi=200)
    plt.close()

    print(f"EDA figures saved to: {FIG_DIR}")


if __name__ == "__main__":
    main()
    