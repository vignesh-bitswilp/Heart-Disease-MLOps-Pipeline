from pathlib import Path
import json

import joblib
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline

from src.data_utils import save_datasets
from src.modeling import build_preprocessor, get_model_spaces

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "heart_disease_clean.csv"
MODELS_DIR = PROJECT_ROOT / "models"
REPORT_DIR = PROJECT_ROOT / "reports"
PLOTS_DIR = REPORT_DIR / "training_plots"


def evaluate_model(model, x_test, y_test):
    probabilities = model.predict_proba(x_test)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)

    return {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(precision_score(y_test, predictions)),
        "recall": float(recall_score(y_test, predictions)),
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
    }


def save_confusion_matrix(model, x_test, y_test, output_path: Path):
    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay.from_estimator(model, x_test, y_test, ax=ax, cmap="Blues")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close(fig)


def main():
    if not DATA_PATH.exists():
        save_datasets()

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(DATA_PATH)
    x = df.drop(columns=["target"])
    y = df["target"]

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    mlflow.set_tracking_uri(f"file:{PROJECT_ROOT / 'mlruns'}")
    mlflow.set_experiment("heart_disease_assignment")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    best_name = None
    best_model = None
    best_cv_score = -1.0
    best_metrics = None

    for model_name, model_config in get_model_spaces().items():
        preprocessor = build_preprocessor(x_train)
        pipeline = Pipeline(
            steps=[
                ("preprocess", preprocessor),
                ("classifier", model_config["estimator"]),
            ]
        )

        search = GridSearchCV(
            estimator=pipeline,
            param_grid=model_config["param_grid"],
            scoring="roc_auc",
            cv=cv,
            n_jobs=-1,
            refit=True,
        )

        with mlflow.start_run(run_name=model_name):
            search.fit(x_train, y_train)
            metrics = evaluate_model(search.best_estimator_, x_test, y_test)
            metrics["best_cv_roc_auc"] = float(search.best_score_)

            mlflow.log_param("model_name", model_name)
            mlflow.log_params(search.best_params_)
            mlflow.log_metrics(metrics)

            plot_path = PLOTS_DIR / f"{model_name}_confusion_matrix.png"
            save_confusion_matrix(search.best_estimator_, x_test, y_test, plot_path)
            mlflow.log_artifact(str(plot_path), artifact_path="plots")
            run_model_path = MODELS_DIR / f"{model_name}_best.joblib"
            joblib.dump(search.best_estimator_, run_model_path)
            mlflow.log_artifact(str(run_model_path), artifact_path="model")

            if search.best_score_ > best_cv_score:
                best_cv_score = float(search.best_score_)
                best_name = model_name
                best_model = search.best_estimator_
                best_metrics = metrics

    model_path = MODELS_DIR / "best_model.joblib"
    metrics_path = MODELS_DIR / "model_info.json"

    joblib.dump(best_model, model_path)
    metrics_path.write_text(
        json.dumps(
            {
                "best_model_name": best_name,
                "best_cv_roc_auc": best_cv_score,
                "test_metrics": best_metrics,
                "feature_columns": list(x.columns),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"Saved best model to: {model_path}")
    print(f"Saved model metadata to: {metrics_path}")


if __name__ == "__main__":
    main()
