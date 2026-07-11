import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.modeling import build_preprocessor


def test_pipeline_fits_and_predicts():
    x = pd.DataFrame(
        {
            "age": [63, 37, 41, 56, 57, 57, 56, 44],
            "sex": [1, 1, 0, 1, 0, 1, 0, 1],
            "cp": [3, 2, 1, 1, 0, 0, 1, 2],
            "trestbps": [145, 130, 130, 120, 120, 140, 140, 120],
            "chol": [233, 250, 204, 236, 354, 192, 294, 263],
            "fbs": [1, 0, 0, 0, 0, 0, 0, 0],
            "restecg": [0, 1, 0, 1, 1, 1, 0, 1],
            "thalach": [150, 187, 172, 178, 163, 148, 153, 173],
            "exang": [0, 0, 0, 0, 1, 0, 0, 0],
            "oldpeak": [2.3, 3.5, 1.4, 0.8, 0.6, 0.4, 1.3, 0.0],
            "slope": [0, 0, 2, 2, 2, 1, 1, 2],
            "ca": [0, 0, 0, 0, 0, 0, 0, 0],
            "thal": [1, 2, 2, 2, 2, 1, 2, 3],
        }
    )
    y = [1, 0, 0, 0, 1, 1, 0, 0]

    pipeline = Pipeline(
        steps=[
            ("preprocess", build_preprocessor(x)),
            ("classifier", LogisticRegression(max_iter=1000)),
        ]
    )

    pipeline.fit(x, y)
    preds = pipeline.predict(x)

    assert len(preds) == len(y)
