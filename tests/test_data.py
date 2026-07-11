import pandas as pd

from src.data_utils import clean_dataframe


def test_clean_dataframe_binarizes_target():
    raw = pd.DataFrame(
        {
            "age": [63, 37],
            "sex": [1, 0],
            "cp": [3, 2],
            "trestbps": [145, 130],
            "chol": [233, 250],
            "fbs": [1, 0],
            "restecg": [0, 1],
            "thalach": [150, 187],
            "exang": [0, 0],
            "oldpeak": [2.3, 3.5],
            "slope": [0, 0],
            "ca": ["0", "?"],
            "thal": ["1", "2"],
            "target_raw": [0, 2],
        }
    )

    clean = clean_dataframe(raw)

    assert "target" in clean.columns
    assert set(clean["target"].unique()) == {0, 1}
    assert clean["ca"].isna().sum() == 1
