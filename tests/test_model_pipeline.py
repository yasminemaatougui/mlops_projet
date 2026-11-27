import pandas as pd
import pytest

from model_pipeline import FEATURE_ORDER, predict, train_model


def test_train_and_predict():
    X = pd.DataFrame(
        [[600, 0, 40, 3, 5000.0, 1, 1, 1, 50000.0],
         [700, 1, 30, 5, 0.0, 2, 0, 0, 80000.0]] * 10,
        columns=FEATURE_ORDER,
    )
    y = pd.Series([0, 1] * 10)
    model = train_model(X, y)
    result = predict(model, [650, 1, 35, 4, 1000.0, 1, 1, 1, 60000.0])
    assert result[0] in (0, 1)


def test_missing_file():
    from model_pipeline import prepare_data

    with pytest.raises(FileNotFoundError):
        prepare_data("fichier_inexistant.csv")