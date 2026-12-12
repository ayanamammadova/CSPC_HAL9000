
import numpy as np

from src.regression import (
    standardize_features,
    calculate_metrics,
    calculate_adjusted_r2
)


def test_standardize_features():
    X_train = np.array([
        [1, 10],
        [2, 20],
        [3, 30]
    ])

    X_test = np.array([
        [4, 40]
    ])

    X_train_scaled, X_test_scaled = standardize_features(
        X_train, X_test
    )

    assert np.allclose(X_train_scaled.mean(axis=0), [0, 0])
    assert np.allclose(X_train_scaled.std(axis=0), [1, 1])
    assert np.allclose(X_test_scaled, [[2.44948974, 2.44948974]])


def test_calculate_metrics():
    y_true = np.array([3, 5, 7])
    y_pred = np.array([2, 5, 8])

    metrics = calculate_metrics(y_true, y_pred)

    assert metrics["MAE"] == 2 / 3
    assert np.isclose(metrics["MSE"], 2 / 3)
    assert np.isclose(metrics["RMSE"], np.sqrt(2 / 3))
    assert np.isclose(metrics["R2"], 0.75)


def test_calculate_adjusted_r2():
    r2 = 0.8
    n = 100
    p = 5

    adjusted_r2 = calculate_adjusted_r2(r2, n, p)

    expected = 1 - (1 - r2) * (n - 1) / (n - p - 1)

    assert np.isclose(adjusted_r2, expected)
