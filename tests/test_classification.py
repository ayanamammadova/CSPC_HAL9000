import runpy
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import pandas as pd
import pytest

SCRIPT = Path(__file__).parent.parent / "src" / "classification.py"


def small_data():
    """fake dataset for tests"""
    return pd.DataFrame({
        "alcohol": [9.0, 9.5, 12.0] * 10,
        "pH": [3.1, 3.2, 3.3] * 10,
        "quality": [5, 6, 7] * 10,
    })


def run(tmp_path, monkeypatch, train, test):
    folder = tmp_path / "data" / "processed"
    folder.mkdir(parents=True)
    train.to_csv(folder / "train.csv", index=False)
    test.to_csv(folder / "test.csv", index=False)
    monkeypatch.chdir(tmp_path)
    return runpy.run_path(str(SCRIPT))


def test_good_wine(tmp_path, monkeypatch): 
    out = run(tmp_path, monkeypatch, small_data(), small_data())
    assert out["y_test"].sum() == 10
    assert "quality" not in out["X_train"].columns


def test_predictions(tmp_path, monkeypatch):
    out = run(tmp_path, monkeypatch, small_data(), small_data())
    assert (out["pred"] == out["y_test"]).all()


def test_files_are_saved(tmp_path, monkeypatch):
    run(tmp_path, monkeypatch, small_data(), small_data())
    assert (tmp_path / "results/tables/classification_metrics.csv").exists()
    assert (tmp_path / "results/figures/confusion_matrix.png").exists()
    assert (tmp_path / "results/figures/error_by_score.png").exists()
    assert (tmp_path / "results/figures/feature_importance.png").exists()


def test_no_data_files(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(FileNotFoundError):
        runpy.run_path(str(SCRIPT))


def test_no_quality_column(tmp_path, monkeypatch):
    bad = small_data().drop(columns="quality")
    with pytest.raises(KeyError):
        run(tmp_path, monkeypatch, bad, small_data())


def test_text_instead_of_number(tmp_path, monkeypatch):
    bad = small_data()
    bad["alcohol"] = "abc"
    with pytest.raises(ValueError):
        run(tmp_path, monkeypatch, bad, small_data())