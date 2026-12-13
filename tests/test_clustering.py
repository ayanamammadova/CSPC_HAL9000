import runpy
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import pandas as pd
import pytest

SCRIPT = Path(__file__).parent.parent / "src" / "clustering.py"


def small_data():
    """Fake dataset with three distinct groups of wines."""
    return pd.DataFrame({
        "alcohol": [
            9.0, 9.1, 8.9,
            11.0, 11.1, 10.9,
            13.0, 13.1, 12.9
        ],
        "pH": [
            3.1, 3.2, 3.0,
            3.4, 3.5, 3.3,
            3.7, 3.8, 3.6
        ],
        "residual.sugar": [
            5.0, 5.1, 4.9,
            10.0, 10.1, 9.9,
            15.0, 15.1, 14.9
        ],
        "quality": [5, 5, 6, 6, 6, 7, 7, 7, 8],
    })


def run(tmp_path, monkeypatch, df):
    folder = tmp_path / "data" / "processed"
    folder.mkdir(parents=True)
    df.to_csv(folder / "clean_wine.csv", index=False)

    (tmp_path / "results" / "tables").mkdir(parents=True)
    (tmp_path / "results" / "figures").mkdir(parents=True)

    monkeypatch.chdir(tmp_path)
    return runpy.run_path(str(SCRIPT))


def test_three_clusters(tmp_path, monkeypatch):
    out = run(tmp_path, monkeypatch, small_data())

    assert len(set(out["labels"])) == 3


def test_all_wines_are_assigned(tmp_path, monkeypatch):
    out = run(tmp_path, monkeypatch, small_data())

    assert len(out["labels"]) == len(small_data())


def test_cluster_summary(tmp_path, monkeypatch):
    out = run(tmp_path, monkeypatch, small_data())

    assert out["summary"]["count"].sum() == len(small_data())
    assert "mean" in out["summary"].columns


def test_pca_dimensions(tmp_path, monkeypatch):
    out = run(tmp_path, monkeypatch, small_data())

    assert out["X_pca"].shape == (len(small_data()), 2)


def test_files_are_saved(tmp_path, monkeypatch):
    run(tmp_path, monkeypatch, small_data())
    
    assert (tmp_path / "results/tables/cluster_summary.csv").exists()
    assert (tmp_path / "results/figures/clusters_pca.png").exists()


def test_no_data_file(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(FileNotFoundError):
        runpy.run_path(str(SCRIPT))


def test_no_quality_column(tmp_path, monkeypatch):
    bad = small_data().drop(columns="quality")
    with pytest.raises(KeyError):
        run(tmp_path, monkeypatch, bad)


def test_text_instead_of_number(tmp_path, monkeypatch):
    bad = small_data()
    bad["alcohol"] = "abc"
    with pytest.raises(ValueError):
        run(tmp_path, monkeypatch, bad)


