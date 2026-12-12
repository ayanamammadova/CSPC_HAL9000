rule all:
    input:
        "data/processed/clean_wine.csv",
        "results/tables/cleaning_summary.csv",
        "results/tables/descriptive_statistics.csv",
        "results/figures/correlation_heatmap.png",
        "results/figures/alcohol_by_quality.png",
        "results/tables/hypothesis_tests.csv",
        "results/test_cleaning.done",
        "results/tables/regression_metrics.csv",
        "results/figures/regression_predictions.png",
        "results/tables/classification_metrics.csv",
        "results/figures/confusion_matrix.png",
        "results/tables/cluster_summary.csv",
        "results/figures/clusters_pca.png",
        "results/figures/error_by_score.png",
        "results/figures/feature_importance.png",
        "results/tables/regression_train_test.csv",
        "results/figures/regression_residuals.png",
        "results/figures/quality_distribution.png",


rule clean_data:
    input: "data/raw/winequality-data.csv"

    output:
        clean="data/processed/clean_wine.csv",
        train="data/processed/train.csv",
        test="data/processed/test.csv",
        summary="results/tables/cleaning_summary.csv"
    shell: "python src/cleaning.py"


rule eda_stats:
    input: "data/processed/clean_wine.csv"
    output:
        "results/tables/descriptive_statistics.csv",
        "results/figures/correlation_heatmap.png",
        "results/figures/alcohol_by_quality.png",
        "results/tables/hypothesis_tests.csv"
    shell: "python src/eda_stats.py"


rule regression:
    input:
        "data/processed/train.csv",
        "data/processed/test.csv"
    output:
        "results/tables/regression_metrics.csv",
        "results/tables/regression_train_test.csv",
        "results/figures/regression_predictions.png",
        "results/figures/regression_residuals.png",
        "results/figures/quality_distribution.png"
    shell:
        "python src/regression.py"


rule classification:
    input:"data/processed/train.csv", "data/processed/test.csv"
    output:
        "results/tables/classification_metrics.csv",
        "results/figures/confusion_matrix.png",
        "results/figures/error_by_score.png",
        "results/figures/feature_importance.png"
    shell: "python src/classification.py"


rule clustering:
    input: "data/processed/clean_wine.csv"
    output:
        "results/tables/cluster_summary.csv",
        "results/figures/clusters_pca.png"
    shell: "python src/clustering.py"

rule test_cleaning:
    input:
        "src/cleaning.py",
        "tests/test_cleaning.py"
    output:
        touch("results/test_cleaning.done")
    shell:
        "pytest -v tests/test_cleaning.py"