rule all:
    input:
        "data/processed/clean_wine.csv",
        "results/tables/statistics.csv",
        "results/tables/regression.csv",
        "results/tables/classification.csv",
        "results/tables/clustering.csv"

rule cleaning:
    input: "data/raw/winequality-data.csv"
    output: "data/processed/clean_wine.csv"
    shell: "python src/clean_data.py"
