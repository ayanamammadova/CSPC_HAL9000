# Can a Machine Taste? Predicting Wine Quality from Chemical Composition Alone

UFAZ · Computer Science for Physics and Chemistry · Team HAL9000

## About the project

How closely can chemical measurements predict the quality score wine experts give a white wine? We used 11 measurements per wine from the dataset, including acidity, density, and alcohol content, and tried to answer that in three ways:

- **Regression:** Linear and degree-two polynomial regression predict a numerical quality score.
- **Classification:** A random forest predicts whether a wine scores 7 or higher. A majority-class classifier gives us a baseline to compare it against.
- **Clustering:** K-Means groups the wines by their standardized chemical measurements. We compare the average quality score of each group and plot the groups on two principal components.

One caveat: the dataset has only one recorded sensory score per wine. That lets us measure how close a model gets to that score, but it can’t tell us whether a model could replace an individual taster. For that, we’d also need the individual tasters’ ratings.

## Dataset

We got the files from the [UCI Wine Quality Dataset competition on Kaggle](https://www.kaggle.com/c/uci-wine-quality-dataset). The original study behind the data is [Cortez et al. (2009), *Modeling wine preferences by data mining from physicochemical properties*](https://doi.org/10.1016/j.dss.2009.05.016), and you’ll find more details in [the dataset notes](data/raw/winequality.names).

The workflow reads `data/raw/winequality-data.csv`. Each row has 11 chemical measurements, a quality score, and an identifier. The cleaning script drops the identifier first and then looks for exact duplicate rows.

| Cleaning or splitting step | Number of wines |
|---|---:|
| Labelled wines in the raw file | 3,918 |
| Wines remaining after duplicate removal | 3,298 |
| Training set | 2,638 |
| Test set | 660 |

The outlier check flagged 565 wines, but we kept them in the data. We split the wines into training and test sets with a stratified 80/20 split and random seed 42. Regression and classification both use this same split.

## Setup

You’ll need Git and Conda. Open a terminal and run:

```bash
git clone https://github.com/ayanamammadova/CSPC_HAL9000.git
cd CSPC_HAL9000
conda env create -f environment.yml
conda activate cspc
```

Run everything else from the repository root, the folder where the `Snakefile` lives.

## Running the workflow and tests

To run the whole workflow:

```bash
snakemake --cores 1
```

To run the test suite:

```bash
pytest
```

The repository already includes generated results. If you want to rebuild every target from the raw data, use:

```bash
snakemake --cores 1 --forceall
```

The workflow covers cleaning, descriptive statistics, regression, classification, clustering, and tests. There are eight tests in total: five cover cleaning and splitting, and three cover regression standardization, metrics, and adjusted R². We also checked a fresh clone with the revised environment, and all seven workflow steps completed. All eight tests passed, including after a forced rebuild.

## Results

| Analysis | Result |
|---|---|
| Linear regression | Mean absolute error of 0.570 quality points on the 660 test wines |
| Degree-two polynomial regression | Mean absolute error of 0.556 quality points on the same test wines |
| Random-forest classification | Accuracy of 0.811 and recall of 0.593 for wines scoring 7 or higher |
| K-Means clustering | Three groups of 1,038, 1,121, and 1,139 wines, with average quality scores of 5.90, 5.55, and 6.13 respectively |

Compared with linear regression, the polynomial model lowered the average absolute error by about 0.014 quality points. The random forest caught about 59% of the test wines that actually scored 7 or higher.

## Repository structure

| Path | What’s in it |
|---|---|
| `data/raw/` | The original labelled data, supplementary CSVs, and dataset notes |
| `data/processed/` | The cleaned dataset and the shared training and test sets |
| `src/` | Python scripts for inspection, cleaning, statistics, and modeling |
| `tests/` | Tests for cleaning, splitting, and regression |
| `results/tables/` | Cleaning summaries, descriptive statistics, hypothesis tests, model metrics, and cluster summaries |
| `results/figures/` | Exploratory plots, regression diagnostics, classification figures, and the PCA cluster plot |
| `Snakefile` | The workflow rules and their input and output files |
| `environment.yml` | The Conda environment, with the analysis packages pinned |
| `pytest.ini` | Pytest configuration |

### Supplementary files

- `data/raw/winequality-solution-input.csv` has the chemical measurements and identifiers for wines without quality labels. Our models are evaluated on the held-out portion of the labelled dataset instead.
- `data/raw/winequality-submission-example.csv` shows the competition submission format, with columns `id` and `quality`. Its example scores are left out of model training and evaluation.
- `src/data_inspection.py` is an optional script for poking around the raw file. Run `python src/data_inspection.py` to see column types, missing-value counts, duplicate counts, score frequencies, and summary statistics.

## Team contributions

| Team member | Contribution |
|---|---|
| Polad Mammadov | Ran all eight tests and confirmed they passed, independently reproduced the regression metrics, and committed updates to the README, the environment setup, and Git tracking of the Snakemake cache files. |
| Ayan Mammadova | Built the repository structure, connected the analysis and tests through Snakemake, and updated the environment and workflow instructions. |
| Ali Imanzade | Wrote the data cleaning, the stratified split, and their tests. Also produced the descriptive statistics, hypothesis tests, correlation heatmap, and alcohol-by-quality plot. |
| Irada Mahmudova | Added the raw dataset and the inspection script. Built the regression models, diagnostic plots, metric comparisons, and regression tests. |
| Kseniya Rakhmanina | Built the random-forest classifier, evaluated it against a majority-class baseline, and made the classification figures. |
| Ayaz Ismayilov | Built the K-Means clustering on standardized measurements, summarized quality scores by cluster, and visualized the groups with PCA. |


## Licence

The project code is released under the [MIT License](LICENSE). Copyright 2026 UFAZ HAL9000. Dataset attribution is in the Dataset section above.
