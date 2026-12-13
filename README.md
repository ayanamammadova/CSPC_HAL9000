# Can a Machine Taste? Predicting Wine Quality from Chemical Composition Alone

UFAZ · Computer Science for Physics and Chemistry · Team HAL9000

## About the project

How closely can chemical measurements predict the quality score wine experts give a white wine? We worked with the dataset’s 11 measurements per wine, including acidity, density, and alcohol content, and tried to answer that in three ways:

- **Regression:** We fit linear and degree-two polynomial regression models to predict the quality score as a number.
- **Classification:** A random forest predicts whether a wine scores 7 or higher, and we compare it against a majority-class baseline.
- **Clustering:** K-Means groups the wines by their standardized chemical measurements. We compare each group’s average quality score and plot the groups on two principal components.

One caveat: the dataset only has a single recorded sensory score for each wine. That lets us measure how close a model gets to that score, but it can’t tell us whether a model could replace an individual taster. For that, we’d need each taster’s own ratings.

## Dataset

We got the files from the [UCI Wine Quality Dataset competition on Kaggle](https://www.kaggle.com/c/uci-wine-quality-dataset). The original study behind the data is [Cortez et al. (2009), *Modeling wine preferences by data mining from physicochemical properties*](https://doi.org/10.1016/j.dss.2009.05.016). You’ll find more details in [the dataset notes](data/raw/winequality.names).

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

The workflow covers cleaning, descriptive statistics, regression, classification, clustering, and tests. There are 22 tests in total, and they all passed when we ran `pytest`: five cover cleaning and splitting, three cover regression, six cover classification, and eight cover clustering.

## Results

| Analysis | Result |
|---|---|
| Linear regression | Predictions are off by 0.570 quality points on average (mean absolute error) across the 660 test wines |
| Degree-two polynomial regression | Predictions are off by 0.556 quality points on average (mean absolute error) across the same test wines |
| Random-forest classification | Accuracy of 0.811, with recall of 0.593 for wines scoring 7 or higher |
| K-Means clustering | Three groups of 1,038, 1,121, and 1,139 wines, with average quality scores of 5.90, 5.55, and 6.13, in that order |

Compared with linear regression, the polynomial model lowered the average absolute error by about 0.014 quality points. The random forest caught about 59% of the test wines that actually scored 7 or higher.

## Repository structure

| Path | What’s in it |
|---|---|
| `data/raw/` | The original labelled data, supplementary CSVs, and dataset notes |
| `data/processed/` | The cleaned dataset and the shared training and test sets |
| `src/` | Python scripts for inspection, cleaning, statistics, and modeling |
| `tests/` | Tests for cleaning, splitting, regression, classification, and clustering |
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
| Polad Mammadov | Led the project, took care of the README and the integration work, and did the final checks. |
| Ayan Mammadova | Set up the repository and wired up the pipeline through the environment file and the Snakefile. |
| Ali Imanzade | Cleaned and split the data, did the exploratory data analysis and hypothesis tests, and wrote the cleaning and classification tests. Also helped with the paper writing and LaTeX. |
| Irada Mahmudova | Built the regression models, along with their metrics, tests, and plots. |
| Kseniya Rakhmanina | Implemented the random-forest classification, the confusion matrix, and the feature importance. Also helped with the paper writing and LaTeX. |
| Ayaz Ismayilov | Ran the PCA and K-Means clustering and also worked on the presentation. |

## Licence

The project code is released under the [MIT License](LICENSE). Copyright 2026 UFAZ HAL9000. Dataset attribution is in the Dataset section above.
