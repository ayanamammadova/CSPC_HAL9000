# Can a Machine Taste? Predicting Wine Quality from Chemical Composition Alone

UFAZ · Computer Science for Physics and Chemistry · Team HAL9000

How close can a model get to a wine taster’s quality score if all it sees is chemical measurements? That’s what we’re testing here. We train models on wines with known scores, then compare their predictions with the recorded scores for 660 wines we held out for testing. One catch: the data has only one score per wine, so we can’t say how much individual tasters agree with each other.

## Data

The raw data lives in `data/raw/winequality-data.csv`. Each row has 11 chemical measurements (acidity, residual sugar, density, pH, and alcohol content are some of them), a quality score in the `quality` column, and an `id`. There are extra notes about the dataset in `data/raw/winequality.names`.

Our cleaning script drops the `id` column and throws out 620 exact duplicate rows, so 3,918 records become 3,298 wines. It also flags 565 of those wines for unusually high or low measurements (using the interquartile range), but we leave them in the analysis. Then it splits the 3,298 wines into 2,638 for training and 660 for testing. The split uses a fixed seed of 42 and keeps the proportions of quality scores roughly the same in both sets.

## Setup

Make sure Git and Conda are installed, then run these commands in a terminal:

```bash
git clone https://github.com/ayanamammadova/CSPC_HAL9000.git
cd CSPC_HAL9000
conda env create -f environment.yml
conda activate cspc
```

Run everything below from the repository root (the folder with the Snakefile in it). If you already created the environment, `conda activate cspc` is all you need.

## Running the analysis

First, check that the cleaning and splitting code works:

```bash
pytest -q
```

The eight tests check that the `id` column gets dropped, that duplicates get removed, that the split has the right sizes, that the quality classes show up in the test split, and that the split is repeatable.

Next, generate the descriptive statistics and plots:

```bash
snakemake --cores 1 results/tables/descriptive_statistics.csv
```

If the cleaned dataset is missing, this runs the cleaning step too. The statistics script makes a correlation heatmap and a boxplot of alcohol by quality, and it runs hypothesis tests that compare alcohol content between wines scoring at least 7 and wines scoring below 7. Snakemake can skip steps whose outputs already exist.

Then rerun the regression and look at the scores:

```bash
snakemake --cores 1 --force regression
cat results/tables/regression_metrics.csv
```

Both models use the same training and test files. Linear regression fits a weighted combination of the measurements, and degree-2 polynomial regression adds squared measurements and pairwise interactions on top of that. Both scale the measurements with parameters learned from the training set.

## Regression results

Here’s what we got:

| Model | MAE | MSE | RMSE | R² |
|---|---:|---:|---:|---:|
| Linear regression | 0.570 | 0.529 | 0.727 | 0.335 |
| Degree-2 polynomial regression | 0.556 | 0.494 | 0.703 | 0.379 |

MAE is the average absolute difference between predicted and recorded scores. On the held-out wines, polynomial regression’s MAE is about 0.014 quality points lower than linear regression’s. To see individual predictions next to the recorded scores, open `results/figures/regression_predictions.png`.

## Workflow status

To run the whole workflow:

```bash
snakemake --cores 1
```

Heads up: this doesn’t finish yet. Classification and clustering are still pending in this version, and the Snakefile already expects what they produce (metrics, a confusion matrix, a cluster summary, and a PCA plot). Those scripts are empty, so the command stops because the files are missing.

All five tests passed locally. We also forced a regression run on the existing split, and it reproduced the saved metrics to six decimal places. That run used Python 3.11.16 and Snakemake 9.27.0, but `environment.yml` specifies Snakemake 9.22.0, so the Snakemake versions differ. We still haven’t done a full run from a fresh clone with the pinned environment.

## Repository guide

| Path | Contents |
|---|---|
| `data/raw/` | Original data and dataset notes |
| `data/processed/` | Cleaned data and shared training and test splits |
| `src/` | Python scripts for inspection, cleaning, statistics, and modeling |
| `tests/` | Tests for cleaning and splitting |
| `results/tables/` | Cleaning summary, descriptive statistics, hypothesis tests, and regression metrics |
| `results/figures/` | Exploratory plots and regression figures |
| `Snakefile` | Workflow rules and output targets |
| `environment.yml` | Conda environment and dependency versions |

## Team contributions

| Member | Assigned role | Confirmed contribution |
|---|---|---|
| Polad Mammadov | Lead and integration | Ran the five tests and independently reproduced the regression metrics on the shared test set. |
| Ayan Mammadova | Pipeline | Worked on the Snakemake workflow, pipeline automation, and integration of the project components |
| [Name] | Data and statistics | [Confirm completed work] |
| [Name] | Regression | [Confirm completed work] |
| [Name] | Classification | [Confirm completed work] |
| [Name] | Writing, LaTeX, and unsupervised analysis | [Confirm completed work] |

## License

The project code is released under the [MIT License](LICENSE).
