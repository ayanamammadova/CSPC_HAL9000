import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
def load_clean(path):
    return pd.read_csv(path)
def descriptive_stats(df):
    """Return mean, std, min, quartiles and max for every column."""
    return df.describe().T
def plot_correlation_heatmap(df, path):
    """Save a heatmap of correlations between all columns."""
    plt.figure(figsize=(10, 8))
    sns.heatmap(df.corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0)
    plt.title("Correlation matrix of white wine features")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
def plot_alcohol_by_quality(df, path):
    """Save a boxplot of alcohol content for each quality level."""
    plt.figure(figsize=(8, 5))
    sns.boxplot(data=df, x="quality", y="alcohol", color="lightsteelblue")
    plt.xlabel("Quality score (tasters)")
    plt.ylabel("Alcohol (% vol)")
    plt.title("Alcohol content by quality level")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
def split_by_quality(df, threshold=7):
    """Return alcohol values for good wines (>= threshold) and the rest."""
    good = df.loc[df["quality"] >= threshold, "alcohol"]
    rest = df.loc[df["quality"] < threshold, "alcohol"]
    return good,rest
def run_hypothesis_tests(good, rest):
    sw_good = stats.shapiro(good)
    sw_rest = stats.shapiro(rest)
    mw = stats.mannwhitneyu(good, rest, alternative="two-sided")
    return pd.DataFrame({
        "test": ["Shapiro-Wilk", "Shapiro-Wilk", "Mann-Whitney U"],
        "group": ["good (>=7)", "rest (<7)", "good vs rest"],
        "statistic": [sw_good.statistic, sw_rest.statistic, mw.statistic],
        "p_value": [sw_good.pvalue, sw_rest.pvalue, mw.pvalue],
    })

if __name__ == "__main__":
    df = load_clean("data/processed/clean_wine.csv")
    descriptive_stats(df).to_csv("results/tables/descriptive_statistics.csv")
    plot_correlation_heatmap(df, "results/figures/correlation_heatmap.png")
    plot_alcohol_by_quality(df, "results/figures/alcohol_by_quality.png")
    print("Saved descriptive statistics and heatmap.")
    good,rest = split_by_quality(df)
    print("Median alcohol - good:", good.median(), "rest:", rest.median())
    results = run_hypothesis_tests(good, rest)
    print(results)
    results.to_csv("results/tables/hypothesis_tests.csv", index=False)





