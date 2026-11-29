import pandas as pd
from sklearn.model_selection import train_test_split

def load_raw(path):
    """Read the raw CSV and return a DataFrame."""
    return pd.read_csv(path)
def drop_id(df):
    """Return df without the 'id' column."""
    return df.drop(columns="id")
def remove_duplicates(df):
    """Return df with exact duplicate rows removed."""
    return df.drop_duplicates()
def flag_outliers_iqr(df):
    """Return a True/False table marking values outside the IQR range."""
    X = df.drop(columns="quality")
    q1 = X.quantile(0.25)
    q3 = X.quantile(0.75)
    iqr = q3 - q1
    return (X < q1 - 1.5 * iqr) | (X > q3 + 1.5 * iqr)
def split_data(df):
    """Split the DataFrame into training and testing sets."""
    return train_test_split(df, test_size=0.2, stratify=df["quality"], random_state=42)

if __name__ == "__main__":

    df = load_raw("data/raw/winequality-data.csv")
    n_raw = len(df)
    print("Raw:", df.shape)
    df = drop_id(df)
    print("Without id:", df.shape)
    df = remove_duplicates(df)
    n_dedup = len(df)
    print("Without duplicates:", df.shape)
    flags = flag_outliers_iqr(df)
    print("Wines flagged by IQR:", flags.any(axis=1).sum())
    train, test = split_data(df)
    print("Train:", train.shape, "Test:", test.shape)
    df.to_csv("data/processed/clean_wine.csv", index=False)
    train.to_csv("data/processed/train.csv", index=False)
    test.to_csv("data/processed/test.csv", index=False)
    summary = pd.DataFrame({
        "step": ["raw", "after removing duplicates", "flagged by IQR (kept)", "train set", "test set"], 
        "rows": [n_raw, n_dedup, flags.any(axis=1).sum(), len(train), len(test)],
})
    summary.to_csv("results/tables/cleaning_summary.csv", index=False)
