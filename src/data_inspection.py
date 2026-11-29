import pandas as pd

df = pd.read_csv("data/raw/winequality-data.csv")

print("Dataset shape:", df.shape)

print("\nData types:")
print(df.dtypes)

print("\nMissing values:")
print(df.isnull().sum())

print("\nDuplicates:", df.duplicated().sum())

print("\nQuality distribution:")
print(df["quality"].value_counts().sort_index())

print("\nStatistics:")
print(df.describe())