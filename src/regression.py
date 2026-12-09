import numpy as np
import pandas as pd
train = pd.read_csv("data/processed/train.csv")
test = pd.read_csv("data/processed/test.csv")


X_train = train.drop(columns="quality").to_numpy()
y_train = train["quality"].to_numpy()

X_test = test.drop(columns="quality").to_numpy()
y_test = test["quality"].to_numpy()


print("Training features:", X_train.shape)
print("Training target:", y_train.shape)
print("Testing features:", X_test.shape)
print("Testing target:", y_test.shape)
