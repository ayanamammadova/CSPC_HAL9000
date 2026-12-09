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
X_mean = X_train.mean(axis=0)
X_std = X_train.std(axis=0)

X_train_scaled = (X_train - X_mean)/X_std
X_test_scaled = (X_test - X_mean)/X_std


X_train_scaled = np.column_stack((
    np.ones(X_train_scaled.shape[0]),
    X_train_scaled
))

X_test_scaled = np.column_stack((
    np.ones(X_test_scaled.shape[0]),
    X_test_scaled
))

print("Scaled training features:", X_train_scaled.shape)
