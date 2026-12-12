import numpy as np
import pandas as pd
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
import matplotlib.pyplot as plt

train = pd.read_csv("data/processed/train.csv")
test = pd.read_csv("data/processed/test.csv")


X_train=train.drop(columns="quality").to_numpy()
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

print("Scaled training features:", X_train_scaled.shape)


#linear regression 

linear_model=LinearRegression()

linear_model.fit(X_train_scaled,y_train)

print("\nlinear regression coeficients:")
print("intercept:",linear_model.intercept_)
print("coeficients:", linear_model.coef_)

y_pred=linear_model.predict(X_test_scaled)
y_train_pred=linear_model.predict(X_train_scaled)

#testing metr
linear_mae = mean_absolute_error(y_test,y_pred)
linear_mse=mean_squared_error(y_test,y_pred)
linear_rmse =np.sqrt(linear_mse)
linear_r2 = r2_score(y_test,y_pred)

#training metr
linear_train_mae=mean_absolute_error(y_train,y_train_pred)
linear_train_mse =mean_squared_error(y_train,y_train_pred)
linear_train_rmse = np.sqrt(linear_train_mse)
linear_train_r2 = r2_score(y_train,y_train_pred)

n =X_train.shape[0]
p_linear=X_train.shape[1]

linear_train_adjusted_r2=1-(1 -linear_train_r2)*(n- 1) /(n - p_linear-1)


#polinomial regression degree 2 
polynomial_model = Pipeline([
    ("scaler", StandardScaler()),
    ("polynomial", PolynomialFeatures(degree=2, include_bias=False)),
    ("regression", LinearRegression())
])

polynomial_model.fit(X_train, y_train)


polynomial_predictions=polynomial_model.predict(X_test)

polynomial_train_predictions = polynomial_model.predict(X_train)

print("Polynomial predictions:", polynomial_predictions[:5])
print("Polynomial features:", polynomial_model.named_steps["polynomial"].n_output_features_)

polynomial_mae = mean_absolute_error(y_test, polynomial_predictions)
polynomial_mse = mean_squared_error(y_test, polynomial_predictions)
polynomial_rmse = np.sqrt(polynomial_mse)
polynomial_r2 = r2_score(y_test, polynomial_predictions)


polynomial_train_mae = mean_absolute_error(y_train, polynomial_train_predictions)
polynomial_train_mse = mean_squared_error(y_train, polynomial_train_predictions)
polynomial_train_rmse = np.sqrt(polynomial_train_mse)
polynomial_train_r2 = r2_score(y_train, polynomial_train_predictions)

p_polynomial=polynomial_model.named_steps["polynomial"].n_output_features_

polynomial_train_adjusted_r2 = 1 -(1-polynomial_train_r2) * (n - 1) / (n - p_polynomial - 1)

print("\nPolynomial Regression Metrics:")
print("MAE:", polynomial_mae)
print("MSE:", polynomial_mse)
print("RMSE:", polynomial_rmse)
print("R2:", polynomial_r2)

#table linear polynomial
comparison = pd.DataFrame({
    "Model": ["Linear Regression", "Polynomial Regression"],
    "MAE": [linear_mae, polynomial_mae],
    "MSE": [linear_mse, polynomial_mse],
    "RMSE": [linear_rmse, polynomial_rmse],
    "R2": [linear_r2, polynomial_r2]
})

comparison.to_csv("results/tables/regression_metrics.csv", index=False)

print("\nModel Comparison:")
print(comparison)

#training and test comparison

train_test_comparison = pd.DataFrame({
    "Model": [
        "Linear Regression",
        "Linear Regression",
        "Polynomial Regression",
        "Polynomial Regression"
    ],
    "Dataset": ["Train", "Test", "Train", "Test"],
    "MAE": [
        linear_train_mae,
        linear_mae,
        polynomial_train_mae,
        polynomial_mae
    ],
    "MSE": [
        linear_train_mse,
        linear_mse,
        polynomial_train_mse,
        polynomial_mse
    ],
    "RMSE": [
        linear_train_rmse,
        linear_rmse,
        polynomial_train_rmse,
        polynomial_rmse
    ],
    "R2": [
        linear_train_r2,
        linear_r2,
        polynomial_train_r2,
        polynomial_r2
    ],
    "Adjusted R2": [
        linear_train_adjusted_r2,
        np.nan,
        polynomial_train_adjusted_r2,
        np.nan
    ]
        
})

train_test_comparison.to_csv(
    "results/tables/regression_train_test.csv",
    index=False
)

print("\nTraining and test Comparison:")
print(train_test_comparison)

#plots
plt.figure(figsize=(8, 6))

plt.scatter(
    y_test,
    y_pred,
    alpha=0.5,
    label="Linear Regression"
)

plt.scatter(
    y_test,
    polynomial_predictions,
    alpha=0.5,
    label="Polynomial Regression"
)

plt.plot(
    [y_test.min(),y_test.max()],
    [y_test.min(),y_test.max()],
    linestyle="--",
    label="Perfect Predictions"
)

plt.xlabel("Actual Quality")
plt.ylabel("Predicted Quality")
plt.title("Actual vs Predicted Wine Quality")
plt.legend()
plt.grid(True)

plt.savefig("results/figures/regression_predictions.png")
plt.close()


#residuals and residuals plot
linear_residuals = y_test -y_pred
polynomial_residuals = y_test - polynomial_predictions

plt.figure(figsize=(8, 6))

plt.scatter(
    y_test,
    linear_residuals,
    alpha=0.5,
    label="Linear Regression"
)

plt.scatter(
    y_test,
    polynomial_residuals,
    alpha=0.5,
    label="Polynomial Regression"
)

plt.axhline(
    y=0,
    linestyle="--",
    label="Zero Residual"
)

plt.xlabel("Actual Quality")
plt.ylabel("Residuals")
plt.title("Residual Plot")
plt.legend()
plt.grid(True)

plt.savefig("results/figures/regression_residuals.png")
plt.close()


# histogram for quality distribution
plt.figure(figsize=(8, 6))

plt.hist(
    y_train,
    bins=np.arange(y_train.min()-0.5,y_train.max()+1.5, 1),
    edgecolor="black"
)

plt.xlabel("Wine Quality")
plt.ylabel("Frequency")
plt.title("Distribution of Wine Quality")
plt.xticks(range(int(y_train.min()), int(y_train.max()) + 1))
plt.grid(axis="y", alpha=0.3)

plt.savefig("results/figures/quality_distribution.png")
plt.close()