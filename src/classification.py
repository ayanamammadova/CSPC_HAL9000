import os
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, recall_score, precision_score,
                             f1_score, roc_auc_score, confusion_matrix,
                             ConfusionMatrixDisplay)
from sklearn.inspection import permutation_importance

GOODQUAL = 7

train = pd.read_csv("data/processed/train.csv")
test = pd.read_csv("data/processed/test.csv")

X_train = train.drop(columns="quality")
X_test = test.drop(columns="quality")

y_train = (train["quality"] >= GOODQUAL).astype(int)
y_test = (test["quality"] >= GOODQUAL).astype(int)

print(X_train.shape, X_test.shape)
print("Share of good wines:", y_train.mean())

baseline = DummyClassifier(strategy="most_frequent")
baseline.fit(X_train, y_train)
pred_baseline = baseline.predict(X_test)

print("\nBASELINE")
print("Accuracy:", accuracy_score(y_test, pred_baseline))
print("Recall:", recall_score(y_test, pred_baseline))

model = RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=42)
model.fit(X_train, y_train)
pred = model.predict(X_test)
proba = model.predict_proba(X_test)[:, 1]   # probability that each wine is good

print("\nRANDOM FOREST")
print("Accuracy: ", accuracy_score(y_test, pred))
print("Precision:", precision_score(y_test, pred))
print("Recall:   ", recall_score(y_test, pred))
print("F1:       ", f1_score(y_test, pred))
print("ROC AUC:  ", roc_auc_score(y_test, proba))

os.makedirs("results/figures", exist_ok=True)
os.makedirs("results/tables", exist_ok=True)

cm = confusion_matrix(y_test, pred)
print("\nConfusion matrix (rows = real, columns = predicted):")
print(cm)

ConfusionMatrixDisplay(cm, display_labels=["not good", "good"]).plot(cmap="Blues")
plt.title("Random forest: good vs not good")
plt.savefig("results/figures/confusion_matrix.png", dpi=150)
plt.close()


errors = test[["quality"]].copy()
errors["wrong"] = (pred != y_test.values).astype(int)

by_score = errors.groupby("quality")["wrong"].agg(["mean", "count"])
by_score.columns = ["error_rate", "n_wines"]
print("\nMisclassification rate by original taster score:")
print(by_score.round(3))

plt.bar(by_score.index.astype(str), by_score["error_rate"] * 100, color="indianred")
plt.xlabel("Taster score")
plt.ylabel("Wines misclassified (%)")
plt.title("Where the random forest makes mistakes")
plt.savefig("results/figures/error_by_score.png", dpi=150)
plt.close()


result = permutation_importance(model, X_test, y_test, scoring="roc_auc",
                                n_repeats=10, random_state=42)
importance = pd.Series(result.importances_mean, index=X_test.columns).sort_values()
 
print("\nFeature importance (drop in ROC AUC when the column is shuffled):")
print(importance.sort_values(ascending=False).round(4))

importance.plot(kind="barh", color="teal")
plt.xlabel("Drop in ROC AUC when the feature is shuffled")
plt.title("Which chemicals help identify a good wine?")
plt.tight_layout()
plt.savefig("results/figures/feature_importance.png", dpi=150)
plt.close()

metrics = pd.DataFrame({
    "metric": ["accuracy", "precision", "recall", "f1", "roc_auc"],
    "value": [
        accuracy_score(y_test, pred),
        precision_score(y_test, pred, zero_division=0),
        recall_score(y_test, pred, zero_division=0),
        f1_score(y_test, pred, zero_division=0),
        roc_auc_score(y_test, proba)
    ]
})

metrics.to_csv("results/tables/classification_metrics.csv", index=False)