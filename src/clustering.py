import pandas as pd
df = pd.read_csv("data/processed/clean_wine.csv")
print(df.shape)
X = df.drop(columns="quality")
quality = df["quality"]
print(X.shape)
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
print(X_scaled.mean().round(2), X_scaled.std().round(2))
from sklearn.decomposition import PCA

pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)
print(X_pca.shape)
print(pca.explained_variance_ratio_.round(3))
from sklearn.cluster import KMeans

kmeans = KMeans(n_clusters=3, n_init=10, random_state=42)
labels = kmeans.fit_predict(X_scaled)

summary = pd.DataFrame({"cluster": labels, "quality": quality})
summary = summary.groupby("cluster")["quality"].agg(["count", "mean"]).round(2)
print(summary)

summary.to_csv("results/tables/cluster_summary.csv")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.figure(figsize=(7, 5))
plt.scatter(X_pca[:, 0], X_pca[:, 1], c=labels, cmap="viridis", s=8, alpha=0.6)
plt.xlabel("PC1 (29.2% of variance)")
plt.ylabel("PC2 (14.6% of variance)")
plt.title("K-Means clusters of white wines in PCA space")
plt.colorbar(label="Cluster")
plt.tight_layout()
plt.savefig("results/figures/clusters_pca.png", dpi=150)
plt.close()
print("Saved cluster table and plot.")