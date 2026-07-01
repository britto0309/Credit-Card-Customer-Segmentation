# ============================================================
# CREDIT CARD CUSTOMER SEGMENTATION USING DBSCAN
# ============================================================

# -------------------------
# Import Libraries
# -------------------------

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import DBSCAN
from sklearn.decomposition import PCA

# -------------------------
# Load Dataset
# -------------------------

df = pd.read_csv("CC GENERAL.csv")

print("\nCREDIT CARD DATASET\n")
print(df.head())

# -------------------------
# Dataset Information
# -------------------------

print("\nDataset Information\n")
print(df.info())

print("\nMissing Values\n")
print(df.isnull().sum())

# -------------------------
# Remove Customer ID
# -------------------------

df.drop("CUST_ID", axis=1, inplace=True)

# -------------------------
# Fill Missing Values
# -------------------------

df.fillna(df.mean(numeric_only=True), inplace=True)

print("\nMissing Values After Cleaning\n")
print(df.isnull().sum())

# -------------------------
# Feature Scaling
# -------------------------

scaler = StandardScaler()

X_scaled = scaler.fit_transform(df)

# -------------------------
# PCA (2 Components)
# -------------------------

pca = PCA(n_components=2)

X_pca = pca.fit_transform(X_scaled)

print("\nShape After PCA :", X_pca.shape)

# -------------------------
# Train DBSCAN Model
# -------------------------

model = DBSCAN(
    eps=1.5,
    min_samples=8
)

clusters = model.fit_predict(X_scaled)

# Add Cluster Labels

df["Cluster"] = clusters

# ============================================================
# CLUSTER ANALYSIS
# ============================================================

print("\nCluster Labels\n")

print(df["Cluster"].value_counts().sort_index())

# Number of Clusters

num_clusters = len(set(clusters))

if -1 in clusters:
    num_clusters -= 1

print("\nNumber of Clusters :", num_clusters)

# Number of Noise Points

noise = list(clusters).count(-1)

print("Noise Points :", noise)

# Cluster Summary

print("\nCluster Summary\n")

print(df.groupby("Cluster").mean())

# ============================================================
# GRAPH 1
# CUSTOMER CLUSTERS
# ============================================================

plt.figure(figsize=(9,6))

scatter = plt.scatter(
    X_pca[:,0],
    X_pca[:,1],
    c=clusters,
    cmap="rainbow",
    s=35
)

plt.xlabel("Principal Component 1")

plt.ylabel("Principal Component 2")

plt.title("Customer Segmentation using DBSCAN")

plt.colorbar(scatter,label="Cluster")

plt.grid(True)

plt.show()

# ============================================================
# GRAPH 2
# NOISE DETECTION
# ============================================================

plt.figure(figsize=(9,6))

colors=[]

for c in clusters:

    if c==-1:
        colors.append("red")

    else:
        colors.append("blue")

plt.scatter(
    X_pca[:,0],
    X_pca[:,1],
    c=colors,
    s=35
)

plt.title("Noise Detection using DBSCAN")

plt.xlabel("Principal Component 1")

plt.ylabel("Principal Component 2")

plt.grid(True)

plt.show()

# ============================================================
# GRAPH 3
# CUSTOMERS PER CLUSTER
# ============================================================

cluster_count = df["Cluster"].value_counts().sort_index()

plt.figure(figsize=(8,5))

plt.bar(
    cluster_count.index.astype(str),
    cluster_count.values
)

plt.xlabel("Cluster")

plt.ylabel("Number of Customers")

plt.title("Customers in Each Cluster")

plt.grid(axis="y")

plt.show()

# ============================================================
# BUSINESS INSIGHTS
# ============================================================

print("\n========== BUSINESS INSIGHTS ==========\n")

for cluster in sorted(df["Cluster"].unique()):

    if cluster==-1:

        print("Cluster -1 : Outlier Customers")
        print("These customers have unusual spending behaviour.\n")

    else:

        print(f"Cluster {cluster}")

        temp=df[df["Cluster"]==cluster]

        print("Customers :",len(temp))

        print("Average Balance :",round(temp["BALANCE"].mean(),2))

        print("Average Purchases :",round(temp["PURCHASES"].mean(),2))

        print("Average Credit Limit :",round(temp["CREDIT_LIMIT"].mean(),2))

        print("-------------------------------------")


