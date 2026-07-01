# Credit Card Customer Segmentation using DBSCAN

## Overview

This project performs customer segmentation using the **DBSCAN (Density-Based Spatial Clustering of Applications with Noise)** algorithm on a credit card customer dataset. The objective is to group customers with similar spending behaviors while identifying unusual customers as outliers. The project demonstrates data preprocessing, feature scaling, dimensionality reduction, clustering, and visualization to gain meaningful business insights.

## Objectives

- Load and explore the credit card customer dataset.
- Handle missing values and preprocess the data.
- Standardize numerical features using StandardScaler.
- Reduce data dimensions using Principal Component Analysis (PCA).
- Train a DBSCAN clustering model.
- Identify customer segments and detect outliers.
- Visualize customer clusters and cluster distribution.
- Analyze customer behavior through cluster statistics.

## Technologies Used

- Python
- Pandas
- Matplotlib
- Scikit-learn

## Dataset

The dataset contains credit card customer information, including:

- Balance
- Purchase Amount
- One-off Purchases
- Installment Purchases
- Cash Advance
- Purchase Frequency
- Credit Limit
- Payments
- Minimum Payments
- Full Payment Percentage
- Tenure
- Other transaction-related features

## Methodology

The project follows a complete machine learning workflow:

- Loaded the credit card customer dataset using Pandas.
- Removed unnecessary columns and handled missing values.
- Standardized numerical features using StandardScaler.
- Applied Principal Component Analysis (PCA) for dimensionality reduction.
- Trained a DBSCAN clustering model to identify customer groups.
- Detected noise points (outliers) automatically.
- Visualized customer clusters using PCA.
- Generated cluster statistics and business insights based on customer behavior.

## Results

The model provides insights such as:

- Customer groups with similar spending patterns.
- Detection of unusual customers (outliers).
- Cluster-wise customer statistics.
- Distribution of customers across different clusters.
- Visualization of customer segments in two-dimensional space.

## Future Improvements

- Optimize DBSCAN parameters (eps and min_samples) for improved clustering.
- Compare DBSCAN with K-Means and Hierarchical Clustering.
- Build an interactive customer segmentation dashboard.
- Use larger real-world financial datasets for deeper analysis.

## Author

**Britto Domnic Aro J**

Aspiring Machine Learning Engineer | Python Developer | Data Analytics Enthusiast
