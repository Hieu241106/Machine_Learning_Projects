# Project overview — Mall Customer Segmentation

## Objective
Apply unsupervised learning to group retail customers with similar age, annual income and spending score, then interpret the resulting customer segments. This follows Practice Exercise 3 in the supplied Chapter 3 material.

## Dataset
`data/raw_data/Mall_Customers.csv`: 200 rows and five columns (`CustomerID`, `Gender`, `Age`, `Annual Income (k$)`, `Spending Score (1-100)`). `CustomerID` is an identifier and is excluded from distance calculations. `Gender` is retained for descriptive analysis, while the three numeric fields specified in the exercise are scaled and used for clustering.

## Workflow
1. Explore distributions, missing values, duplicates and outliers.
2. Standardize Age, Annual Income and Spending Score.
3. Compare K-Means, K-Medoids (optional dependency), DBSCAN, Agglomerative Hierarchical, OPTICS and Gaussian Mixture Model.
4. Evaluate with Silhouette, Davies–Bouldin and Calinski–Harabasz where mathematically defined. Use elbow and silhouette sweeps to select K for K-Means.
5. Profile clusters and visualize income/spending and PCA projections, plus a hierarchical dendrogram.
6. Complete the additional exercise with pixel-level K-Means image segmentation.

## Interpretation caveat
Cluster IDs are arbitrary labels, not rankings. Segment names/marketing meanings should be assigned only after inspecting the saved cluster profile table. Density methods may label observations as noise (-1); their metrics are calculated on non-noise observations only.
