# Algorithms implemented with NumPy

The following algorithms are implemented directly in this folder; they are standalone NumPy implementations.

- `kmeans.py`: Lloyd K-Means, random restarts, Euclidean distance.
- `kmedoids.py`: PAM-style K-Medoids using pairwise Euclidean distances.
- `dbscan.py`: density-connected expansion with `eps` and `min_samples`.
- `hierarchical.py`: agglomerative hierarchical clustering with average linkage.
- `optics.py`: OPTICS ordering/reachability and fixed `max_eps` cluster extraction.
- `gmm.py`: Gaussian Mixture Model trained by Expectation-Maximization.

Metrics, standardization, and PCA (SVD) are also implemented in `scripts/train_evaluate.py` using NumPy.
