"""One module per algorithm, all written with NumPy only. Each exposes PARAM_GRID and build_model(random_state, **params).
Every model offers fit(X, y), spam_score(X) (probability-like score of the spam class) and predict(X);
the attribute `representation` says whether it consumes the dense TF-IDF matrix or the binary tree features."""
