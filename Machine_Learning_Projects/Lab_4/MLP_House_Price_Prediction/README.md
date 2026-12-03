# MLP House Price Prediction

Project for **Practice Exercise 4 – Multilayer Perceptron Regression: Predicting House Prices**.

The folder layout follows the supplied Mall Customer Segmentation sample: `data/`, `model/algorithms/`, `model/saved_models/`, `scripts/`, `outputs/`, and `docs/`. The implementation follows the assignment requirements: a TensorFlow/Keras MLP and comparison with Linear Regression, Decision Tree Regression, and Random Forest Regression.

## Dataset
- `data/raw_data/BostonHousing.csv` (included locally; no download needed)
- 506 rows, 13 input features, target `medv`
- CSV mirror: https://github.com/selva86/datasets/blob/master/BostonHousing.csv
- Original dataset: Harrison & Rubinfeld (1978), Boston Housing.
- Historical teaching dataset only; not suitable for current home valuation.

## Algorithms
1. MLP Regression using `tensorflow.keras.Sequential`, Dense(32, ReLU), Dense(16, ReLU), Dense(1, linear), Adam optimizer, and MSE loss.
2. Linear Regression.
3. Decision Tree Regression.
4. Random Forest Regression.

The comparison estimators use scikit-learn as shown in the assignment. The main MLP uses TensorFlow/Keras as explicitly shown in the assignment.

## Install
Recommended Python 3.10 or 3.11:
```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## Run all
From this folder:
```bash
python scripts/run_all.py
```

The pipeline prepares data, performs EDA, trains/evaluates MLP, and compares all four models.

## Outputs
- `outputs/figures/`: distributions, correlation heatmap, MLP learning curve, actual-vs-predicted and comparison charts.
- `outputs/tables/`: EDA summary, predictions, metrics and model comparison.
- `outputs/logs/`: training history and execution logs.
- `model/saved_models/`: Keras model, scaler and fitted comparison estimators.

Metrics: MSE and MAE (lower is better), R² (closer to 1 is generally better). The scaler is fitted on training data only. A validation split from training data is used for early stopping; the test set is reserved for final evaluation.

No performance values are fabricated in advance. Run the pipeline to generate the measured results on your machine.
