# Project Overview

## Objective
Predict median house value (`medv`) with a Multilayer Perceptron regression model and compare it with three regression algorithms.

## Dataset
Boston Housing CSV: 506 rows, 13 input features (`crim`, `zn`, `indus`, `chas`, `nox`, `rm`, `age`, `dis`, `rad`, `tax`, `ptratio`, `b`, `lstat`) and target `medv`.

## Workflow
1. Load CSV and inspect missing values.
2. Separate features and target.
3. Split into 80% training and 20% testing.
4. Fit StandardScaler on training data only; transform train and test.
5. Build MLP: Dense(32, ReLU) -> Dense(16, ReLU) -> Dense(1, linear).
6. Compile with Adam and MSE; monitor MSE and MAE.
7. Train with validation split and early stopping.
8. Evaluate on held-out test set.
9. Compare with Linear Regression, Decision Tree Regression and Random Forest Regression.
10. Save metrics, predictions, plots and trained models.
