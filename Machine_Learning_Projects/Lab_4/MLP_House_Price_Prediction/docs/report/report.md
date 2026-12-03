# Report – MLP Regression for House Price Prediction

## 1. Introduction
This project uses a Multilayer Perceptron regression model to estimate median house value in the Boston Housing teaching dataset. Three other regression models are used for comparison.

## 2. Dataset
The supplied CSV has 506 observations, 13 input features and target `medv`. The target is expressed in thousands of dollars in the original dataset. This is a historical teaching dataset, not a current real-estate valuation source.

## 3. Method
The data are split into 80% training and 20% testing. StandardScaler is fitted on training features only. The MLP contains two hidden Dense layers (32 and 16 neurons, ReLU) and a linear output layer. It uses Adam and mean squared error. MSE and MAE are monitored during training, with early stopping based on validation loss.

Linear Regression, Decision Tree Regression and Random Forest Regression are trained using the same data split.

## 4. Evaluation
MSE and MAE measure prediction error (lower is better). R² measures explained variance (higher is generally better). Run the pipeline to populate `outputs/tables/model_comparison.csv` and the comparison figures.

## 5. Results
No metric values are pre-filled or fabricated. Insert the actual values generated on your machine after running `python scripts/run_all.py`.

## 6. Conclusion
Use the generated test metrics and plots to identify which model performed best on this split and discuss the trade-offs between the neural network and classical regression methods.
