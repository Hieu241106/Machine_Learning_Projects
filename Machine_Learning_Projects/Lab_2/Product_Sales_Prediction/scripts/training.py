from pathlib import Path
import json
import pickle
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from model.algorithms import LinearRegression, RidgeRegression, DecisionTreeRegressor, RandomForestRegressor, GradientBoostingRegressor

DATA = ROOT / 'data' / 'data_annotation' / 'model_data.csv'
MODEL_DIR = ROOT / 'model' / 'saved_models'
REPORT_DIR = ROOT / 'docs' / 'report'
FEATURES = ['ProductCode','CountryCode','UnitPrice','Year','Month','Day','DayOfWeek','Hour','IsWeekend','Quarter','SalesLag1','SalesLag2','SalesRolling3']


def metrics(y, pred):
    error = y - pred
    mse = float(np.mean(error ** 2))
    mae = float(np.mean(np.abs(error)))
    rmse = float(np.sqrt(mse))
    denominator = float(np.sum((y - np.mean(y)) ** 2))
    r2 = float(1 - np.sum(error ** 2) / denominator) if denominator > 0 else 0.0
    return {'MSE':mse,'MAE':mae,'RMSE':rmse,'R2':r2}


def main():
    df = pd.read_csv(DATA, parse_dates=['Date']).sort_values('Date')
    cutoff = df['Date'].quantile(.8)
    train = df[df.Date <= cutoff].copy()
    test = df[df.Date > cutoff].copy()
    rng = np.random.default_rng(42)
    if len(train) > 22000:
        train = train.iloc[np.sort(rng.choice(len(train), 22000, replace=False))]
    if len(test) > 9000:
        test = test.iloc[np.sort(rng.choice(len(test), 9000, replace=False))]
    X_train_raw = train[FEATURES].to_numpy(dtype=float)
    X_test_raw = test[FEATURES].to_numpy(dtype=float)
    y_train = train['Sales'].to_numpy(dtype=float)
    y_test = test['Sales'].to_numpy(dtype=float)
    mean = X_train_raw.mean(axis=0)
    scale = X_train_raw.std(axis=0)
    scale[scale == 0] = 1
    X_train = np.nan_to_num((X_train_raw - mean) / scale, nan=0, posinf=0, neginf=0)
    X_test = np.nan_to_num((X_test_raw - mean) / scale, nan=0, posinf=0, neginf=0)
    models = {
        'Linear Regression': LinearRegression(),
        'Ridge Regression': RidgeRegression(alpha=10.0),
        'Decision Tree': DecisionTreeRegressor(max_depth=8,min_samples_split=45,min_samples_leaf=18,random_state=42),
        'Random Forest': RandomForestRegressor(n_estimators=12,max_depth=8,min_samples_split=50,min_samples_leaf=20,random_state=42),
        'Gradient Boosting': GradientBoostingRegressor(n_estimators=18,learning_rate=.07,max_depth=2,random_state=42)
    }
    results = {}
    fitted = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        train_metrics = metrics(y_train, model.predict(X_train))
        test_pred = model.predict(X_test)
        results[name] = {'train':train_metrics,'test':metrics(y_test,test_pred)}
        fitted[name] = model
        print(name, results[name]['test'])
    best_name = min(results, key=lambda name: results[name]['test']['RMSE'])
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    with open(MODEL_DIR / 'sales_models.pkl','wb') as f:
        pickle.dump({'models':fitted,'best_model':best_name,'features':FEATURES,'mean':mean,'scale':scale,'cutoff':str(cutoff)},f)
    (MODEL_DIR / 'metrics.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
    test_view = test[['Date','StockCode','Country','Sales']].copy()
    test_view['PredictedSales'] = fitted[best_name].predict(X_test)
    test_view.to_csv(MODEL_DIR / 'test_predictions.csv',index=False)
    pd.DataFrame([{'Model':name,**values['train'],**{'Test_'+k:v for k,v in values['test'].items()}} for name,values in results.items()]).to_csv(REPORT_DIR / 'model_comparison.csv',index=False)
    print(f'Best model: {best_name}')

if __name__ == '__main__':
    main()
