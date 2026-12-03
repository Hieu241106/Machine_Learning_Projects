from pathlib import Path
import pickle
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
MODEL_PATH = ROOT / 'model' / 'saved_models' / 'sales_models.pkl'


def main():
    if not MODEL_PATH.exists():
        raise FileNotFoundError('Run scripts/training.py first')
    with open(MODEL_PATH,'rb') as f:
        bundle = pickle.load(f)
    model_name = bundle['best_model']
    model = bundle['models'][model_name]
    features = bundle['features']
    print(f'Model: {model_name}')
    print('Enter feature values in this order: ' + ', '.join(features))
    values = [float(x.strip()) for x in input().split(',')]
    if len(values) != len(features):
        raise ValueError(f'Expected {len(features)} values')
    X = (np.array(values,dtype=float).reshape(1,-1)-bundle['mean'])/bundle['scale']
    prediction = max(0.0,float(model.predict(X)[0]))
    print(f'Predicted daily sales: {prediction:.2f}')

if __name__ == '__main__':
    main()
