from pathlib import Path
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
CSV_PATH = ROOT / "data/raw_data/BostonHousing.csv"
PROCESSED = ROOT / "data/processed"
SAVED = ROOT / "model/saved_models"
TARGET = "medv"

def prepare_data(test_size=0.2, random_state=42):
    PROCESSED.mkdir(parents=True, exist_ok=True)
    SAVED.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(CSV_PATH)
    if TARGET not in df.columns:
        raise ValueError(f"Missing target column: {TARGET}")
    df = df.dropna().reset_index(drop=True)
    X, y = df.drop(columns=[TARGET]), df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    train = pd.DataFrame(X_train_scaled, columns=X.columns)
    train[TARGET] = y_train.to_numpy()
    test = pd.DataFrame(X_test_scaled, columns=X.columns)
    test[TARGET] = y_test.to_numpy()
    train.to_csv(PROCESSED / "train_scaled.csv", index=False)
    test.to_csv(PROCESSED / "test_scaled.csv", index=False)
    df.to_csv(PROCESSED / "dataset_clean.csv", index=False)
    joblib.dump(scaler, SAVED / "standard_scaler.joblib")
    return X_train_scaled, X_test_scaled, y_train.to_numpy(), y_test.to_numpy(), list(X.columns), df

if __name__ == "__main__":
    a,b,c,d,features,data = prepare_data()
    print(f"Rows={len(data)}, features={len(features)}, train={len(c)}, test={len(d)}")
