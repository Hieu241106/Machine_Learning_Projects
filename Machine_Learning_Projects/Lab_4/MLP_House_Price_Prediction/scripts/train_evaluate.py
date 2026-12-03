from pathlib import Path
import logging
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from data.scripts.data_preparation import prepare_data
from model.algorithms.mlp import build_mlp, train_mlp

ROOT = Path(__file__).resolve().parents[1]
FIG, TAB, LOG, SAVED = [ROOT / p for p in
    ("outputs/figures", "outputs/tables", "outputs/logs", "model/saved_models")]

def run_mlp():
    for p in (FIG,TAB,LOG,SAVED): p.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(filename=LOG/"mlp_training.log", level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s", force=True)
    Xtr,Xte,ytr,yte,features,_ = prepare_data()
    model = build_mlp(Xtr.shape[1])
    history = train_mlp(model, Xtr, ytr)
    ypred = model.predict(Xte, verbose=0).reshape(-1)
    metrics = {"Model":"MLP Regression", "MSE":float(mean_squared_error(yte,ypred)),
               "MAE":float(mean_absolute_error(yte,ypred)), "R2":float(r2_score(yte,ypred))}
    model.save(SAVED/"mlp_house_price.keras")
    pd.DataFrame(history.history).to_csv(LOG/"mlp_training_history.csv", index=False)
    pd.DataFrame({"actual":yte,"predicted":ypred}).to_csv(TAB/"mlp_predictions.csv",index=False)
    pd.DataFrame([metrics]).to_csv(TAB/"mlp_metrics.csv",index=False)
    plt.figure(figsize=(7,5))
    plt.plot(history.history["loss"],label="Training loss")
    plt.plot(history.history["val_loss"],label="Validation loss")
    plt.xlabel("Epoch"); plt.ylabel("MSE"); plt.title("MLP Training and Validation Loss")
    plt.legend(); plt.tight_layout(); plt.savefig(FIG/"mlp_training_loss.png",dpi=150); plt.close()
    plt.figure(figsize=(7,5)); plt.scatter(yte,ypred,alpha=.75)
    lim=[min(float(np.min(yte)),float(np.min(ypred))),max(float(np.max(yte)),float(np.max(ypred)))]
    plt.plot(lim,lim,"r--",label="Ideal prediction")
    plt.xlabel("Actual"); plt.ylabel("Predicted"); plt.title("MLP Actual vs Predicted")
    plt.legend(); plt.tight_layout(); plt.savefig(FIG/"mlp_actual_vs_predicted.png",dpi=150); plt.close()
    logging.info("Test metrics: %s",metrics)
    print("MLP metrics:",metrics)
    return metrics

if __name__ == "__main__": run_mlp()
