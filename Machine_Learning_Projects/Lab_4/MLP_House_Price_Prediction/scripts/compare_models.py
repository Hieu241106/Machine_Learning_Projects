from pathlib import Path
import logging
import joblib
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from data.scripts.data_preparation import prepare_data
from model.algorithms.linear_regression import build_model as linear
from model.algorithms.decision_tree import build_model as tree
from model.algorithms.random_forest import build_model as forest

ROOT=Path(__file__).resolve().parents[1]
TAB,FIG,SAVED,LOG=[ROOT/p for p in ("outputs/tables","outputs/figures","model/saved_models","outputs/logs")]

def run_comparison(mlp_metrics=None):
    for p in (TAB,FIG,SAVED,LOG): p.mkdir(parents=True,exist_ok=True)
    Xtr,Xte,ytr,yte,features,_=prepare_data()
    estimators={"Linear Regression":linear(),"Decision Tree Regression":tree(),
                "Random Forest Regression":forest()}
    rows=[]; preds={}
    for name,est in estimators.items():
        est.fit(Xtr,ytr); pred=est.predict(Xte); preds[name]=pred
        rows.append({"Model":name,"MSE":mean_squared_error(yte,pred),
                     "MAE":mean_absolute_error(yte,pred),"R2":r2_score(yte,pred)})
        joblib.dump(est,SAVED/(name.lower().replace(" ","_")+".joblib"))
    if mlp_metrics:
        rows.append(mlp_metrics)
    result=pd.DataFrame(rows).sort_values("MSE")
    result.to_csv(TAB/"model_comparison.csv",index=False)
    pd.DataFrame({"actual":yte,**preds}).to_csv(TAB/"comparison_predictions.csv",index=False)
    ax=result.set_index("Model")[["MSE","MAE"]].plot(kind="bar",figsize=(10,6),rot=15)
    ax.set_title("Regression Models: MSE and MAE"); ax.set_ylabel("Error (lower is better)")
    plt.tight_layout(); plt.savefig(FIG/"model_error_comparison.png",dpi=150); plt.close()
    ax=result.set_index("Model")["R2"].plot(kind="bar",figsize=(9,5),rot=15)
    ax.set_title("Regression Models: R-squared"); ax.set_ylabel("R² (higher is better)")
    plt.tight_layout(); plt.savefig(FIG/"model_r2_comparison.png",dpi=150); plt.close()
    logging.basicConfig(filename=LOG/"model_comparison.log",level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",force=True)
    logging.info("\\n%s",result.to_string(index=False))
    print(result.to_string(index=False))
    return result

if __name__ == "__main__": run_comparison()
