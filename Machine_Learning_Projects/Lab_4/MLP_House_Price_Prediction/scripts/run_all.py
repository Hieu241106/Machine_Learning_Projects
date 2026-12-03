from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from data.scripts.data_preparation import prepare_data
from scripts.eda import run_eda
from scripts.train_evaluate import run_mlp
from scripts.compare_models import run_comparison

def main():
    print("[1/4] Data preparation"); prepare_data()
    print("[2/4] Exploratory data analysis"); run_eda()
    print("[3/4] Train and evaluate MLP"); metrics=run_mlp()
    print("[4/4] Compare regression algorithms"); run_comparison(metrics)
    print("Done. Check outputs/ and model/saved_models/.")

if __name__=="__main__": main()
