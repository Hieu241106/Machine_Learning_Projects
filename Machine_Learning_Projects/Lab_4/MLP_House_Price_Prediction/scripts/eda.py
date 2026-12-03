from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/raw_data/BostonHousing.csv"
FIG = ROOT / "outputs/figures"
TAB = ROOT / "outputs/tables"

def run_eda():
    FIG.mkdir(parents=True, exist_ok=True); TAB.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATA)
    df.describe().T.to_csv(TAB / "eda_summary.csv")
    (TAB / "dataset_info.txt").write_text(
        f"Rows: {len(df)}\\nColumns: {len(df.columns)}\\nMissing values: {int(df.isna().sum().sum())}\\nTarget: medv\\n",
        encoding="utf-8")
    df.hist(figsize=(14,10), bins=20, edgecolor="black")
    plt.tight_layout(); plt.savefig(FIG / "feature_distributions.png", dpi=150); plt.close()
    plt.figure(figsize=(12,9))
    sns.heatmap(df.corr(numeric_only=True), cmap="coolwarm", center=0)
    plt.title("Boston Housing Feature Correlation"); plt.tight_layout()
    plt.savefig(FIG / "correlation_heatmap.png", dpi=150); plt.close()
    plt.figure(figsize=(7,5)); sns.histplot(df["medv"], kde=True)
    plt.title("Distribution of Median House Values"); plt.xlabel("medv (thousands of USD)")
    plt.tight_layout(); plt.savefig(FIG / "target_distribution.png", dpi=150); plt.close()
    print("EDA completed.")

if __name__ == "__main__": run_eda()
