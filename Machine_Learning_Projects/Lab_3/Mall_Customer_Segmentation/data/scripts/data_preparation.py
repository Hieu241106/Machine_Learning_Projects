from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[2]
SRC=ROOT/"data/raw_data/Mall_Customers.csv"
OUT=ROOT/"data/processed/customers_clean.csv"
def main():
    df=pd.read_csv(SRC)
    df.columns=[c.strip() for c in df.columns]
    df=df.drop_duplicates(subset="CustomerID").copy()
    num=["Age","Annual Income (k$)","Spending Score (1-100)"]
    for c in num: df[c]=pd.to_numeric(df[c],errors="coerce")
    df["Gender"]=df["Gender"].astype("string").str.strip().str.title()
    df=df.dropna(subset=num+["Gender"])
    df.to_csv(OUT,index=False)
    print(f"Prepared {len(df)} customers -> {OUT}")
if __name__=="__main__": main()
