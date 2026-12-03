from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
import pandas as pd, matplotlib.pyplot as plt, numpy as np
from data.scripts.data_preparation import OUT
OUTDIR=ROOT/"outputs/figures"; OUTDIR.mkdir(parents=True,exist_ok=True)
df=pd.read_csv(OUT); num=["Age","Annual Income (k$)","Spending Score (1-100)"]
(ROOT/"outputs/tables/eda_summary.txt").write_text("Rows: %d\n\nMissing values:\n%s\n\nDescriptive statistics:\n%s\n\nDuplicate rows: %d\n"%(len(df),df.isna().sum().to_string(),df[num].describe().to_string(),df.duplicated().sum()))
fig,ax=plt.subplots(1,3,figsize=(15,4))
for a,c in zip(ax,num): a.hist(df[c],bins=15,edgecolor="black"); a.set_title(c); a.set_xlabel(c); a.set_ylabel("Count")
fig.tight_layout(); fig.savefig(OUTDIR/"feature_distributions.png",dpi=160); plt.close(fig)
fig,ax=plt.subplots(1,3,figsize=(15,4))
for a,c in zip(ax,num):
    groups=[df.loc[df.Gender==g,c].values for g in sorted(df.Gender.unique())]
    a.boxplot(groups,tick_labels=sorted(df.Gender.unique())); a.set_title(c+" by Gender"); a.set_xlabel("Gender")
fig.tight_layout(); fig.savefig(OUTDIR/"feature_boxplots.png",dpi=160); plt.close(fig)
fig,ax=plt.subplots(figsize=(6,5)); corr=df[num].corr().values; im=ax.imshow(corr,vmin=-1,vmax=1,cmap="coolwarm"); ax.set_xticks(range(3),num,rotation=25,ha="right"); ax.set_yticks(range(3),num)
for i in range(3):
    for j in range(3): ax.text(j,i,f"{corr[i,j]:.2f}",ha="center",va="center")
fig.colorbar(im,ax=ax); fig.tight_layout(); fig.savefig(OUTDIR/"correlation_heatmap.png",dpi=160); plt.close(fig)
print("EDA outputs created")
