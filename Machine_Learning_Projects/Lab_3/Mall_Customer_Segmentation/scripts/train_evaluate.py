from pathlib import Path
import sys,json
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
import numpy as np,pandas as pd,matplotlib.pyplot as plt
from data.scripts.data_preparation import OUT
from model.algorithms.kmeans import KMeans
from model.algorithms.kmedoids import KMedoids
from model.algorithms.dbscan import DBSCAN
from model.algorithms.hierarchical import Agglomerative
from model.algorithms.optics import OPTICS
from model.algorithms.gmm import GaussianMixture

FEATURES=["Age","Annual Income (k$)","Spending Score (1-100)"]
df=pd.read_csv(OUT); X=df[FEATURES].to_numpy(float)
mu=X.mean(0); sigma=X.std(0); sigma[sigma==0]=1; Z=(X-mu)/sigma
OUTTAB=ROOT/"outputs/tables"; OUTFIG=ROOT/"outputs/figures"; MODEL=ROOT/"model/saved_models"
for p in [OUTTAB,OUTFIG,MODEL]: p.mkdir(parents=True,exist_ok=True)

def pairwise(A):
    return np.sqrt(np.maximum(((A[:,None,:]-A[None,:,:])**2).sum(2),0))
def silhouette(X,labels):
    labels=np.asarray(labels); groups=[np.where(labels==v)[0] for v in np.unique(labels)]
    if len(groups)<2 or len(X)<=len(groups): return np.nan
    D=pairwise(X); scores=np.zeros(len(X))
    for g,ids in enumerate(groups):
        for i in ids:
            a=D[i,ids].sum()/(len(ids)-1) if len(ids)>1 else 0
            b=min(D[i,other].mean() for h,other in enumerate(groups) if h!=g)
            scores[i]=(b-a)/max(a,b) if max(a,b)>0 else 0
    return float(scores.mean())
def db_index(X,labels):
    labs=np.unique(labels); centers=[]; scat=[]
    for l in labs:
        pts=X[labels==l]; c=pts.mean(0); centers.append(c); scat.append(np.linalg.norm(pts-c,axis=1).mean())
    centers=np.array(centers); M=pairwise(centers); R=np.zeros((len(labs),len(labs)))
    for i in range(len(labs)):
        for j in range(len(labs)):
            if i!=j: R[i,j]=(scat[i]+scat[j])/max(M[i,j],1e-12)
    return float(np.mean(R.max(1)))
def ch_index(X,labels):
    labs=np.unique(labels); n=len(X); k=len(labs); overall=X.mean(0)
    if k<2 or n<=k: return np.nan
    between=sum(np.sum(X[labels==l]) * 0 for l in []) # explicit scalar initialized below
    B=0.; W=0.
    for l in labs:
        pts=X[labels==l]; c=pts.mean(0); B+=len(pts)*np.sum((c-overall)**2); W+=np.sum((pts-c)**2)
    return float((B/(k-1))/(W/(n-k))) if W>0 else np.nan
def evaluate(X,labels):
    labels=np.asarray(labels); keep=labels!=-1; y=labels[keep]; xx=X[keep]
    k=len(np.unique(y)); noise=int((~keep).sum())
    if k<2 or len(y)<=k: return k,noise,np.nan,np.nan,np.nan
    return k,noise,silhouette(xx,y),db_index(xx,y),ch_index(xx,y)

# Elbow and silhouette sweep for K-Means
ks=range(2,11); inertias=[]; sils=[]
for k in ks:
    m=KMeans(k,random_state=42,n_init=15).fit(Z); inertias.append(m.inertia_); sils.append(silhouette(Z,m.labels_))
best_k=int(list(ks)[int(np.nanargmax(sils))])
fig,ax=plt.subplots(1,2,figsize=(11,4))
ax[0].plot(list(ks),inertias,'o-'); ax[0].set(title="Elbow method",xlabel="k",ylabel="Inertia")
ax[1].plot(list(ks),sils,'o-'); ax[1].axvline(best_k,ls='--'); ax[1].set(title="Silhouette by k",xlabel="k",ylabel="Score")
fig.tight_layout(); fig.savefig(OUTFIG/"k_selection.png",dpi=160); plt.close(fig)

models={
 "KMeans":KMeans(best_k,random_state=42,n_init=20),
 "KMedoids":KMedoids(best_k,random_state=42),
 "Hierarchical":Agglomerative(best_k),
 "DBSCAN":DBSCAN(eps=0.55,min_samples=5),
 "OPTICS":OPTICS(min_samples=5,max_eps=0.8),
 "GMM":GaussianMixture(best_k,random_state=42)
}
labels_by={}; metrics=[]
for name,model in models.items():
    labels=model.fit_predict(Z); labels=np.asarray(labels); labels_by[name]=labels
    k,noise,si,db,ch=evaluate(Z,labels)
    metrics.append({"Algorithm":name,"Clusters_excluding_noise":k,"Noise_points":noise,
                    "Silhouette":si,"Davies_Bouldin":db,"Calinski_Harabasz":ch})
    pd.DataFrame({"CustomerID":df.CustomerID,"Cluster":labels}).to_csv(OUTTAB/f"{name.lower()}_assignments.csv",index=False)
metric_df=pd.DataFrame(metrics); metric_df.to_csv(OUTTAB/"algorithm_comparison.csv",index=False)

# Main interpretation model: selected K-Means
main=KMeans(best_k,random_state=42,n_init=30).fit(Z); labels=main.labels_; df["Cluster"]=labels
profile=df.groupby("Cluster")[FEATURES].mean().round(2); profile["Customer_Count"]=df.groupby("Cluster").size()
profile.to_csv(OUTTAB/"cluster_profiles.csv"); df.to_csv(OUTTAB/"customer_segments.csv",index=False)

# PCA projection via NumPy SVD
centered=Z-Z.mean(0); U,S,Vt=np.linalg.svd(centered,full_matrices=False); P=centered@Vt[:2].T
var=(S**2)/(S**2).sum()
fig,ax=plt.subplots(1,2,figsize=(12,5))
sc=ax[0].scatter(df["Annual Income (k$)"],df["Spending Score (1-100)"],c=labels,cmap="tab10",s=55)
ax[0].set_title(f"K-Means customer segments (k={best_k})"); ax[0].set_xlabel("Annual Income (k$)"); ax[0].set_ylabel("Spending Score")
ax[1].scatter(P[:,0],P[:,1],c=labels,cmap="tab10",s=55); ax[1].set_title("PCA projection (NumPy SVD)"); ax[1].set_xlabel("PC1"); ax[1].set_ylabel("PC2")
fig.colorbar(sc,ax=ax[0],label="Cluster"); fig.tight_layout(); fig.savefig(OUTFIG/"kmeans_segments.png",dpi=170); plt.close(fig)

# Dendrogram-style merge plot from our own average-linkage merges
hc=models["Hierarchical"]
fig,ax=plt.subplots(figsize=(12,5))
merge_dist=[m[2] for m in hc.merges]
ax.plot(range(1,len(merge_dist)+1),merge_dist,marker='o',ms=3)
ax.set_title("Hierarchical clustering merge distances (average linkage)")
ax.set_xlabel("Merge step"); ax.set_ylabel("Merge distance")
fig.tight_layout(); fig.savefig(OUTFIG/"dendrogram.png",dpi=170); plt.close(fig)

# Save the K-Means model parameters and scaling constants in a portable NumPy archive.
np.savez(MODEL/"kmeans_customer_segmentation.npz",centers=main.cluster_centers_,mean=mu,scale=sigma,
         features=np.array(FEATURES),k=np.array([best_k]))
summary={"rows":len(df),"features":FEATURES,"selected_k":best_k,"best_k_silhouette":float(max(sils)),
         "pca_explained_variance_ratio":var[:2].tolist(),"main_model":"NumPy KMeans",
         "metrics":metrics,"libraries":["numpy","pandas","matplotlib","Pillow"]}
(MODEL/"run_summary.json").write_text(json.dumps(summary,indent=2))
print("Selected k:",best_k); print(metric_df.to_string(index=False))
print("Saved segments, profiles, plots and NumPy model parameters.")
