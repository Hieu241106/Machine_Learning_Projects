import numpy as np
class KMeans:
    """Lloyd K-Means implemented with NumPy only."""
    def __init__(self,n_clusters=5,max_iter=300,tol=1e-5,random_state=42,n_init=10):
        self.n_clusters=n_clusters; self.max_iter=max_iter; self.tol=tol
        self.random_state=random_state; self.n_init=n_init
    def fit(self,X):
        X=np.asarray(X,dtype=float); rng=np.random.default_rng(self.random_state)
        best=None
        for _ in range(self.n_init):
            centers=X[rng.choice(len(X),self.n_clusters,replace=False)].copy()
            for it in range(self.max_iter):
                labels=((X[:,None,:]-centers[None,:,:])**2).sum(2).argmin(1)
                new=centers.copy()
                for j in range(self.n_clusters):
                    if np.any(labels==j): new[j]=X[labels==j].mean(0)
                    else: new[j]=X[rng.integers(len(X))]
                shift=np.linalg.norm(new-centers); centers=new
                if shift<self.tol: break
            inertia=float(((X-centers[labels])**2).sum())
            if best is None or inertia<best[0]: best=(inertia,centers.copy(),labels.copy(),it+1)
        self.inertia_,self.cluster_centers_,self.labels_,self.n_iter_=best
        return self
    def fit_predict(self,X): return self.fit(X).labels_
    def predict(self,X):
        X=np.asarray(X,float)
        return ((X[:,None,:]-self.cluster_centers_[None,:,:])**2).sum(2).argmin(1)
def build_model(n_clusters=5,random_state=42): return KMeans(n_clusters=n_clusters,random_state=random_state)
