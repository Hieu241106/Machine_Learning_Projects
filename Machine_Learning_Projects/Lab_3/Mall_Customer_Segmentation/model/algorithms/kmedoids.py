import numpy as np
class KMedoids:
    """PAM-style K-Medoids using pairwise Euclidean distances."""
    def __init__(self,n_clusters=5,max_iter=100,random_state=42):
        self.n_clusters=n_clusters; self.max_iter=max_iter; self.random_state=random_state
    def fit(self,X):
        X=np.asarray(X,float); D=np.sqrt(np.maximum(((X[:,None,:]-X[None,:,:])**2).sum(2),0))
        rng=np.random.default_rng(self.random_state); med=rng.choice(len(X),self.n_clusters,replace=False)
        for _ in range(self.max_iter):
            labels=D[:,med].argmin(1); changed=False
            for j in range(self.n_clusters):
                members=np.where(labels==j)[0]
                if len(members)==0: continue
                costs=D[np.ix_(members,members)].sum(1); candidate=members[costs.argmin()]
                if candidate!=med[j]: med[j]=candidate; changed=True
            if not changed: break
        self.medoid_indices_=med; self.cluster_centers_=X[med]; self.labels_=D[:,med].argmin(1)
        self.inertia_=float(D[np.arange(len(X)),med[self.labels_]].sum())
        return self
    def fit_predict(self,X): return self.fit(X).labels_
def build_model(n_clusters=5,random_state=42): return KMedoids(n_clusters,random_state=random_state)
