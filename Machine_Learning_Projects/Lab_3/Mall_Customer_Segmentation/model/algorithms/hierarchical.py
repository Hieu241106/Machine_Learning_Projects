import numpy as np
class Agglomerative:
    """Agglomerative hierarchical clustering with average linkage."""
    def __init__(self,n_clusters=5): self.n_clusters=n_clusters
    def fit(self,X):
        X=np.asarray(X,float); n=len(X); D=np.sqrt(np.maximum(((X[:,None,:]-X[None,:,:])**2).sum(2),0))
        clusters=[[i] for i in range(n)]; self.merges=[]
        while len(clusters)>self.n_clusters:
            best=(float('inf'),None,None)
            for a in range(len(clusters)):
                for b in range(a+1,len(clusters)):
                    d=float(D[np.ix_(clusters[a],clusters[b])].mean())
                    if d<best[0]: best=(d,a,b)
            d,a,b=best; left=clusters[a]; right=clusters[b]
            self.merges.append((left.copy(),right.copy(),d))
            clusters[a]=left+right; clusters.pop(b)
        labels=np.empty(n,int)
        for k,c in enumerate(clusters): labels[c]=k
        self.labels_=labels; self.children_clusters_=clusters; return self
    def fit_predict(self,X): return self.fit(X).labels_
def build_model(n_clusters=5): return Agglomerative(n_clusters)
