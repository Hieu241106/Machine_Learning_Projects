import numpy as np
class DBSCAN:
    """DBSCAN with Euclidean neighborhoods; noise label is -1."""
    def __init__(self,eps=0.55,min_samples=5): self.eps=eps; self.min_samples=min_samples
    def fit_predict(self,X):
        X=np.asarray(X,float); D=np.sqrt(np.maximum(((X[:,None,:]-X[None,:,:])**2).sum(2),0))
        neighbors=[np.where(row<=self.eps)[0] for row in D]
        labels=np.full(len(X),-99,int); cid=0
        for i in range(len(X)):
            if labels[i]!=-99: continue
            if len(neighbors[i])<self.min_samples: labels[i]=-1; continue
            labels[i]=cid; seeds=list(neighbors[i]); seen=set(seeds)
            q=0
            while q<len(seeds):
                j=seeds[q]; q+=1
                if labels[j]==-1: labels[j]=cid
                if labels[j]!=-99: continue
                labels[j]=cid
                if len(neighbors[j])>=self.min_samples:
                    for v in neighbors[j]:
                        if v not in seen: seeds.append(v); seen.add(v)
            cid+=1
        self.labels_=labels; return labels
    def fit(self,X): self.fit_predict(X); return self
def build_model(eps=0.55,min_samples=5): return DBSCAN(eps,min_samples)
