import numpy as np
class OPTICS:
    """Simplified OPTICS ordering and extraction at a fixed max_eps."""
    def __init__(self,min_samples=5,max_eps=0.8,xi=0.05): self.min_samples=min_samples; self.max_eps=max_eps; self.xi=xi
    def fit_predict(self,X):
        X=np.asarray(X,float); D=np.sqrt(np.maximum(((X[:,None,:]-X[None,:,:])**2).sum(2),0))
        core=np.full(len(X),np.inf)
        for i in range(len(X)):
            ds=np.sort(D[i]); idx=min(self.min_samples-1,len(ds)-1); core[i]=ds[idx]
        reach=np.full(len(X),np.inf); processed=np.zeros(len(X),bool); order=[]
        for start in range(len(X)):
            if processed[start]: continue
            processed[start]=True; order.append(start)
            seeds=[]
            if core[start]<=self.max_eps:
                for j in np.where(D[start]<=self.max_eps)[0]:
                    if not processed[j]:
                        reach[j]=min(reach[j],max(core[start],D[start,j]))
                        seeds.append(j)
            while seeds:
                j=min(seeds,key=lambda v:reach[v]); seeds.remove(j)
                if processed[j]: continue
                processed[j]=True; order.append(j)
                if core[j]<=self.max_eps:
                    for v in np.where(D[j]<=self.max_eps)[0]:
                        if not processed[v]:
                            reach[v]=min(reach[v],max(core[j],D[j,v]))
                            if v not in seeds: seeds.append(v)
        labels=np.full(len(X),-1,int); cid=-1
        for i in order:
            if reach[i]>self.max_eps:
                if core[i]<=self.max_eps: cid+=1; labels[i]=cid
            else: labels[i]=max(cid,0)
        self.ordering_=np.array(order); self.reachability_=reach; self.labels_=labels
        return labels
    def fit(self,X): self.fit_predict(X); return self
def build_model(min_samples=5,max_eps=0.8): return OPTICS(min_samples,max_eps)
