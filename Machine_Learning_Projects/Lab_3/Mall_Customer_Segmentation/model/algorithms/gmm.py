import numpy as np
class GaussianMixture:
    """Gaussian Mixture Model fitted by the EM algorithm (full covariance)."""
    def __init__(self,n_components=5,max_iter=200,tol=1e-4,reg_covar=1e-5,random_state=42):
        self.n_components=n_components; self.max_iter=max_iter; self.tol=tol; self.reg_covar=reg_covar; self.random_state=random_state
    def _log_gauss(self,X,mu,cov):
        d=X.shape[1]; sign,ld=np.linalg.slogdet(cov)
        inv=np.linalg.pinv(cov); diff=X-mu
        return -0.5*(d*np.log(2*np.pi)+ld+np.einsum('ij,jk,ik->i',diff,inv,diff))
    def fit(self,X):
        X=np.asarray(X,float); n,d=X.shape; rng=np.random.default_rng(self.random_state)
        self.means_=X[rng.choice(n,self.n_components,replace=False)].copy()
        base=np.cov(X,rowvar=False)+self.reg_covar*np.eye(d)
        self.covariances_=np.array([base.copy() for _ in range(self.n_components)])
        self.weights_=np.ones(self.n_components)/self.n_components; prev=-np.inf
        for it in range(self.max_iter):
            logp=np.column_stack([np.log(self.weights_[k]+1e-15)+self._log_gauss(X,self.means_[k],self.covariances_[k]) for k in range(self.n_components)])
            mx=logp.max(1,keepdims=True); probs=np.exp(logp-mx); resp=probs/probs.sum(1,keepdims=True)
            nk=resp.sum(0)+1e-10; self.weights_=nk/n
            self.means_=(resp.T@X)/nk[:,None]
            for k in range(self.n_components):
                diff=X-self.means_[k]; self.covariances_[k]=(diff.T*resp[:,k])@diff/nk[k]+self.reg_covar*np.eye(d)
            ll=float(np.sum(mx[:,0]+np.log(probs.sum(1))))
            if abs(ll-prev)<self.tol: break
            prev=ll
        self.n_iter_=it+1; self.labels_=self.predict(X); return self
    def predict_proba(self,X):
        X=np.asarray(X,float)
        lp=np.column_stack([np.log(self.weights_[k]+1e-15)+self._log_gauss(X,self.means_[k],self.covariances_[k]) for k in range(self.n_components)])
        lp-=lp.max(1,keepdims=True); p=np.exp(lp); return p/p.sum(1,keepdims=True)
    def predict(self,X): return self.predict_proba(X).argmax(1)
    def fit_predict(self,X): return self.fit(X).labels_
def build_model(n_clusters=5,random_state=42): return GaussianMixture(n_components=n_clusters,random_state=random_state)
