import sys, numpy as np; sys.path.insert(0,'..')
from scalepu_plus import *; from danh_gia_vong import run, compare
from scipy.stats import rankdata
OTH=['IsolationForest','PU-bagging','chi nguyen mau (AW)']
def prep(X,p,w):
    U=np.setdiff1d(np.arange(len(X)),p); ifs=isolation_forest(X,w); uw=aw_weights(ifs); return U,ifs,uw
def iter_proto(m_frac, rounds=2, wpl=0.5):
    def f(X,p,w):
        n=len(X); U,ifs,uw=prep(X,p,w); s=X@proto_dir(X,p,U,uw[U])
        for r in range(rounds):
            m=int(m_frac*0.05*n); top=U[np.argsort(-s[U])[:m]]
            muP=(X[p].sum(0)+wpl*X[top].sum(0))/(len(p)+wpl*m); U2=np.setdiff1d(U,top)
            muU=(uw[U2,None]*X[U2]).sum(0)/uw[U2].sum(); v=muP-muU; s=X@(v/np.linalg.norm(v))
        return s
    return f
def fisher(shrink):
    def f(X,p,w):
        U,ifs,uw=prep(X,p,w); v=proto_dir(X,p,U,uw[U]); S=np.cov(X[U].T,aweights=uw[U]); d=X.shape[1]
        S=(1-shrink)*S+shrink*np.trace(S)/d*np.eye(d); return X@np.linalg.solve(S,v)
    return f
def proto_train_pseudo(m_frac, l2):
    def f(X,p,w):
        n=len(X); U,ifs,uw=prep(X,p,w); s=X@proto_dir(X,p,U,uw[U]); m=int(m_frac*0.05*n)
        top=U[np.argsort(-s[U])[:m]]; P2=np.r_[p,top]; pw=np.r_[np.ones(len(p)),np.full(m,0.5)]; U2=np.setdiff1d(np.arange(n),P2)
        return fit_scalepu(X,P2,U2,.05,arch='lin',uw=uw[U2],pw=pw,seed=w,init=proto_dir(X,P2,U2,uw[U2]),l2_to_init=l2)
    return f
def fuse(a):
    def f(X,p,w):
        U,ifs,uw=prep(X,p,w); s=X@proto_dir(X,p,U,uw[U]); return rankdata(s)+a*rankdata(ifs)
    return f
for name,f in [('nguyen mau lap 25%',iter_proto(0.25)),('nguyen mau lap 50%',iter_proto(0.5)),
               ('fisher co rut 0.5',fisher(0.5)),('fisher co rut 0.9',fisher(0.9)),
               ('nguyen mau+pseudo25%+ScalePU l2=0.01',proto_train_pseudo(0.25,0.01)),('nguyen mau+pseudo25%+ScalePU l2=0.1',proto_train_pseudo(0.25,0.1)),
               ('nguyen mau + IF 0.2',fuse(0.2))]:
    run(name,f,force=True); compare(name,OTH)
