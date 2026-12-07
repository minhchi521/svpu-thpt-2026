import sys, numpy as np; sys.path.insert(0,'..')
from scalepu_plus import *; from danh_gia_vong import run, compare
OTH=['IsolationForest','Elkan-Noto','PU-bagging','lin x AW']
def V(wd=1e-3, init=False, l2=0.0, bag=0, X_=None):
    def f(X,p,w):
        n=len(X); U=np.setdiff1d(np.arange(n),p); ifs=isolation_forest(X,w); uw=aw_weights(ifs)
        if not bag:
            i0 = proto_dir(X,p,U,uw[U]) if init else None
            return fit_scalepu(X,p,U,.05,arch='lin',uw=uw[U],seed=w,wd=wd,init=i0,l2_to_init=l2)
        r=np.random.default_rng(w); acc=np.zeros(n)
        for b in range(bag):
            Ub=r.choice(U,len(U)//2,replace=False); pb=r.choice(p,len(p),replace=True)
            i0 = proto_dir(X,pb,Ub,uw[Ub]) if init else None
            acc+=rankdata(fit_scalepu(X,pb,Ub,.05,arch='lin',uw=uw[Ub],seed=1000*w+b,wd=wd,init=i0,l2_to_init=l2,epochs=30))
        return acc
    return f
from scipy.stats import rankdata
for name,f in [('lin wd1e-2',V(1e-2)),('lin wd1e-1',V(1e-1)),('lin init proto',V(init=True)),('lin init proto l2=0.1',V(init=True,l2=0.1)),
               ('lin init proto l2=1',V(init=True,l2=1.0))]:
    run(name,f,force=True); compare(name,OTH)
