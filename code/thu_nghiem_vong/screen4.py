import sys, numpy as np; sys.path.insert(0,'..')
from scalepu_plus import *; from danh_gia_vong import run, compare
OTH=['IsolationForest','PU-bagging','lin init proto l2=1']
def proto(aw=True):
    def f(X,p,w):
        U=np.setdiff1d(np.arange(len(X)),p); uw=aw_weights(isolation_forest(X,w))[U] if aw else None
        return X@proto_dir(X,p,U,uw)
    return f
def V(l2, aw=True, wd=1e-3, lam=0.5, gam=0.1):
    def f(X,p,w):
        U=np.setdiff1d(np.arange(len(X)),p); uw=aw_weights(isolation_forest(X,w))[U] if aw else None
        return fit_scalepu(X,p,U,.05,arch='lin',uw=uw,seed=w,init=proto_dir(X,p,U,uw),l2_to_init=l2,wd=wd,lam=lam,gam=gam)
    return f
for name,f in [('chi nguyen mau (AW)',proto(True)),('chi nguyen mau (khong AW)',proto(False)),
               ('lin proto l2=1 khong AW',V(1.0,aw=False)),('lin proto l2=1 khong var/geo',V(1.0,lam=0,gam=0))]:
    run(name,f,force=True); compare(name,OTH)
