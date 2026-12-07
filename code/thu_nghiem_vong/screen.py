import sys, numpy as np; sys.path.insert(0,'..')
from scalepu_plus import *; from danh_gia_vong import run, compare
import pu_models2026 as M
OTH=['IsolationForest','Elkan-Noto','PU-bagging','V1 ScalePU-AW']
def mk(feat, aw=True, arch='lin', **kw):
    def f(X,p,w):
        Z = {'x':X,'abs':np.abs(X),'both':np.hstack([X,np.abs(X)])}[feat]
        U=np.setdiff1d(np.arange(len(X)),p); uw = aw_weights(isolation_forest(X,w))[U] if aw else None
        return fit_scalepu(Z,p,U,.05,arch=arch,uw=uw,seed=w,**kw)
    return f
for name,f in [('lin x AW',mk('x')),('lin abs AW',mk('abs')),('lin both AW',mk('both')),('lin both noAW',mk('both',aw=False))]:
    run(name,f,force=True); compare(name,OTH)
