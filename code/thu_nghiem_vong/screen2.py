import sys, numpy as np; sys.path.insert(0,'..')
from scalepu_plus import *; from danh_gia_vong import run, compare
OTH=['IsolationForest','Elkan-Noto','PU-bagging','lin x AW']
def base(X,p,w,**kw):
    U=np.setdiff1d(np.arange(len(X)),p); ifs=isolation_forest(X,w); return fit_scalepu(X,p,U,.05,arch='lin',uw=aw_weights(ifs)[U],seed=w,**kw), ifs, U
def ep(e,lr):
    return lambda X,p,w: base(X,p,w,epochs=e,lr=lr)[0]
def pseudo(m_frac=0.25, rounds=1, wpl=0.5):
    def f(X,p,w):
        s,ifs,U=base(X,p,w); n=len(X)
        for r in range(rounds):
            m=int(m_frac*0.05*n); top=U[np.argsort(-s[U])[:m]]          # m ứng viên đáng tin nhất trong không nhãn
            P2=np.r_[p,top]; pw=np.r_[np.ones(len(p)),np.full(m,wpl)]; U2=np.setdiff1d(np.arange(n),P2)
            s=fit_scalepu(X,P2,U2,.05,arch='lin',uw=aw_weights(ifs)[U2],pw=pw,seed=w)
        return s
    return f
def fuse(a):
    return lambda X,p,w: (lambda s,ifs,U: rankdata(s)/len(s)+a*rankdata(ifs)/len(s))(*base(X,p,w))
from scipy.stats import rankdata
for name,f in [('lin ep10 lr1e-2',ep(10,1e-2)),('lin ep100 lr1e-2',ep(100,1e-2)),('lin ep30 lr1e-1',ep(30,1e-1)),
               ('lin +pseudo25%',pseudo(0.25)),('lin +pseudo50%',pseudo(0.5)),('lin +fuseIF0.5',fuse(0.5)),('lin +fuseIF1',fuse(1.0))]:
    run(name,f,force=True); compare(name,OTH)
