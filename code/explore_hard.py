import os, sys, time, numpy as np, pandas as pd, pathlib
from sklearn.metrics import roc_auc_score, average_precision_score
from fraud_sim import World
import pu_models2026 as M
OUT=pathlib.Path(os.environ.get('PU2026_OUT','/home/claude/work/bench')); OUT.mkdir(parents=True,exist_ok=True); fo=OUT/'kham_pha_kho.csv'
SC={'H1_kho(f0.5%,D<=2)':(0.005,2.0),'H2_rat_kho(f0.3%,D<=1.5)':(0.003,1.5)}; KS=[3,10]; R=4; PI=0.05
W=World(); rows=pd.read_csv(fo).to_dict('records') if fo.exists() else []; done={(r['scenario'],r['world']) for r in rows}; t0=time.time(); B=float(sys.argv[1])
for sc,(f,dm) in SC.items():
    for r in range(R):
        if (sc,r) in done: continue
        if time.time()-t0>B: print('tiep tuc'); sys.exit(0)
        rng=np.random.default_rng([11,r]); X,y,_=W.sample(PI,f,dm,rng)
        for k in KS:
            pos=rng.choice(np.where(y==1)[0],k,replace=False); ev=np.setdiff1d(np.arange(len(y)),pos)
            ms={'IsolationForest':lambda:M.isolation_forest(X,r),'PU-bagging':lambda:M.pu_bagging(X,pos,seed=r),'Elkan-Noto':lambda:M.elkan_noto(X,pos,r),
                'ScalePU (goc)':lambda:M.scalepu(X,pos,PI,r),'ScalePU 30ep':lambda:M.scalepu(X,pos,PI,r,epochs=30),
                'ScalePU-AW (mo rong)':lambda:M.scalepu_aw(X,pos,PI,r),'ScalePU-AW+|x|+30ep (mo rong)':lambda:M.scalepu_aw(X,pos,PI,r,absx=True,epochs=30)}
            for n,fn in ms.items():
                s=fn(); rows.append(dict(scenario=sc,world=r,k=k,model=n,auc=roc_auc_score(y[ev],s[ev]),ap=average_precision_score(y[ev],s[ev])))
        pd.DataFrame(rows).to_csv(fo,index=False); print(sc,r,f'{time.time()-t0:.0f}s',flush=True)
print('XONG')
