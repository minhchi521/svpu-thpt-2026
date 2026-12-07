# -*- coding: utf-8 -*-
"""danh_gia_vong.py — chấm một mô hình trên bộ thế giới đã lưu và so với các mô hình khác.
Dùng: from danh_gia_vong import run, compare
"""
import os, pathlib, pickle, time, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
OUT = pathlib.Path(os.environ.get('PU2026_OUT', '.'))
def run(name, fn, which='dev', force=False):
    f = OUT / f'diem_{which}.csv'; old = pd.read_csv(f) if f.exists() else pd.DataFrame()
    if not force and len(old) and name in set(old.model): return old[old.model == name]
    data = pickle.load(open(OUT / f'worlds_{which}.pkl', 'rb')); rows = []; t = time.time()
    for r in data:
        X, y, pos = r['X'], r['y'], r['pos']; ev = np.setdiff1d(np.arange(len(y)), pos)
        s = fn(X, pos, r['w'])
        rows.append(dict(model=name, sc=r['sc'], w=r['w'], k=r['k'], auc=roc_auc_score(y[ev], s[ev]), ap=average_precision_score(y[ev], s[ev])))
    new = pd.DataFrame(rows); old = old[old.model != name] if len(old) else old
    pd.concat([old, new]).to_csv(f, index=False); print(f'{name}: {time.time()-t:.0f}s'); return new
def compare(name, others, which='dev'):
    d = pd.read_csv(OUT / f'diem_{which}.csv'); A = d[d.model == name].set_index(['sc', 'w', 'k'])
    lines = [f'{name}: AUC {A.auc.mean():.3f}  AP {A.ap.mean():.3f}   theo k AUC {A.groupby(level="k").auc.mean().round(3).to_dict()} AP {A.groupby(level="k").ap.mean().round(3).to_dict()}']
    for o in others:
        B = d[d.model == o].set_index(['sc', 'w', 'k']); j = A.index.intersection(B.index)
        da, dp = A.auc[j] - B.auc[j], A.ap[j] - B.ap[j]
        wa = da.groupby(level=['sc', 'w']).mean(); wp = dp.groupby(level=['sc', 'w']).mean()
        lines.append(f'   vs {o:28s} AUC {da.mean():+.3f} (thắng {int((wa>0).sum())}/{len(wa)} thế giới)   AP {dp.mean():+.3f} (thắng {int((wp>0).sum())}/{len(wp)})')
    print('\n'.join(lines))
