# -*- coding: utf-8 -*-
"""bench_fraud.py — So sánh mô hình PU khi ÍT NHÃN trên dữ liệu 'bình thường' + 'gian lận mô phỏng có nhãn thật'.
Mỗi 'thế giới': ~3.672 đơn vị (loại các tỉnh–năm bị cờ thiếu dữ liệu), π = 5% là gian lận. Chọn ngẫu nhiên k ca gian lận làm nhãn dương;
phần còn lại là không nhãn. Đo trên tập không nhãn (nhãn thật): ROC-AUC, AP, Recall@FPR 5%.
"""
import sys, time, pathlib, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve
from fraud_sim import World
import pu_models2026 as M

import os
OUT = pathlib.Path(os.environ.get('PU2026_OUT', '/home/claude/work/bench')); OUT.mkdir(exist_ok=True, parents=True)
SCEN = {'S1_manh(f2%,D<=8.75)': (0.02, 8.75), 'S2_nhe(f1%,D<=3)': (0.01, 3.0)}
KS = [2, 3, 5, 10, 20]; R = 8; PI = 0.05

def recall_at_fpr(y, s, fpr=0.05):
    f, t, th = roc_curve(y, s); return float(t[np.searchsorted(f, fpr, side='right') - 1])

def models(X, pos, pi, seed):
    Xa = np.abs(X)
    return {
        'IsolationForest (khong nhan)': lambda: M.isolation_forest(X, seed),
        'Elkan-Noto': lambda: M.elkan_noto(X, pos, seed),
        'PU-bagging': lambda: M.pu_bagging(X, pos, seed=seed),
        'uPU': lambda: M.upu(X, pos, pi, seed),
        'nnPU': lambda: M.nnpu(X, pos, pi, seed),
        'PUVR (chi phuong sai)': lambda: M.puvr(X, pos, pi, seed),
        'ScalePU (bai goc, 100 epoch)': lambda: M.scalepu(X, pos, pi, seed),
        'ScalePU + |x| (tham do)': lambda: M.scalepu(Xa, pos, pi, seed),
        'ScalePU 30 epoch (tham do)': lambda: M.scalepu(X, pos, pi, seed, epochs=30),
    }

if __name__ == '__main__':
    W = World(); rows = []; t0 = time.time(); BUDGET = float(sys.argv[1]) if len(sys.argv) > 1 else 1e9
    f_out = OUT / 'ket_qua_tho.csv'
    if f_out.exists():                                   # chạy tiếp: giữ các (kịch bản, thế giới) đã xong đủ mọi k và mô hình
        old = pd.read_csv(f_out); full = len(KS) * len(models(np.zeros((50, 17)), np.arange(3), PI, 0))
        cnt = old.groupby(['scenario', 'world']).size(); done = set(cnt[cnt >= full].index)
        rows = old[[(s, w) in done for s, w in zip(old.scenario, old.world)]].to_dict('records')
    else: done = set()
    for sc, (f, dm) in SCEN.items():
        for r in range(R):
            if (sc, r) in done: continue
            if time.time() - t0 > BUDGET: print('HET NGAN SACH THOI GIAN, chay lai de tiep tuc', flush=True); sys.exit(0)
            rng = np.random.default_rng([7, r]); X, y, idx = W.sample(PI, f, dm, rng)
            if r == 0: np.savez_compressed(OUT / f'world_{sc[:2]}.npz', X=X, y=y)
            for k in KS:
                pos = rng.choice(np.where(y == 1)[0], k, replace=False); ev = np.setdiff1d(np.arange(len(y)), pos)
                for name, fn in models(X, pos, PI, r).items():
                    s = fn()
                    rows.append(dict(scenario=sc, world=r, k=k, model=name, auc=roc_auc_score(y[ev], s[ev]),
                                     ap=average_precision_score(y[ev], s[ev]), rec5=recall_at_fpr(y[ev], s[ev])))
                    if r == 0 and k == 5: np.save(OUT / f'score_{sc[:2]}_k5_{name[:12].replace(" ","_")}.npy', s)
                pd.DataFrame(rows).to_csv(f_out, index=False)
            print(sc, 'world', r, f'{time.time()-t0:.0f}s', flush=True)
    print('XONG', flush=True)
