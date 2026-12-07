# -*- coding: utf-8 -*-
"""cai_tien_kiem_tra.py — chạy mọi phiên bản cải tiến + các mô hình cũ trên bộ thế giới đã lưu, rồi lập bảng thắng/thua.
Dùng:  python dev_worlds.py dev 8 ; python dev_worlds.py test 12      (tạo thế giới, một lần)
       python cai_tien_kiem_tra.py dev      (bộ phát triển: nơi đã chọn cấu hình)
       python cai_tien_kiem_tra.py test     (bộ kiểm tra cuối: CHỈ CHẠY MỘT LẦN cho các phiên bản đã cố định)
Đầu ra: diem_<bo>.csv, thang_thua_<bo>.csv, bang_<bo>.csv trong PU2026_OUT."""
import sys, os, pathlib, numpy as np, pandas as pd
from scipy.stats import wilcoxon
import pu_models2026 as M, scalepu_plus as S
from danh_gia_vong import run, OUT
which = sys.argv[1] if len(sys.argv) > 1 else 'dev'
CU = {'IsolationForest (khong nhan)': lambda X, p, w: M.isolation_forest(X, w), 'Elkan-Noto': lambda X, p, w: M.elkan_noto(X, p, w),
      'PU-bagging': lambda X, p, w: M.pu_bagging(X, p, seed=w), 'nnPU': lambda X, p, w: M.nnpu(X, p, .05, w)}
MOI = {n: (lambda f: (lambda X, p, w: f(X, p, w)))(f) for n, f in S.PHIEN_BAN.items()}
for n, f in {**CU, **MOI}.items(): run(n, f, which)
d = pd.read_csv(OUT / f'diem_{which}.csv'); d = d[d.model.isin(list(CU) + list(MOI))]
t = d.groupby(['model', 'k'])[['auc', 'ap']].mean().unstack('k'); t.columns = [f'{m}_k{k}' for m, k in t.columns]
t['auc_tb'] = d.groupby('model').auc.mean(); t['ap_tb'] = d.groupby('model').ap.mean()
t.reindex(list(CU) + list(MOI)).round(3).to_csv(OUT / f'bang_{which}.csv'); print(t.reindex(list(CU) + list(MOI)).round(3)[['auc_tb', 'ap_tb']].to_string())
rows = []
for a in MOI:
    A = d[d.model == a].set_index(['sc', 'w', 'k'])
    for b in [*CU, *[m for m in MOI if m != a]]:
        B = d[d.model == b].set_index(['sc', 'w', 'k']); j = A.index.intersection(B.index); r = dict(phien_ban=a, so_voi=b)
        for met in ('auc', 'ap'):
            df = (A[met][j] - B[met][j]); wv = df.groupby(level=['sc', 'w']).mean()
            r[f'chenh_{met}'] = df.mean(); r[f'the_gioi_thang_{met}'] = int((wv > 0).sum()); r['n_the_gioi'] = len(wv)
            r[f'p_{met}'] = wilcoxon(wv).pvalue if np.any(wv != 0) else 1.0
        rows.append(r)
pd.DataFrame(rows).to_csv(OUT / f'thang_thua_{which}.csv', index=False)
print(pd.DataFrame(rows)[lambda x: x.so_voi.isin(CU)].round(3).to_string(index=False))
