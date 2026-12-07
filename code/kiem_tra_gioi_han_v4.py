# -*- coding: utf-8 -*-
"""kiem_tra_gioi_han_v4.py — V4 trên dữ liệu tổng hợp của kiem_tra_dau.py (cùng hướng / nhiều hướng), k = 3, 5 thế giới.
Mục đích: xác định GIỚI HẠN của V4 (bộ chấm tuyến tính) khi gian lận không lệch theo một hướng."""
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
import pu_models2026 as M, scalepu_plus as S
from kiem_tra_dau import world
rows = []
for mode in ('cung_huong', 'nhieu_huong'):
    for w in range(5):
        X, y, r = world(mode, w); pos = r.choice(np.where(y == 1)[0], 3, replace=False); ev = np.setdiff1d(np.arange(len(y)), pos)
        for n, f in {'IsolationForest': lambda: M.isolation_forest(X, w), 'PU-bagging': lambda: M.pu_bagging(X, pos, seed=w),
                     'V4 (ban cuoi)': lambda: S.v4_nguyen_mau(X, pos, w)}.items():
            s = f(); rows.append(dict(truong_hop=mode, mo_hinh=n, auc=roc_auc_score(y[ev], s[ev]), ap=average_precision_score(y[ev], s[ev])))
d = pd.DataFrame(rows); print(d.groupby(['truong_hop', 'mo_hinh'])[['auc', 'ap']].agg(['mean', 'std']).round(3).to_string())
d.to_csv('kiem_tra_gioi_han_v4.csv', index=False)
