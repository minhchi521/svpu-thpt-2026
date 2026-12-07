# -*- coding: utf-8 -*-
"""kiem_tra_dau.py — [v7] Kiểm tra mã nnPU/ScalePU KHÔNG bị lỗi dấu, và vì sao chúng có thể "xếp hạng ngược".

Không cần dữ liệu đề tài: dữ liệu tổng hợp 3.672 hàng × 17 đặc trưng chuẩn, 5% dương, k = 3 nhãn.
  (a) 'cung_huong': mọi ca dương cùng lệch +2 trên 3 đặc trưng đầu (dương gom thành MỘT cụm).
  (b) 'nhieu_huong': mỗi ca dương lệch ±2 trên 3 đặc trưng chọn ngẫu nhiên (dương rải theo NHIỀU hướng).
Nếu mã lỗi dấu, AUC sẽ dưới 0,5 ở CẢ HAI trường hợp. Nếu mã đúng, AUC trên 0,5 ở (a).
"""
import sys, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
import pu_models2026 as M

def world(mode, seed, n=3672, d=17, pi=0.05):
    r = np.random.default_rng(seed); X = r.normal(0, 1, (n, d)).astype(np.float32); y = np.zeros(n, int)
    fr = r.choice(n, int(round(pi * n)), replace=False); y[fr] = 1
    if mode == 'cung_huong': X[fr, :3] += 2.0
    else:
        for i in fr: X[i, r.choice(d, 3, replace=False)] += r.choice([-1, 1], 3) * 2.0
    return X, y, r

if __name__ == '__main__':
    R = int(sys.argv[1]) if len(sys.argv) > 1 else 5; rows = []
    for mode in ('cung_huong', 'nhieu_huong'):
        for w in range(R):
            X, y, r = world(mode, w); pos = r.choice(np.where(y == 1)[0], 3, replace=False); ev = np.setdiff1d(np.arange(len(y)), pos)
            for n, fn in {'IsolationForest': lambda: M.isolation_forest(X, w), 'PU-bagging': lambda: M.pu_bagging(X, pos, seed=w),
                          'nnPU': lambda: M.nnpu(X, pos, .05, w), 'ScalePU': lambda: M.scalepu(X, pos, .05, w)}.items():
                rows.append(dict(truong_hop=mode, the_gioi=w, mo_hinh=n, auc=roc_auc_score(y[ev], fn()[ev])))
    d = pd.DataFrame(rows); t = d.groupby(['truong_hop', 'mo_hinh']).auc.agg(['mean', 'std']).round(3)
    print(t.to_string()); d.to_csv('kiem_tra_dau.csv', index=False)
