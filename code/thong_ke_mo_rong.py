# -*- coding: utf-8 -*-
"""thong_ke_mo_rong.py — bảng + kiểm định cho các thí nghiệm mở rộng (GĐ1 dữ liệu công khai, GĐ2 kiểu gian lận).

Dùng:  python thong_ke_mo_rong.py <tệp điểm .csv> <cột nhóm: bo | kich_ban>
Đầu ra (cạnh tệp điểm): bang_<tên>.csv (trung bình AUC/AP theo nhóm × k) và kiem_dinh_<tên>.csv:
  với mỗi nhóm, so V4 với từng mô hình khác, và PUICL / ScalePU với PU-bagging.
  "Thế giới thắng" và Wilcoxon tính trên trung bình 3 giá trị k của mỗi thế giới (12 cặp); hiệu chỉnh Holm trong cả họ.
"""
import sys, pathlib, numpy as np, pandas as pd
from scipy.stats import wilcoxon
f = pathlib.Path(sys.argv[1]); G = sys.argv[2]; d = pd.read_csv(f); stem = f.stem.replace('diem_', '')
t = d.groupby([G, 'model', 'k'])[['auc', 'ap']].mean().unstack('k'); t.columns = [f'{m}_k{k}' for m, k in t.columns]
t['auc_tb'] = d.groupby([G, 'model']).auc.mean(); t['ap_tb'] = d.groupby([G, 'model']).ap.mean()
t.round(3).to_csv(f.parent / f'bang_{stem}.csv')
V4 = 'V4 +huong nguyen mau (ban cuoi)'; pairs = [(V4, m) for m in sorted(d.model.unique()) if m not in (V4, 'Chi nguyen mau (tach rieng)')]
pairs += [(m, 'PU-bagging') for m in ('PUICL (rut gon)', 'ScalePU (bai goc)') if m in set(d.model)]
rows = []
for g in d[G].unique():
    for a, b in pairs:
        A = d[(d[G] == g) & (d.model == a)].set_index(['w', 'k']); Bv = d[(d[G] == g) & (d.model == b)].set_index(['w', 'k'])
        j = A.index.intersection(Bv.index)
        if not len(j): continue
        r = dict(nhom=g, so_sanh=f'{a} vs {b}')
        for met in ('auc', 'ap'):
            df = A[met][j] - Bv[met][j]; wv = df.groupby(level='w').mean()
            r[f'chenh_{met}'] = df.mean(); r[f'the_gioi_thang_{met}'] = int((wv > 0).sum()); r['n_the_gioi'] = len(wv)
            r[f'p_{met}'] = wilcoxon(wv).pvalue if np.any(wv != 0) else 1.0
        rows.append(r)
k = pd.DataFrame(rows); ps = np.r_[k.p_auc.values, k.p_ap.values]; o = np.argsort(ps); m = len(ps)
adj = np.empty(m); adj[o] = np.minimum(1, np.maximum.accumulate([(m - i) * ps[o[i]] for i in range(m)]))
k['p_holm_auc'], k['p_holm_ap'] = adj[:len(k)], adj[len(k):]
k.to_csv(f.parent / f'kiem_dinh_{stem}.csv', index=False)
pd.set_option('display.width', 250)
print(t[['auc_tb', 'ap_tb']].round(3).to_string()); print()
print(k[['nhom', 'so_sanh', 'chenh_auc', 'the_gioi_thang_auc', 'chenh_ap', 'the_gioi_thang_ap', 'n_the_gioi', 'p_holm_auc', 'p_holm_ap']].round(4).to_string(index=False))
