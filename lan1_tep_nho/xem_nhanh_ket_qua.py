# -*- coding: utf-8 -*-
"""xem_nhanh_ket_qua.py: xem bảng kết quả chính của SV-PU trong ~10 giây, KHÔNG cần chạy lại 6-8 giờ.
Đọc điểm thô trong ket_qua_tham_chieu/ (hoặc thư mục kết quả mới nếu đưa vào) và in AP, ROC-AUC, P@20
trung bình theo bộ dữ liệu x mô hình, cộng kiểm định Wilcoxon cặp theo thế giới (SV-PU so với từng mô hình).
Chạy:  python xem_nhanh_ket_qua.py                 (dùng kết quả tham chiếu của bài báo)
       python xem_nhanh_ket_qua.py ket_qua_chay    (dùng kết quả vừa chạy lại)"""
import sys, pathlib, pandas as pd, numpy as np
from scipy.stats import wilcoxon
HERE = pathlib.Path(__file__).resolve().parent
if len(sys.argv) > 1:
    R = pathlib.Path(sys.argv[1]); f1 = next(R.rglob('diem_svpu.csv')); f2 = list(R.rglob('diem_baseline.csv')); f3 = list(R.rglob('diem_bo_moi.csv'))
else:
    R = HERE / 'ket_qua_tham_chieu'; f1 = R / 'svpu_diem_tho.csv'; f2 = [R / 'bosung_baseline_diem_tho.csv']; f3 = [R / 'bosung_bo_moi_diem_tho.csv']
d = pd.concat([pd.read_csv(f) for f in [f1] + f2 + f3 if pathlib.Path(f).exists()], ignore_index=True)
d = d[~d.model.str.startswith('SV-PU ') | (d.model == 'SV-PU')]          # bỏ các biến thể cắt bỏ (ablation)
CHINH = ['SV-PU', 'Rocchio-AW', 'PU-bagging', 'Elkan-Noto', 'IF', 'nnPU', 'ScalePU', 'PUICL chinh thuc', 'PUICL rut gon']
d = d[d.model.isin(CHINH)]
pd.set_option('display.width', 200)
for met, ten in [('ap', 'AP'), ('auc', 'ROC-AUC'), ('p20', 'Precision@20')]:
    t = d.groupby(['bo', 'model'])[met].mean().unstack('model').reindex(columns=[c for c in CHINH if c in d.model.unique()])
    print(f'\n=== {ten} trung bình (mỗi ô = trung bình qua các thế giới và k = 3, 5, 10) ===')
    print(t.round(3).to_string())
print('\n=== SV-PU so với từng mô hình: chênh AP trung bình qua mọi thế giới, số thế giới SV-PU thắng, p Wilcoxon ===')
m = d.groupby(['bo', 'w', 'model']).ap.mean().unstack('model')
for c in CHINH[1:]:
    if c not in m: continue
    x = (m['SV-PU'] - m[c]).dropna()
    print(f'{c:18s} chênh {x.mean():+.3f}  thắng {int((x > 0).sum())}/{len(x)}  p = {wilcoxon(x).pvalue:.2g}')
print(f'\nNguồn: {R}')
