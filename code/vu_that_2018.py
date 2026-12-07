# -*- coding: utf-8 -*-
"""vu_that_2018.py — [GĐ4] Minh hoạ trên VỤ THẬT năm 2018 (không mô phỏng).

Tập dữ liệu: 567 đơn vị năm 2018 (63 tỉnh × 9 môn), bỏ Sơn La (vụ thật nhưng thiếu dữ liệu, theo nhánh A) -> 558 đơn vị.
Nhãn thật (theo nhánh A, EVIDENCE_LABELS): Hà Giang 2018 (9 đơn vị, dương chính) và Hoà Bình 2018 (9 đơn vị, dương yếu).
Hai phép thử:
  (a) GIẤU MỘT TỈNH: cho mô hình biết 9 đơn vị của một tỉnh, xem 9 đơn vị của tỉnh kia đứng thứ mấy trong 549 đơn vị còn lại.
  (b) GIẤU MỘT ĐƠN VỊ: cho mô hình biết 17 đơn vị dương còn lại, xem đơn vị bị giấu đứng ở bách phân vị nào.
Chỉ là MINH HOẠ (18 đơn vị dương thật, 2 tỉnh), không phải phép đo thống kê đầy đủ. π giả định 0,05 cho nnPU/ScalePU.
Chạy:  PUICL_CKPT=<trọng số> python vu_that_2018.py
"""
import os, pathlib, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from fraud_sim import World
import pu_models2026 as M, scalepu_plus as S

OUT = pathlib.Path(os.environ.get('PU2026_OUT', '.')); OUT.mkdir(parents=True, exist_ok=True); PUICL_CKPT = os.environ.get('PUICL_CKPT', '')
W = World(); meta = W.meta; keep = ((meta.nam == 2018) & (meta.tinh_ma != '14')).values
X = W.X_clean[keep]; mt = meta[keep].reset_index(drop=True)
HG = np.where(mt.tinh_ma == '05')[0]; HB = np.where(mt.tinh_ma == '23')[0]; POS = np.r_[HG, HB]

def puicl_scores(X, pos, w):
    import torch, puicl
    if not hasattr(puicl_scores, 'm'): puicl_scores.m = puicl.load_ema(PUICL_CKPT, 'cuda' if torch.cuda.is_available() else 'cpu')
    s = np.zeros(len(X)); u = np.setdiff1d(np.arange(len(X)), pos); perm = np.random.default_rng(0).permutation(u)
    s[perm] = puicl.predict_proba(puicl_scores.m, X[pos], X[perm], chunk=400); s[pos] = 1.0; return s

MODELS = {'IsolationForest (khong nhan)': lambda X, p, w: M.isolation_forest(X, w), 'Elkan-Noto': lambda X, p, w: M.elkan_noto(X, p, w),
          'PU-bagging': lambda X, p, w: M.pu_bagging(X, p, seed=w), 'nnPU': lambda X, p, w: M.nnpu(X, p, 0.05, w),
          'ScalePU (bai goc)': lambda X, p, w: M.scalepu(X, p, 0.05, w), 'V4 +huong nguyen mau (ban cuoi)': lambda X, p, w: S.v4_nguyen_mau(X, p, w),
          'Chi nguyen mau (tach rieng)': lambda X, p, w: S.chi_nguyen_mau(X, p, w)}
if PUICL_CKPT: MODELS['PUICL (rut gon)'] = puicl_scores

def rank_of(s, idx, pool):
    """Thứ hạng (1 = nghi nhất) của từng phần tử idx trong pool (pool chứa idx)."""
    order = pool[np.argsort(-s[pool], kind='stable')]; r = np.empty(len(X), int); r[order] = np.arange(1, len(order) + 1); return r[idx]

rows_a, rows_b = [], []
for name, f in MODELS.items():
    for biet, giau, tb, tg in ((HG, HB, 'Hà Giang', 'Hoà Bình'), (HB, HG, 'Hoà Bình', 'Hà Giang')):
        s = f(X, biet, 0); pool = np.setdiff1d(np.arange(len(X)), biet); r = rank_of(s, giau, pool)
        y = np.isin(pool, giau).astype(int)
        rows_a.append(dict(model=name, biet=tb, giau=tg, n_pool=len(pool), hang_trung_vi=float(np.median(r)), so_trong_top20=int((r <= 20).sum()),
                           auc=roc_auc_score(y, s[pool]), cac_hang=' '.join(map(str, sorted(r)))))
    for j, u in enumerate(POS):
        biet = np.setdiff1d(POS, [u]); s = f(X, biet, j); pool = np.setdiff1d(np.arange(len(X)), biet); r = rank_of(s, np.array([u]), pool)[0]
        rows_b.append(dict(model=name, don_vi=f"{mt.tinh_ten[u]}-{mt.mon[u]}", hang=int(r), bach_phan_vi=100 * (1 - (r - 1) / (len(pool) - 1))))
    print(name, 'xong', flush=True)
A = pd.DataFrame(rows_a); Bv = pd.DataFrame(rows_b)
A.to_csv(OUT / 'vu_that_giau_tinh.csv', index=False); Bv.to_csv(OUT / 'vu_that_giau_don_vi.csv', index=False)
print(A[['model', 'biet', 'giau', 'hang_trung_vi', 'so_trong_top20', 'auc']].round(3).to_string(index=False))
print(Bv.groupby('model')[['hang', 'bach_phan_vi']].median().round(1).sort_values('hang').to_string())
