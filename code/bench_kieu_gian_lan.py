# -*- coding: utf-8 -*-
"""bench_kieu_gian_lan.py — [GĐ2] So sánh mô hình khi KIỂU GIAN LẬN thay đổi (dữ liệu THPT).

Kịch bản (cường độ được CHỈNH ĐỂ CÙNG ĐỘ KHÓ: một hồi quy logistic biết toàn bộ nhãn đạt AUC ≈ 0,96–0,97 ở cả hai kiểu;
          đo trên 3 thế giới hạt giống 999, KHÔNG dùng mô hình nào trong so sánh để chọn):
  A_nang_diem   : kiểu A, f = 0,5% thí sinh, Δmax = 2       (giống H1 của v7/v8)        — AUC biết hết nhãn 0,968
  B_don_nguong  : kiểu B, f = 10% thí sinh, dồn [3,0; 5,0) lên 5,0                         — AUC biết hết nhãn 0,962
  C_hon_hop     : nửa kiểu A (0,5%), nửa kiểu B (10%)
12 thế giới mỗi kịch bản, hạt giống gốc 6061 (mới), k = 3, 5, 10. Không chỉnh tham số mô hình nào.
Chạy:  PUICL_CKPT=<trọng số> python bench_kieu_gian_lan.py <ngân sách giây>
"""
import os, sys, time, pathlib, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
from fraud_sim_b import WorldB
import pu_models2026 as M, scalepu_plus as S

OUT = pathlib.Path(os.environ.get('PU2026_OUT', '.')); OUT.mkdir(parents=True, exist_ok=True)
FO = OUT / 'diem_kieu_gian_lan.csv'; PUICL_CKPT = os.environ.get('PUICL_CKPT', '')
SCEN = {'A_nang_diem': [('A', 0.005, 2.0)], 'B_don_nguong': [('B', 0.10, 2.0)], 'C_hon_hop': [('A', 0.005, 2.0), ('B', 0.10, 2.0)]}
KS = (3, 5, 10); R = int(os.environ.get('KGL_WORLDS', '12')); PI = 0.05; SEED = 6061

_puicl = None
def puicl_scores(X, pos, w):
    global _puicl
    import torch, puicl
    if _puicl is None: _puicl = puicl.load_ema(PUICL_CKPT, 'cuda' if torch.cuda.is_available() else 'cpu')
    s = np.zeros(len(X)); u = np.setdiff1d(np.arange(len(X)), pos); perm = np.random.default_rng(0).permutation(u)
    s[perm] = puicl.predict_proba(_puicl, X[pos], X[perm], chunk=400); s[pos] = 1.0; return s

MODELS = {
    'IsolationForest (khong nhan)': lambda X, p, w: M.isolation_forest(X, w),
    'Elkan-Noto': lambda X, p, w: M.elkan_noto(X, p, w),
    'PU-bagging': lambda X, p, w: M.pu_bagging(X, p, seed=w),
    'nnPU': lambda X, p, w: M.nnpu(X, p, PI, w),
    'ScalePU (bai goc)': lambda X, p, w: M.scalepu(X, p, PI, w),
    'V4 +huong nguyen mau (ban cuoi)': lambda X, p, w: S.v4_nguyen_mau(X, p, w),
}
if PUICL_CKPT: MODELS['PUICL (rut gon)'] = puicl_scores

if __name__ == '__main__':
    B = float(sys.argv[1]) if len(sys.argv) > 1 else 1e9; t0 = time.time()
    rows = pd.read_csv(FO).to_dict('records') if FO.exists() else []
    done = {(r['kich_ban'], r['w'], r['k'], r['model']) for r in rows}
    W = WorldB()
    for sc, kinds in SCEN.items():
        for w in range(R):
            if all((sc, w, k, m) in done for k in KS for m in MODELS): continue
            if time.time() - t0 > B: print('HET NGAN SACH, chay lai de tiep tuc', flush=True); sys.exit(0)
            rng = np.random.default_rng([SEED, w]); X, y, lab = W.sample_kind(PI, kinds, rng)
            for k in KS:
                pos = rng.choice(np.where(y == 1)[0], k, replace=False); ev = np.setdiff1d(np.arange(len(y)), pos)
                kinds_known = ','.join(str(v) for v in sorted(lab[pos]))
                for m, f in MODELS.items():
                    if (sc, w, k, m) in done: continue
                    s = f(X, pos, w)
                    rows.append(dict(kich_ban=sc, w=w, k=k, model=m, kieu_nhan=kinds_known,
                                     auc=roc_auc_score(y[ev], s[ev]), ap=average_precision_score(y[ev], s[ev])))
            pd.DataFrame(rows).to_csv(FO, index=False); print(sc, 'the gioi', w, f'{time.time()-t0:.0f}s', flush=True)
    print('XONG', flush=True)
