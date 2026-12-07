# -*- coding: utf-8 -*-
"""bench_cong_khai.py — [GĐ1] Kiểm tra kết luận của đề tài trên 3 BỘ DỮ LIỆU CÔNG KHAI có nhãn thật (lấy từ ADBench).

  fraud      : Credit Card Fraud (ULB), 284.807 giao dịch × 29 đặc trưng, gian lận thật 0,17%
  annthyroid : bệnh tuyến giáp, 7.200 × 6, bất thường 7,4%
  cardio     : điện tim thai, 1.831 × 21, bất thường 9,6%

Quy trình giống thí nghiệm THPT: mỗi "thế giới" lấy ngẫu nhiên một tập con có ĐÚNG 5% dương (n tối đa 4.000),
cho mô hình biết k = 3/5/10 dương, chấm trên phần còn lại. 12 thế giới/bộ dữ liệu, hạt giống gốc 5051 (mới).
KHÔNG chỉnh tham số nào: mọi mô hình (kể cả V4, PUICL) dùng nguyên cấu hình đã cố định trên dữ liệu THPT.

Chạy:  python tai_du_lieu_cong_khai.py <thư mục>       (một lần)
       PUB_DATA=<thư mục> PUICL_CKPT=<trọng số> python bench_cong_khai.py <ngân sách giây>
"""
import os, sys, time, pathlib, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
import pu_models2026 as M, scalepu_plus as S

DATA = pathlib.Path(os.environ.get('PUB_DATA', '.')); OUT = pathlib.Path(os.environ.get('PU2026_OUT', '.')); OUT.mkdir(parents=True, exist_ok=True)
FO = OUT / 'diem_cong_khai.csv'; PUICL_CKPT = os.environ.get('PUICL_CKPT', '')
BO = {'fraud': '13_fraud.npz', 'annthyroid': '2_annthyroid.npz', 'cardio': '6_cardio.npz'}
KS = (3, 5, 10); R = int(os.environ.get('PUB_WORLDS', '12')); PI = 0.05; NMAX = 4000; SEED = 5051

def load(name):
    d = np.load(DATA / BO[name], allow_pickle=False); X = d['X'].astype(np.float64); y = d['y'].astype(int)
    X = (X - X.mean(0)) / (X.std(0) + 1e-9)                                  # chuẩn hoá z trên toàn bộ dữ liệu
    return X.astype(np.float32), y

def world(X, y, w):
    """Tập con có đúng 5% dương. n bị giới hạn bởi NMAX, số âm có sẵn, và 80% số dương có sẵn (để các thế giới khác nhau)."""
    r = np.random.default_rng([SEED, w]); P = np.where(y == 1)[0]; N = np.where(y == 0)[0]
    n = int(min(NMAX, len(N) / (1 - PI), 0.8 * len(P) / PI)); npos = int(round(PI * n)); nneg = n - npos
    idx = np.r_[r.choice(P, npos, replace=False), r.choice(N, nneg, replace=False)]; r.shuffle(idx)
    return X[idx], y[idx], r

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
    'Chi nguyen mau (tach rieng)': lambda X, p, w: S.chi_nguyen_mau(X, p, w),
}
if PUICL_CKPT: MODELS['PUICL (rut gon)'] = puicl_scores

if __name__ == '__main__':
    B = float(sys.argv[1]) if len(sys.argv) > 1 else 1e9; t0 = time.time()
    rows = pd.read_csv(FO).to_dict('records') if FO.exists() else []
    done = {(r['bo'], r['w'], r['k'], r['model']) for r in rows}
    for bo in BO:
        X0, y0 = load(bo)
        for w in range(R):
            if all((bo, w, k, m) in done for k in KS for m in MODELS): continue
            if time.time() - t0 > B: print('HET NGAN SACH, chay lai de tiep tuc', flush=True); sys.exit(0)
            X, y, r = world(X0, y0, w)
            for k in KS:
                pos = r.choice(np.where(y == 1)[0], k, replace=False); ev = np.setdiff1d(np.arange(len(y)), pos)
                for m, f in MODELS.items():
                    if (bo, w, k, m) in done: continue
                    s = f(X, pos, w)
                    rows.append(dict(bo=bo, n=len(y), w=w, k=k, model=m, auc=roc_auc_score(y[ev], s[ev]), ap=average_precision_score(y[ev], s[ev])))
            pd.DataFrame(rows).to_csv(FO, index=False); print(bo, 'the gioi', w, f'(n={len(y)})', f'{time.time()-t0:.0f}s', flush=True)
    print('XONG', flush=True)
