# -*- coding: utf-8 -*-
"""kiem_chung_puicl.py — [GĐ5] PUICL rút gọn có được huấn luyện ĐÚNG không, và nó cần bao nhiêu nhãn?

Phần A (trong phạm vi huấn luyện): 40 bài toán PU tổng hợp sinh bằng chính make_pu_instance (như bài PUICL):
  d ∈ [5, 20], P ∈ [100, 300] dương có nhãn, η ∈ [1, 2], π ∈ [0,1; 0,9], nửa nhân quả / nửa không. Hạt giống 8081.
  So PUICL với PU-bagging, Elkan–Noto, nnPU, Isolation Forest, chỉ nguyên mẫu. Nếu PUICL tốt ở đây -> huấn luyện đúng.
Phần B (theo số nhãn, dữ liệu THPT, kịch bản H1 nâng điểm): k ∈ {3, 10, 30, 100}, 12 thế giới, hạt giống 7071.
Chạy:  PUICL_CKPT=<trọng số> python kiem_chung_puicl.py A|B <ngân sách giây>
"""
import os, sys, time, math, pathlib, numpy as np, pandas as pd, torch
from sklearn.metrics import roc_auc_score, average_precision_score
import pu_models2026 as M, scalepu_plus as S, puicl

OUT = pathlib.Path(os.environ.get('PU2026_OUT', '.')); OUT.mkdir(parents=True, exist_ok=True)
CK = os.environ['PUICL_CKPT']; DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
_m = puicl.load_ema(CK, DEV)

def puicl_scores(X, pos):
    s = np.zeros(len(X)); u = np.setdiff1d(np.arange(len(X)), pos); perm = np.random.default_rng(0).permutation(u)
    s[perm] = puicl.predict_proba(_m, X[pos], X[perm], chunk=400); s[pos] = 1.0; return s

def models(pi):
    return {'PUICL (rut gon)': lambda X, p, w: puicl_scores(X, p),
            'PU-bagging': lambda X, p, w: M.pu_bagging(X, p, seed=w),
            'Elkan-Noto': lambda X, p, w: M.elkan_noto(X, p, w),
            'nnPU': lambda X, p, w: M.nnpu(X, p, pi, w),
            'IsolationForest (khong nhan)': lambda X, p, w: M.isolation_forest(X, w),
            'Chi nguyen mau (tach rieng)': lambda X, p, w: S.chi_nguyen_mau(X, p, w)}

def phan_A(budget, n_inst=40):
    fo = OUT / 'puicl_trong_pham_vi.csv'; rows = pd.read_csv(fo).to_dict('records') if fo.exists() else []
    done = {(r['bai'], r['model']) for r in rows}; g = torch.Generator().manual_seed(8081); rng = np.random.default_rng(8081); t0 = time.time(); i = 0
    while i < n_inst:
        d = int(rng.integers(5, 21)); P = int(rng.integers(100, 301)); eta = float(rng.uniform(1, 2)); pi = float(rng.uniform(0.1, 0.9))
        causal = bool(i % 2); inst = puicl.make_pu_instance(g, d, P, eta, pi, causal, 0.01)
        if inst is None: continue
        xl, xu, yu = (t.numpy() for t in inst); X = np.vstack([xl, xu]).astype(np.float32); pos = np.arange(len(xl)); ev = np.arange(len(xl), len(X)); y = np.r_[np.ones(len(xl)), yu]
        if y[ev].min() == y[ev].max(): continue
        pi_u = float(y[ev].mean())                          # tỷ lệ dương thật trong tập không nhãn (cho nnPU)
        if time.time() - t0 > budget: break
        for name, f in models(pi_u).items():
            if (i, name) in done: continue
            s = f(X, pos, i); rows.append(dict(bai=i, d=d, P=P, nhan_qua=causal, pi_u=pi_u, model=name, auc=roc_auc_score(y[ev], s[ev]), ap=average_precision_score(y[ev], s[ev])))
        pd.DataFrame(rows).to_csv(fo, index=False); print('bai', i, f'{time.time()-t0:.0f}s', flush=True); i += 1
    print('XONG' if i >= n_inst else 'HET NGAN SACH, chay lai de tiep tuc', flush=True)

def phan_B(budget, R=12, KS=(3, 10, 30, 100)):
    from fraud_sim import World
    fo = OUT / 'puicl_theo_so_nhan.csv'; rows = pd.read_csv(fo).to_dict('records') if fo.exists() else []
    done = {(r['w'], r['k'], r['model']) for r in rows}; W = World(); t0 = time.time()
    mm = {k: v for k, v in models(0.05).items() if k in ('PUICL (rut gon)', 'PU-bagging', 'Elkan-Noto', 'IsolationForest (khong nhan)', 'Chi nguyen mau (tach rieng)')}
    mm['V4 +huong nguyen mau (ban cuoi)'] = lambda X, p, w: S.v4_nguyen_mau(X, p, w)
    for w in range(R):
        if all((w, k, m) in done for k in KS for m in mm): continue
        if time.time() - t0 > budget: print('HET NGAN SACH, chay lai de tiep tuc', flush=True); return
        rng = np.random.default_rng([7071, w]); X, y, _ = W.sample(0.05, 0.005, 2.0, rng)
        for k in KS:
            pos = rng.choice(np.where(y == 1)[0], k, replace=False); ev = np.setdiff1d(np.arange(len(y)), pos)
            for name, f in mm.items():
                if (w, k, name) in done: continue
                s = f(X, pos, w); rows.append(dict(w=w, k=k, model=name, auc=roc_auc_score(y[ev], s[ev]), ap=average_precision_score(y[ev], s[ev])))
        pd.DataFrame(rows).to_csv(fo, index=False); print('the gioi', w, f'{time.time()-t0:.0f}s', flush=True)
    print('XONG', flush=True)

if __name__ == '__main__':
    part = sys.argv[1]; B = float(sys.argv[2]) if len(sys.argv) > 2 else 1e9
    phan_A(B) if part == 'A' else phan_B(B)
