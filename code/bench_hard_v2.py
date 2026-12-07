# -*- coding: utf-8 -*-
"""bench_hard_v2.py — [v7] Thí nghiệm CHÍNH trên kịch bản khó, với các thế giới GIỮ RIÊNG.

Vì sao có tệp này:
  * S1, S2 quá dễ (Isolation Forest không nhãn đã đạt 0,97–0,98) nên so sánh chính chuyển sang H1, H2.
  * explore_hard.py chỉ có 4 thế giới, và bản cải tiến ScalePU-AW được chọn SAU KHI nhìn kết quả trên chính 4 thế giới đó.
    Ở đây dùng 12 thế giới MỚI cho mỗi kịch bản (hạt giống gốc 2027, chưa từng dùng lúc chọn cấu hình) để kiểm chứng.
  * Cấu hình bản cải tiến được CỐ ĐỊNH trước khi chạy: ScalePU-AW, power = 4, |x|, 30 epoch. Không chỉnh thêm sau khi xem kết quả.

Câu hỏi: các mô hình PU MỚI (ScalePU, PUICL, bản cải tiến) so với các mô hình PU KINH ĐIỂN (PU-bagging, Elkan–Noto, nnPU)
khi chỉ có k = 3, 5, 10 nhãn dương. Isolation Forest (không nhãn) là mốc tham chiếu.
PUICL chỉ được chạy nếu đặt biến môi trường PUICL_CKPT trỏ tới tệp trọng số.

Chạy:  python bench_hard_v2.py <ngân sách giây>   (chạy lặp đến khi in XONG)
"""
import os, sys, time, pathlib, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve
from fraud_sim import World
import pu_models2026 as M

OUT = pathlib.Path(os.environ.get('PU2026_OUT', '/home/claude/work/bench')); OUT.mkdir(parents=True, exist_ok=True)
FO = OUT / 'ket_qua_kho_v2.csv'
SCEN = {'H1_kho(f0.5%,D<=2)': (0.005, 2.0), 'H2_rat_kho(f0.3%,D<=1.5)': (0.003, 1.5)}
KS = [3, 5, 10]; R = int(os.environ.get('V2_WORLDS', '12')); PI = 0.05; SEED_BASE = 2027
PUICL_CKPT = os.environ.get('PUICL_CKPT', ''); PUICL_NAME = os.environ.get('PUICL_NAME', 'PUICL (rut gon)')

def recall_at_fpr(y, s, fpr=0.05):
    f, t, _ = roc_curve(y, s); return float(t[np.searchsorted(f, fpr, side='right') - 1])

_puicl = None
def puicl_scores(X, pos):
    global _puicl
    import torch, puicl
    if _puicl is None:
        dev = 'cuda' if torch.cuda.is_available() else 'cpu'; _puicl = puicl.load_ema(PUICL_CKPT, dev)
    s = np.zeros(len(X)); u = np.setdiff1d(np.arange(len(X)), pos)
    # thứ tự hàng không nhãn được xáo trộn cố định để mỗi cụm 400 hàng là mẫu ngẫu nhiên của tập không nhãn
    perm = np.random.default_rng(0).permutation(u)
    s[perm] = puicl.predict_proba(_puicl, X[pos], X[perm], chunk=400); s[pos] = 1.0
    return s

def models(X, pos, seed):
    m = {
        'IsolationForest (khong nhan)': lambda: M.isolation_forest(X, seed),
        'Elkan-Noto': lambda: M.elkan_noto(X, pos, seed),
        'PU-bagging': lambda: M.pu_bagging(X, pos, seed=seed),
        'nnPU': lambda: M.nnpu(X, pos, PI, seed),
        'ScalePU (bai goc)': lambda: M.scalepu(X, pos, PI, seed),
        'ScalePU-AW+|x|+30ep (cai tien)': lambda: M.scalepu_aw(X, pos, PI, seed, absx=True, epochs=30),
    }
    if PUICL_CKPT: m[PUICL_NAME] = lambda: puicl_scores(X, pos)
    return m

if __name__ == '__main__':
    B = float(sys.argv[1]) if len(sys.argv) > 1 else 1e9; t0 = time.time()
    rows = pd.read_csv(FO).to_dict('records') if FO.exists() else []
    names = list(models(np.zeros((50, 17), np.float32), np.arange(3), 0))
    done = {(r['scenario'], r['world'], r['k'], r['model']) for r in rows}
    W = World()
    for sc, (f, dm) in SCEN.items():
        for w in range(R):
            if all((sc, w, k, n) in done for k in KS for n in names): continue
            if time.time() - t0 > B: print('HET NGAN SACH, chay lai de tiep tuc', flush=True); sys.exit(0)
            rng = np.random.default_rng([SEED_BASE, w]); X, y, _ = W.sample(PI, f, dm, rng)
            for k in KS:
                pos = rng.choice(np.where(y == 1)[0], k, replace=False); ev = np.setdiff1d(np.arange(len(y)), pos)
                for n, fn in models(X, pos, w).items():
                    if (sc, w, k, n) in done: continue
                    s = fn()
                    rows.append(dict(scenario=sc, world=w, k=k, model=n, auc=roc_auc_score(y[ev], s[ev]),
                                     ap=average_precision_score(y[ev], s[ev]), rec5=recall_at_fpr(y[ev], s[ev])))
            pd.DataFrame(rows).to_csv(FO, index=False); print(sc, 'the gioi', w, f'{time.time()-t0:.0f}s', flush=True)
    print('XONG', flush=True)
