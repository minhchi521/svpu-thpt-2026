# -*- coding: utf-8 -*-
"""bench_svpu.py — Kiểm tra cuối SV-PU + PUICL chính thức trên 6 bộ (THPT A/B/C + 3 bộ công khai), HẠT GIỐNG MỚI.
THPT: hạt giống 2121; công khai: 3232 (chưa dùng ở bất kỳ bước chọn nào). 12 thế giới/bộ, k = 3, 5, 10.
Mô hình: 4 chuyên gia, nnPU, ScalePU, PUICL rút gọn (20k), PUICL chính thức (checkpoint tác giả, 125k bước), SV-PU và các ablation.
Chạy: PUB_DATA=... PUICL_CKPT=<trọng số rút gọn> PUICL_OFF=<thư mục ben_ngoai> python bench_svpu.py <ngân sách giây>   (chạy lại để tiếp tục)
"""
import os, sys, time, pathlib, importlib, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
# --- PUICL chính thức (MIT, vendored trong ben_ngoai/puicl_chinh_thuc) — nạp trước để không trùng tên với puicl.py của đề tài
OFFDIR = pathlib.Path(os.environ.get('PUICL_OFF', pathlib.Path(__file__).resolve().parent.parent / 'ben_ngoai'))
sys.path.insert(0, str(OFFDIR)); OFF = importlib.import_module('puicl_chinh_thuc'); sys.path.pop(0)
import pu_models2026 as M, sv_pu as SV
OUT = pathlib.Path(os.environ.get('PU2026_OUT', '.')); OUT.mkdir(parents=True, exist_ok=True); CHI = os.environ.get('SV_ONLY', '')   # '' = cả 6 bộ; 'thpt' hoặc 'ck' để chạy song song
FO = OUT / (f'diem_svpu_{CHI}.csv' if CHI else 'diem_svpu.csv')
PUB = pathlib.Path(os.environ.get('PUB_DATA', '.')); CK = os.environ.get('PUICL_CKPT', '')
R = int(os.environ.get('SV_WORLDS', '12')); KS = (3, 5, 10); PI = 0.05; NMAX = 4000
BO_CK = {'fraud': '13_fraud.npz', 'annthyroid': '2_annthyroid.npz', 'cardio': '6_cardio.npz'}
SCEN = {'A_nang_diem': [('A', 0.005, 2.0)], 'B_don_nguong': [('B', 0.10, 2.0)], 'C_hon_hop': [('A', 0.005, 2.0), ('B', 0.10, 2.0)]}
_off = None; _red = None
def puicl_off(X, pos, w):
    global _off
    if _off is None: _off = OFF.load_pretrained_model(OFFDIR / 'puicl_chinh_thuc' / 'checkpoints' / 'latest.pt', device='auto')
    u = np.setdiff1d(np.arange(len(X)), pos); perm = np.random.default_rng(w).permutation(u); s = np.zeros(len(X))
    s[perm] = np.concatenate([1.0 - _off.score_unlabeled(X[pos], X[perm[i:i + 400]]).numpy() for i in range(0, len(perm), 400)])
    s[pos] = 1.0; return s                                   # lớp 1 của gói = ngoại lai so với P → điểm "giống P" = 1 − p
def puicl_red(X, pos, w):
    global _red
    import torch, puicl
    if _red is None: _red = puicl.load_ema(CK, 'cuda' if torch.cuda.is_available() else 'cpu')
    s = np.zeros(len(X)); u = np.setdiff1d(np.arange(len(X)), pos); perm = np.random.default_rng(0).permutation(u)
    s[perm] = puicl.predict_proba(_red, X[pos], X[perm], chunk=400); s[pos] = 1.0; return s
KHAC = {'nnPU': lambda X, p, w: M.nnpu(X, p, PI, w), 'ScalePU': lambda X, p, w: M.scalepu(X, p, PI, w),
        'PUICL chinh thuc': puicl_off}
if CK: KHAC['PUICL rut gon'] = puicl_red
BE = list(SV.CHUYEN_GIA)
def bien_the(diem, Rk):
    out = {'SV-PU': SV.ghep(diem, Rk, BE)[0], 'SV-PU (chon 1)': SV.ghep(diem, Rk, BE, tau=0)[0],
           'SV-PU (TB hang)': SV.ghep(diem, Rk, BE, tieu_chi='tb', tau=0.05)[0]}
    for m in BE: out[f'SV-PU bo {m}'] = SV.ghep(diem, Rk, [x for x in BE if x != m])[0]
    return out
def worlds():
    if CHI in ('', 'thpt'):
      from fraud_sim_b import WorldB
      W = WorldB()
      for sc, kinds in SCEN.items():
        for w in range(R):
            rng = np.random.default_rng([2121, w]); X, y, lab = W.sample_kind(PI, kinds, rng); yield sc, w, X, y, rng
    CHON = [b for b in os.environ.get('SV_BO', ','.join(BO_CK)).split(',') if b]
    for bo, f in ([(b, BO_CK[b]) for b in CHON] if CHI != 'thpt' else []):
        d = np.load(PUB / f); X0 = d['X'].astype(np.float64); y0 = d['y'].astype(int); X0 = ((X0 - X0.mean(0)) / (X0.std(0) + 1e-9)).astype(np.float32)
        P = np.where(y0 == 1)[0]; N = np.where(y0 == 0)[0]
        for w in range(R):
            r = np.random.default_rng([3232, w]); n = int(min(NMAX, len(N) / (1 - PI), 0.8 * len(P) / PI)); npos = int(round(PI * n))
            idx = np.r_[r.choice(P, npos, replace=False), r.choice(N, n - npos, replace=False)]; r.shuffle(idx); yield bo, w, X0[idx], y0[idx], r
if __name__ == '__main__':
    B = float(sys.argv[1]) if len(sys.argv) > 1 else 1e9; t0 = time.time()
    rows = pd.read_csv(FO).to_dict('records') if FO.exists() else []; done = {(r['bo'], r['w']) for r in rows}
    for bo, w, X, y, rng in worlds():
        if (bo, w) in done: continue
        if time.time() - t0 > B: print('HET NGAN SACH, chay lai de tiep tuc', flush=True); sys.exit(0)
        for k in KS:
            pos = rng.choice(np.where(y == 1)[0], k, replace=False); ev = np.setdiff1d(np.arange(len(y)), pos)
            diem = {m: SV.CHUYEN_GIA[m](X, pos, w) for m in BE}; Rk = {m: SV.hang_giau(X, pos, w, m) for m in BE}
            sc = dict(diem); sc.update({m: f(X, pos, w) for m, f in KHAC.items()}); sc.update(bien_the(diem, Rk))
            wt = SV.ghep(diem, Rk, BE)[1]
            for m, s in sc.items():
                rows.append(dict(bo=bo, w=w, k=k, model=m, auc=roc_auc_score(y[ev], s[ev]), ap=average_precision_score(y[ev], s[ev]),
                                 p20=float(y[ev][np.argsort(-s[ev])[:20]].mean()), **({f'w_{a}': b for a, b in wt.items()} if m == 'SV-PU' else {})))
        pd.DataFrame(rows).to_csv(FO, index=False); print(bo, 'the gioi', w, f'{time.time() - t0:.0f}s', wt, flush=True)
    print('XONG', flush=True)
