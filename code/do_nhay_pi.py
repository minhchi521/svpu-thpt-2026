# -*- coding: utf-8 -*-
"""do_nhay_pi.py — [GĐ3] Điều gì xảy ra khi KHÔNG biết đúng tỷ lệ gian lận π?

Thực tế π không biết. Với 3–10 nhãn, ước lượng π gần như không làm được (phần 1 minh hoạ bằng ước lượng Elkan–Noto).
Vì vậy phần 2 đo ĐỘ NHẠY: các mô hình CẦN π (nnPU, ScalePU, V4 — dùng π trong hàm mất mát) được chạy với π giả định
2,5% / 5% (đúng) / 10% / 20%. Các mô hình KHÔNG cần π (PU-bagging, Elkan–Noto, Isolation Forest, chỉ nguyên mẫu, PUICL)
không đổi theo π giả định.
Dữ liệu: THPT, kịch bản H1 (nâng điểm f 0,5%, Δ ≤ 2), π thật 5%, 8 thế giới, hạt giống 9091, k = 3, 5, 10.
Chạy:  python do_nhay_pi.py <ngân sách giây>
"""
import os, sys, time, pathlib, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.linear_model import LogisticRegression
from fraud_sim import World
import pu_models2026 as M, scalepu_plus as S

OUT = pathlib.Path(os.environ.get('PU2026_OUT', '.')); OUT.mkdir(parents=True, exist_ok=True); FO = OUT / 'do_nhay_pi.csv'
KS = (3, 5, 10); R = 8; PIS = (0.025, 0.05, 0.10, 0.20)

def uoc_luong_pi_elkan_noto(X, pos):
    """Elkan–Noto (2008), ước lượng e1: c = E[g(x) | x ∈ P] (đánh giá chéo trên P), π̂ = |P| / (c · |U|)."""
    s = np.zeros(len(X), int); s[pos] = 1; g = np.zeros(len(pos))
    for i in range(len(pos)):                                        # bỏ-một-ra trên tập dương
        tr = np.setdiff1d(np.arange(len(X)), [pos[i]]); clf = LogisticRegression(max_iter=2000).fit(X[tr], s[tr])
        g[i] = clf.predict_proba(X[[pos[i]]])[0, 1]
    c = max(g.mean(), 1e-6); return min(1.0, len(pos) / (c * (len(X) - len(pos))))

def v4_voi_pi(X, pos, seed, pi):
    """V4 y hệt scalepu_plus.v4_nguyen_mau nhưng với π giả định tuỳ chọn (π chỉ xuất hiện trong hàm mất mát ScalePU)."""
    U, uw = S._prep(X, pos, seed); v = S.proto_dir(X, pos, U, uw[U])
    return S.fit_scalepu(X, pos, U, pi, arch='lin', uw=uw[U], seed=seed, init=v, l2_to_init=1.0)

if __name__ == '__main__':
    B = float(sys.argv[1]) if len(sys.argv) > 1 else 1e9; t0 = time.time()
    rows = pd.read_csv(FO).to_dict('records') if FO.exists() else []; done = {(r['w'], r['k'], r['model'], r['pi_gia_dinh']) for r in rows}
    W = World()
    for w in range(R):
        if time.time() - t0 > B: print('HET NGAN SACH, chay lai de tiep tuc', flush=True); sys.exit(0)
        rng = np.random.default_rng([9091, w]); X, y, _ = W.sample(0.05, 0.005, 2.0, rng)
        for k in KS:
            pos = rng.choice(np.where(y == 1)[0], k, replace=False); ev = np.setdiff1d(np.arange(len(y)), pos)
            if (w, k, 'uoc_luong_pi', -1) not in done:
                rows.append(dict(w=w, k=k, model='uoc_luong_pi', pi_gia_dinh=-1, auc=np.nan, ap=np.nan, pi_uoc_luong=uoc_luong_pi_elkan_noto(X, pos)))
            for pi in PIS:
                for name, f in {'nnPU': lambda: M.nnpu(X, pos, pi, w), 'ScalePU (bai goc)': lambda: M.scalepu(X, pos, pi, w),
                                'V4 +huong nguyen mau (ban cuoi)': lambda: v4_voi_pi(X, pos, w, pi)}.items():
                    if (w, k, name, pi) in done: continue
                    s = f(); rows.append(dict(w=w, k=k, model=name, pi_gia_dinh=pi, auc=roc_auc_score(y[ev], s[ev]), ap=average_precision_score(y[ev], s[ev]), pi_uoc_luong=np.nan))
        pd.DataFrame(rows).to_csv(FO, index=False); print('the gioi', w, f'{time.time()-t0:.0f}s', flush=True)
    print('XONG', flush=True)
