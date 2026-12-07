# -*- coding: utf-8 -*-
"""fraud_sim_b.py — [GĐ2] Thêm hai KIỂU GIAN LẬN mới vào mô phỏng của fraud_sim.py.

  Kiểu A (cũ, fraud_sim.tamper_hist): "nâng điểm" — f × n_thi thí sinh dưới 8 điểm được cộng Δ ~ U(1, Δmax).
                                      Phổ điểm DỊCH LÊN phía điểm cao.
  Kiểu B (mới):                       "dồn điểm qua ngưỡng" — f × n_thi thí sinh có điểm trong [ngưỡng − rộng, ngưỡng)
                                      được đẩy lên ĐÚNG ô điểm ngưỡng (mặc định 5,0–5,2). Phổ điểm có ĐỈNH NHỌN ở ngưỡng.
  Kiểu C (mới):                       "hỗn hợp" — một nửa đơn vị gian lận theo kiểu A, nửa kia theo kiểu B.
                                      Các ca gian lận không còn lệch theo cùng một hướng.

Cùng cách tính đặc trưng như fraud_sim.World (17 đặc trưng, chuẩn hoá theo dữ liệu gốc).
"""
import numpy as np, pandas as pd
from fraud_sim import World, F, YEARS_MAIN, tamper_hist

def bunch_hist(counts, rng, f, threshold=5.0, rong=2.0, width=0.2):
    """Kiểu B: lấy f·tổng thí sinh trong [threshold − rong, threshold) và dồn vào ô điểm bắt đầu tại threshold."""
    c = np.rint(counts).astype(np.int64); nb = len(c)
    lo, hi = int(round((threshold - rong) / width)), int(round(threshold / width))   # các ô ứng viên [lo, hi)
    cand = c[lo:hi]; m = min(int(round(f * c.sum())), int(cand.sum()))
    if m <= 0: return c.astype(float)
    take = rng.multivariate_hypergeometric(cand, m)
    out = c.copy(); out[lo:hi] -= take; out[min(hi, nb - 1)] += m
    return out.astype(float)

class WorldB(World):
    def tampered_kind(self, kind, f, param):
        """kind 'A': param = Δmax (dùng lại World.tampered). kind 'B': param = độ rộng cửa sổ dưới ngưỡng 5,0."""
        if kind == 'A': return self.tampered(f, param)
        key = f'B_f{f}_r{param}'
        if key in self.store: return self.store[key]
        df = self.df_all; rng = np.random.default_rng([self.seed, 7, int(f * 1000), int(param * 100)])
        raw = df[self.bins].values.astype(float); n = df['n_thi'].values
        D = raw / np.where(raw.sum(1, keepdims=True) > 0, raw.sum(1, keepdims=True), 1)
        main = df.nam.isin(YEARS_MAIN).values; newc = raw.copy()
        for i in np.where(main)[0]: newc[i] = bunch_hist(D[i] * n[i], rng, f, rong=param)
        dfm = df.copy(); dfm[self.bins] = newc
        fm, _ = F.finalize_relative(F.compute_all_features(dfm, ref_override=self.ref), self.mats['rel_stats'])
        fm = fm[fm.nam.isin(YEARS_MAIN)].reset_index(drop=True)
        X = np.nan_to_num(self.mats['scaler'].transform(fm[F.ALL_FEATURE_COLS]), nan=0.0)
        X = pd.DataFrame(X, columns=F.ALL_FEATURE_COLS)[self.cols].values.astype(np.float32)
        self.store[key] = X; np.savez_compressed(self.cache, **self.store)
        return X

    def sample_kind(self, pi, kinds, rng, exclude_flagged=True):
        """kinds: danh sách (kind, f, param). Một kiểu -> mọi ca gian lận cùng kiểu; hai kiểu -> chia đôi ngẫu nhiên.
        Trả X, y, nhãn kiểu của từng ca (0 = bình thường, 1.. = chỉ số kiểu)."""
        N = len(self.X_clean); ok = np.ones(N, bool)
        if exclude_flagged: ok &= ~self.meta.thieu_du_lieu.values
        idx = np.where(ok)[0]; nf = max(2, int(round(pi * len(idx))))
        fr = rng.choice(idx, nf, replace=False); groups = np.array_split(rng.permutation(fr), len(kinds))
        y = np.zeros(N, int); kind_lab = np.zeros(N, int); X = self.X_clean.copy()
        for j, (g, (kind, f, param)) in enumerate(zip(groups, kinds)):
            y[g] = 1; kind_lab[g] = j + 1; X[g] = self.tampered_kind(kind, f, param)[g]
        return X[idx], y[idx], kind_lab[idx]
