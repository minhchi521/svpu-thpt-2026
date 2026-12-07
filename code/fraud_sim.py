# -*- coding: utf-8 -*-
"""fraud_sim.py — Mô phỏng GIAN LẬN CÓ NHÃN THẬT ở mức phổ điểm để so sánh các mô hình PU khi ít nhãn.

Ý tưởng: lấy phổ điểm (tỉnh × môn × năm) sẵn có làm tập "BÌNH THƯỜNG" (giả định, không khẳng định là sạch tuyệt đối).
Tập "GIAN LẬN" được tạo bằng cách nâng điểm một phần thí sinh của chính phổ điểm đó:
  chọn ngẫu nhiên không hoàn lại  f × n_thi  thí sinh từ nhóm dưới 8 điểm và cộng Δ ~ U(1, Δmax) điểm (cắt ở 10).
Mọi kết luận từ thí nghiệm này là kết luận về HÀNH VI CỦA MÔ HÌNH trên dữ liệu mô phỏng có nhãn đúng,
không phải bằng chứng gian lận thật.

Đặc trưng: đúng 17 đặc trưng PU của đề tài (features.PU_FEATURE_COLS), tham chiếu quốc gia và thống kê tương đối
lấy từ dữ liệu GỐC (sạch) nên đặc trưng của một đơn vị chỉ phụ thuộc phổ điểm của chính nó.
"""
import os, sys, pathlib, numpy as np, pandas as pd

# Thư mục src của mã đề tài (chứa features.py, lopo.py, data_prep.py). Đặt biến môi trường EXAM_SRC khi chạy trên Colab.
SRC = pathlib.Path(os.environ.get('EXAM_SRC', '/home/claude/up2/code1/exam_anomaly_code/exam_anomaly_code/exam_anomaly_code/code/src'))
sys.path.insert(0, str(SRC))
import features as F
from config import YEARS_MAIN
import lopo as L
from data_prep import load_pho_diem

def tamper_hist(counts, rng, f, delta_max, width=0.2, cap_score=8.0, delta_min=1.0):
    """counts: (50,) số thí sinh mỗi bin. Trả bản đã nâng điểm (cùng tổng)."""
    nb = len(counts); c = np.rint(counts).astype(np.int64)
    cap_bin = int(round(cap_score / width))                  # bin 0..cap_bin-1 là dưới 8 điểm
    cand = c[:cap_bin]; n_c = int(cand.sum())
    m = min(int(round(f * c.sum())), n_c)
    if m <= 0: return c.astype(float)
    take = rng.multivariate_hypergeometric(cand, m)           # mỗi bin lấy bao nhiêu người (không hoàn lại)
    out = c.copy(); out[:cap_bin] -= take
    src_bins = np.repeat(np.arange(cap_bin), take)
    delta = rng.uniform(delta_min, delta_max, size=m)
    dst = np.minimum(src_bins + np.rint(delta / width).astype(int), nb - 1)   # cắt ở 10 điểm
    np.add.at(out, dst, 1)
    return out.astype(float)

class World:
    """Giữ ma trận đặc trưng sạch và các bản 'bị nâng điểm' cho từng cấu hình (f, Δmax)."""
    def __init__(self, cache=os.environ.get('EXAM_SIM_CACHE', '/home/claude/work/sim_cache.npz'), seed=0):
        self.cache = pathlib.Path(cache)
        df_all = load_pho_diem(include_ref=True).reset_index(drop=True)
        self.mats = L.build_matrices(df_all)
        self.meta = self.mats['meta'].reset_index(drop=True)
        self.cols = F.PU_FEATURE_COLS
        self.X_clean = self.mats['fixed'].astype(np.float32)          # 17 đặc trưng, đã chuẩn hóa
        self.df_all = df_all; self.seed = seed
        self.ref = F.compute_reference(df_all)
        self.bins = F._bin_columns(df_all)
        self.store = dict(np.load(self.cache)) if self.cache.exists() else {}

    def tampered(self, f, delta_max):
        key = f'f{f}_d{delta_max}'
        if key in self.store: return self.store[key]
        df = self.df_all; rng = np.random.default_rng([self.seed, int(f * 1000), int(delta_max * 100)])
        raw = df[self.bins].values.astype(float); n = df['n_thi'].values
        D = raw / np.where(raw.sum(1, keepdims=True) > 0, raw.sum(1, keepdims=True), 1)
        main = df.nam.isin(YEARS_MAIN).values
        newc = raw.copy()
        for i in np.where(main)[0]:
            cnt = D[i] * n[i]
            newc[i] = tamper_hist(cnt, rng, f, delta_max)
        dfm = df.copy(); dfm[self.bins] = newc
        fm, _ = F.finalize_relative(F.compute_all_features(dfm, ref_override=self.ref), self.mats['rel_stats'])
        fm = fm[fm.nam.isin(YEARS_MAIN)].reset_index(drop=True)
        X = np.nan_to_num(self.mats['scaler'].transform(fm[F.ALL_FEATURE_COLS]), nan=0.0)
        X = pd.DataFrame(X, columns=F.ALL_FEATURE_COLS)[self.cols].values.astype(np.float32)
        self.store[key] = X; np.savez_compressed(self.cache, **self.store)
        return X

    def sample(self, pi, f, delta_max, rng, exclude_flagged=True):
        """Một 'thế giới' PU: mỗi đơn vị xuất hiện đúng một lần, hoặc bình thường hoặc gian lận. Trả X, y (1 = gian lận)."""
        N = len(self.X_clean); ok = np.ones(N, bool)
        if exclude_flagged: ok &= ~self.meta.thieu_du_lieu.values
        idx = np.where(ok)[0]
        nf = max(2, int(round(pi * len(idx))))
        fr = rng.choice(idx, nf, replace=False)
        y = np.zeros(N, int); y[fr] = 1
        X = self.X_clean.copy(); X[fr] = self.tampered(f, delta_max)[fr]
        return X[idx], y[idx], idx
