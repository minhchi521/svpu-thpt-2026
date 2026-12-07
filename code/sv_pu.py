# -*- coding: utf-8 -*-
"""sv_pu.py — SV-PU: tổ hợp PU TỰ KIỂM ĐỊNH (Self-Validated PU ensemble) cho trường hợp nhãn cực ít (k ≈ 3–10).

Ý tưởng: mỗi "chuyên gia" (Rocchio-AW, PU-bagging, Elkan–Noto, Isolation Forest) chỉ giỏi một kiểu bất thường.
SV-PU tự đánh giá chuyên gia nào hợp với bài toán đang xét, CHỈ dùng k dương đã biết:
  1) Giấu lần lượt từng dương p_j, huấn luyện chuyên gia trên k−1 dương còn lại.
  2) Tính hạng phần trăm r_j của p_j trong tập không nhãn U (r_j = tỉ lệ phần tử U có điểm thấp hơn p_j).
     Dưới SCAR, E[r] = AUC(P|U) = π/2 + (1−π)·AUC(P|N) → hạng của dương bị giấu ước lượng AUC thật (đơn điệu).
  3) Chất lượng q_m = tỉ lệ lần p_j lọt top 5% (ưu tiên đầu danh sách, sát với AP), hoà giải bằng trung bình r_j.
  4) Trọng số w_m ∝ exp((q_m − max q)/τ), τ = 0,1; điểm cuối = Σ w_m · hạng chuẩn hoá của chuyên gia m (huấn luyện trên đủ k dương).
CẤU HÌNH ĐÃ KHOÁ (chọn trên thế giới thăm dò hạt giống 1212 – THPT và 5051 w0–3 – công khai): bể 4 chuyên gia, top 5%, τ = 0,1.
"""
import numpy as np
from scipy.stats import rankdata
import pu_models2026 as M, scalepu_plus as S

CHUYEN_GIA = {
    'Rocchio-AW': lambda X, p, w: S.chi_nguyen_mau(X, p, w),
    'PU-bagging': lambda X, p, w: M.pu_bagging(X, p, seed=w),
    'Elkan-Noto': lambda X, p, w: M.elkan_noto(X, p, w),
    'IF':         lambda X, p, w: M.isolation_forest(X, w),        # không dùng nhãn → không cần giấu
}
TOP, TAU = 0.95, 0.10

def hang_giau(X, pos, w, ten):
    """Vector hạng phần trăm r_j của từng dương khi bị giấu."""
    U = np.setdiff1d(np.arange(len(X)), pos); f = CHUYEN_GIA[ten]; r = []
    s_if = f(X, pos, w) if ten == 'IF' else None
    for j in range(len(pos)):
        s = s_if if ten == 'IF' else f(X, np.delete(pos, j), w)
        r.append((s[U] < s[pos[j]]).mean())
    return np.array(r)

def chat_luong(r, tieu_chi='top'):
    return (r >= TOP).mean() + 1e-3 * r.mean() if tieu_chi == 'top' else r.mean()

def ghep(diem, R, be, tieu_chi='top', tau=TAU):
    """diem: dict tên → điểm (đủ k dương); R: dict tên → vector hạng giấu. tau = 0 → chọn một chuyên gia."""
    q = np.array([chat_luong(R[m], tieu_chi) for m in be])
    wt = (q == q.max()).astype(float) if tau == 0 else np.exp((q - q.max()) / tau); wt /= wt.sum()
    n = len(next(iter(diem.values())))
    return sum(wt[i] * rankdata(diem[m]) / n for i, m in enumerate(be)), dict(zip(be, np.round(wt, 3)))

def sv_pu(X, pos, w=0):
    """Gọi trực tiếp: trả (điểm, trọng số)."""
    be = list(CHUYEN_GIA); diem = {m: CHUYEN_GIA[m](X, pos, w) for m in be}; R = {m: hang_giau(X, pos, w, m) for m in be}
    return ghep(diem, R, be)
