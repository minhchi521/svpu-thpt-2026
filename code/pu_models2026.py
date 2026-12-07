# -*- coding: utf-8 -*-
"""Các mô hình PU dùng cho so sánh khi ÍT NHÃN.

ScalePU  — cài đặt THEO ĐÚNG Algorithm 1 (Phụ lục H) của
           Y. Dai, X. Li, W. Wang, C. Li, G. Niu, M. Sugiyama, "Positive-Unlabeled Learning with Extreme Scarcity of
           Labeled Positives", ICML 2026, PMLR 306:22509-22527.
           Hàm mất mát: sigmoid; rủi ro PU không chệch (uPU) Eq.(1); Ω_var Eq.(10); Ω_compact Eq.(14); Ω_sep Eq.(15);
           tổng Eq.(16); Adam; trọng số suy giảm áp lên lớp phân loại (Phụ lục G).
           Khác bài gốc (bắt buộc): bài dùng CNN/ResNet cho ảnh, ở đây bộ trích đặc trưng h là MLP vì dữ liệu dạng bảng.
           Bài KHÔNG nêu giá trị margin m và băng thông σ trong phần chính hay Phụ lục G mà mình đọc được → xem như siêu tham số.
           Mã nguồn chính thức của tác giả: mình KHÔNG tìm thấy; đây là cài đặt lại từ thuật toán công bố.
nnPU     — Kiryo et al., NeurIPS 2017 (đường cơ sở chính trong bài ScalePU), cùng mạng và cùng hàm mất mát.
Elkan–Noto — Elkan & Noto, KDD 2008 (xếp hạng = g(x); hằng số c chỉ co giãn nên không đổi AUC).
PU-bagging — Mordelet & Vert, PRL 2014 (mỗi vòng: các dương so với tập con ngẫu nhiên của không nhãn; chấm out-of-bag).
"""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as Fn
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import IsolationForest

# ── hàm mất mát sigmoid ℓ(z) = 1/(1+e^z) ∈ [0,1], L-Lipschitz (Phụ lục E: "sigmoid surrogate loss")
def loss_sig(z): return torch.sigmoid(-z)

class Net(nn.Module):
    def __init__(self, d, hid=64, rep=32):
        super().__init__()
        self.h = nn.Sequential(nn.Linear(d, hid), nn.ReLU(), nn.Linear(hid, rep), nn.ReLU())
        self.f = nn.Linear(rep, 1)
    def forward(self, x):
        z = self.h(x); return self.f(z).squeeze(-1), z

def _fit(X, pos_idx, pi, method, lam=0.5, gam=0.1, beta=1.0, margin=1.0, sigma=1.0, epochs=100, lr=1e-3,
         wd=1e-3, bu=256, seed=0, verbose=False, uw=None):
    """method: 'scalepu' | 'nnpu' | 'upu' | 'puvr' (chỉ phương sai) | 'geo' (chỉ hình học)."""
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    Xt = torch.as_tensor(X, dtype=torch.float32); n, d = Xt.shape
    P = Xt[pos_idx]; nP = len(pos_idx)
    uidx = np.setdiff1d(np.arange(n), pos_idx)            # tập không nhãn = phần còn lại (không chứa dương đã gán nhãn)
    U = Xt[uidx]; nU = len(uidx)
    UW = None if uw is None else torch.as_tensor(np.asarray(uw)[uidx], dtype=torch.float32)   # [MỞ RỘNG, không có trong bài gốc] trọng số cho số hạng không nhãn
    net = Net(d)
    opt = torch.optim.Adam([{'params': net.h.parameters(), 'weight_decay': 0.0},
                            {'params': net.f.parameters(), 'weight_decay': wd}], lr=lr)   # weight decay chỉ trên lớp phân loại
    bp = max(1, min(nP, 32)); steps = max(1, nU // bu)
    use_var = method in ('scalepu', 'puvr'); use_geo = method in ('scalepu', 'geo')
    for ep in range(epochs):
        perm = rng.permutation(nU)
        for s in range(steps):
            sel = perm[s * bu:(s + 1) * bu]; bU = U[sel]; bw = None if UW is None else UW[sel]
            bP = P[rng.choice(nP, bp, replace=(nP < bp))]
            fP, hP = net(bP); fU, hU = net(bU)
            g = loss_sig(fP) - loss_sig(-fP)                          # g_i = ℓ(f) − ℓ(−f)
            Ru_neg = loss_sig(-fU).mean() if bw is None else (bw * loss_sig(-fU)).sum() / bw.sum().clamp(min=1e-6)   # (1/|B_U|) Σ ℓ(−f(x_U))
            if method == 'nnpu':
                Rp_pos = loss_sig(fP).mean(); Rp_neg = loss_sig(-fP).mean()
                neg_risk = Ru_neg - pi * Rp_neg
                if neg_risk.item() < 0:                               # Kiryo 2017, Alg.1 (γ=1, β=0)
                    loss = -neg_risk
                else:
                    loss = pi * Rp_pos + neg_risk
            else:
                loss = Ru_neg + pi * g.mean()                         # R̂_PU, Eq.(1)
                if use_var:                                           # Ω_var = π · mean((g − ḡ)²)  (Alg.1 dòng 10–11)
                    loss = loss + lam * pi * ((g - g.mean()) ** 2).mean()
                if use_geo:
                    cP = hP.mean(0, keepdim=True)                     # nguyên mẫu dương trong lô (dòng 4–5)
                    comp = ((hP - cP) ** 2).sum(1).mean()             # Ω_compact (dòng 13)
                    d2 = ((hU - cP) ** 2).sum(1)
                    w = 1.0 - torch.exp(-d2 / sigma ** 2)             # w_j (dòng 14)
                    sep = (w * torch.clamp(margin - d2, min=0)).mean()  # Ω_sep (dòng 15)
                    loss = loss + gam * (comp + beta * sep)
            opt.zero_grad(); loss.backward(); opt.step()
        if verbose and ep % 20 == 0: print(ep, float(loss))
    net.eval()
    with torch.no_grad(): sc = net(Xt)[0].numpy()
    return sc

def scalepu(X, pos_idx, pi, seed=0, **kw): return _fit(X, pos_idx, pi, 'scalepu', seed=seed, **kw)
def puvr(X, pos_idx, pi, seed=0, **kw):     return _fit(X, pos_idx, pi, 'puvr', seed=seed, **kw)
def geo_only(X, pos_idx, pi, seed=0, **kw): return _fit(X, pos_idx, pi, 'geo', seed=seed, **kw)
def upu(X, pos_idx, pi, seed=0, **kw):      return _fit(X, pos_idx, pi, 'upu', seed=seed, **kw)
def nnpu(X, pos_idx, pi, seed=0, **kw):     return _fit(X, pos_idx, pi, 'nnpu', seed=seed, **kw)

def scalepu_aw(X, pos_idx, pi, seed=0, power=4.0, absx=False, **kw):
    """[MỞ RỘNG CỦA MÌNH, thăm dò] ScalePU với số hạng không nhãn được GIẢM TRỌNG SỐ ở các điểm bất thường theo Isolation Forest
    (không dùng nhãn): w_j = 1 − r_j^power, r_j = hạng phân vị của điểm IF. Lý do: trong bài toán gian lận, không nhãn chứa dương ẩn
    nằm ở đuôi bất thường; số hạng ℓ(−f) đang đẩy chính chúng về phía âm. Không còn là ước lượng không chệch của rủi ro PU."""
    from scipy.stats import rankdata
    r = rankdata(isolation_forest(X, seed)) / len(X); w = 1.0 - r ** power
    return _fit(np.abs(X) if absx else X, pos_idx, pi, 'scalepu', seed=seed, uw=w, **kw)

def elkan_noto(X, pos_idx, seed=0):
    """Huấn luyện g(x)=P(s=1|x) (dương đã gán nhãn so với phần còn lại). Điểm = g(x) (chia c không đổi thứ hạng)."""
    s = np.zeros(len(X), int); s[pos_idx] = 1
    clf = LogisticRegression(max_iter=2000, class_weight='balanced', random_state=seed).fit(X, s)
    return clf.decision_function(X)

def pu_bagging(X, pos_idx, T=50, seed=0, k_min=10):
    """Mordelet–Vert: mỗi vòng lấy K phần tử không nhãn làm âm tạm thời (K = max(|P|, k_min)), chấm các phần tử CHƯA được chọn."""
    rng = np.random.default_rng(seed); n = len(X)
    uidx = np.setdiff1d(np.arange(n), pos_idx); K = min(max(len(pos_idx), k_min), len(uidx) // 2)
    acc = np.zeros(n); cnt = np.zeros(n)
    for t in range(T):
        sub = rng.choice(uidx, K, replace=False)
        y = np.r_[np.ones(len(pos_idx)), np.zeros(K)]
        Xt = np.vstack([X[pos_idx], X[sub]])
        clf = LogisticRegression(max_iter=1000, class_weight='balanced', random_state=t).fit(Xt, y)
        oob = np.setdiff1d(uidx, sub); sc = clf.decision_function(X[oob])
        acc[oob] += sc; cnt[oob] += 1
    out = np.where(cnt > 0, acc / np.maximum(cnt, 1), 0.0)
    out[pos_idx] = out[uidx].max()
    return out

def isolation_forest(X, seed=0):
    return -IsolationForest(n_estimators=300, random_state=seed).fit(X).score_samples(X)
