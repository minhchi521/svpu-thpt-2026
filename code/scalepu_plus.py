# -*- coding: utf-8 -*-
"""scalepu_plus.py — các vòng cải tiến ScalePU của đề tài (v8). Xem CAI_TIEN_SCALEPU.md để biết từng vòng.

Mọi biến thể đều giữ LÕI của ScalePU: rủi ro PU (Eq. 1) + phạt phương sai Ω_var (Eq. 10) + số hạng hình học (Eq. 14–15).
Các vòng chỉ thay đổi: kiến trúc bộ chấm điểm, trọng số số hạng không nhãn, cách dùng nhãn, và cách tổng hợp.
"""
import numpy as np, torch, torch.nn as nn
from scipy.stats import rankdata
from sklearn.ensemble import IsolationForest
from pu_models2026 import loss_sig, isolation_forest

def _rank(s): return rankdata(s) / len(s)

class Lin(nn.Module):
    """Bộ chấm điểm tuyến tính: f(x) = wᵀx + b; 'biểu diễn' cho số hạng hình học là chính x."""
    def __init__(self, d): super().__init__(); self.f = nn.Linear(d, 1)
    def forward(self, x): return self.f(x).squeeze(-1), x

class MLP(nn.Module):
    def __init__(self, d, hid=64, rep=32):
        super().__init__(); self.h = nn.Sequential(nn.Linear(d, hid), nn.ReLU(), nn.Linear(hid, rep), nn.ReLU()); self.f = nn.Linear(rep, 1)
    def forward(self, x): z = self.h(x); return self.f(z).squeeze(-1), z

def fit_scalepu(X, P_idx, U_idx, pi, arch='lin', uw=None, pw=None, lam=0.5, gam=0.1, beta=1.0, margin=1.0, sigma=1.0,
                epochs=30, lr=1e-2, wd=1e-3, bu=256, seed=0, init=None, l2_to_init=0.0):
    """Một lần huấn luyện ScalePU trên tập dương P_idx và tập không nhãn U_idx (cho phép trọng số uw trên U, pw trên P)."""
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    Xt = torch.as_tensor(X, dtype=torch.float32); d = Xt.shape[1]
    P, U = Xt[P_idx], Xt[U_idx]; nP, nU = len(P_idx), len(U_idx)
    UW = None if uw is None else torch.as_tensor(uw, dtype=torch.float32)
    PW = None if pw is None else torch.as_tensor(pw, dtype=torch.float32)
    net = Lin(d) if arch == 'lin' else MLP(d)
    w0 = None
    if init is not None and arch == 'lin':                       # khởi tạo theo hướng nguyên mẫu (trung tâm dương − trung tâm không nhãn)
        w0 = torch.as_tensor(init, dtype=torch.float32)
        with torch.no_grad(): net.f.weight.copy_(w0[None]); net.f.bias.fill_(-(Xt @ w0).mean())
    if arch == 'lin': opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=wd)
    else: opt = torch.optim.Adam([{'params': net.h.parameters(), 'weight_decay': 0.0}, {'params': net.f.parameters(), 'weight_decay': wd}], lr=lr)
    bp = max(1, min(nP, 32)); steps = max(1, nU // bu)
    for ep in range(epochs):
        perm = rng.permutation(nU)
        for s in range(steps):
            sel = perm[s * bu:(s + 1) * bu]; psel = rng.choice(nP, bp, replace=(nP < bp))
            fP, hP = net(P[psel]); fU, hU = net(U[sel])
            g = loss_sig(fP) - loss_sig(-fP)
            if PW is not None: pwb = PW[psel]; gm = (pwb * g).sum() / pwb.sum()
            else: gm = g.mean()
            if UW is None: Ru = loss_sig(-fU).mean()
            else: bw = UW[sel]; Ru = (bw * loss_sig(-fU)).sum() / bw.sum().clamp(min=1e-6)
            loss = Ru + pi * gm + lam * pi * ((g - gm) ** 2).mean()
            cP = hP.mean(0, keepdim=True); comp = ((hP - cP) ** 2).sum(1).mean(); d2 = ((hU - cP) ** 2).sum(1)
            loss = loss + gam * (comp + beta * ((1 - torch.exp(-d2 / sigma ** 2)) * torch.clamp(margin - d2, min=0)).mean())
            if w0 is not None and l2_to_init > 0:                 # kéo trọng số về gần hướng nguyên mẫu
                loss = loss + l2_to_init * ((net.f.weight[0] - w0) ** 2).sum()
            opt.zero_grad(); loss.backward(); opt.step()
    net.eval()
    with torch.no_grad(): return net(Xt)[0].numpy()

def aw_weights(ifs, power=4.0): return 1.0 - _rank(ifs) ** power

def proto_dir(X, P_idx, U_idx, uw=None):
    """Hướng nguyên mẫu: trung tâm các dương có nhãn − trung tâm (có trọng số) của tập không nhãn, chuẩn hoá độ dài 1."""
    mu_u = X[U_idx].mean(0) if uw is None else (uw[:, None] * X[U_idx]).sum(0) / uw.sum()
    v = X[P_idx].mean(0) - mu_u; return v / (np.linalg.norm(v) + 1e-9)

# ═════════════ Các phiên bản đã CỐ ĐỊNH (chọn trên thế giới phát triển, hạt giống 3031) ═════════════
PI = 0.05
def _prep(X, pos, seed):
    U = np.setdiff1d(np.arange(len(X)), pos); uw = aw_weights(isolation_forest(X, seed)); return U, uw

def v0_scalepu(X, pos, seed=0):
    """V0 — ScalePU bài gốc (MLP, 100 epoch)."""
    from pu_models2026 import scalepu; return scalepu(X, pos, PI, seed)

def v1_aw(X, pos, seed=0):
    """V1 — (v7) + trọng số AW theo Isolation Forest + đặc trưng |x| + dừng ở 30 epoch. Vẫn MLP."""
    from pu_models2026 import scalepu_aw; return scalepu_aw(X, pos, PI, seed, absx=True, epochs=30)

def v2_tuyen_tinh(X, pos, seed=0):
    """V2 — thay MLP bằng bộ chấm điểm TUYẾN TÍNH, bỏ |x| (giữ AW, 30 epoch)."""
    U, uw = _prep(X, pos, seed); return fit_scalepu(X, pos, U, PI, arch='lin', uw=uw[U], seed=seed)

def v3_phat_manh(X, pos, seed=0):
    """V3 — V2 + phạt L2 mạnh (weight decay 0,1) để trọng số không chạy theo 3 điểm dương."""
    U, uw = _prep(X, pos, seed); return fit_scalepu(X, pos, U, PI, arch='lin', uw=uw[U], seed=seed, wd=0.1)

def v4_nguyen_mau(X, pos, seed=0):
    """V4 — V2 + khởi tạo trọng số theo HƯỚNG NGUYÊN MẪU (trung tâm dương − trung tâm không nhãn có trọng số AW)
    và phạt L2 kéo trọng số về hướng đó (λ = 1). Đây là bản cuối."""
    U, uw = _prep(X, pos, seed); v = proto_dir(X, pos, U, uw[U])
    return fit_scalepu(X, pos, U, PI, arch='lin', uw=uw[U], seed=seed, init=v, l2_to_init=1.0)

def chi_nguyen_mau(X, pos, seed=0):
    """Phép thử tách riêng: chỉ chấm điểm theo hướng nguyên mẫu, KHÔNG huấn luyện ScalePU."""
    U, uw = _prep(X, pos, seed); return X @ proto_dir(X, pos, U, uw[U])

PHIEN_BAN = {'V0 ScalePU goc': v0_scalepu, 'V1 +AW+|x|+30ep': v1_aw, 'V2 tuyen tinh': v2_tuyen_tinh,
             'V3 +phat L2 manh': v3_phat_manh, 'V4 +huong nguyen mau (ban cuoi)': v4_nguyen_mau, 'Chi nguyen mau (tach rieng)': chi_nguyen_mau}
