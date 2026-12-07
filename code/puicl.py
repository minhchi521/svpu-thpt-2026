# -*- coding: utf-8 -*-
"""puicl.py — Cài đặt lại PUICL THEO MÔ TẢ CÔNG BỐ.
S. Liu, Y. Chang, M. Cheng, Q. Tian, P. Li, "In-Context Positive-Unlabeled Learning", arXiv:2605.05591 (05/2026).

PHẠM VI TRUNG THỰC
  * Kiến trúc (Mục 3): đúng cấu hình công bố e=128, L=6, 8 đầu chú ý, e_ff=256, bộ giải mã 2 lớp ẩn 256; kiểm tra tổng tham số = 1.226.882 ≈ "1,23 M".
  * Prior SCM (Mục 2) và giáo trình huấn luyện (Mục 4.1): cài theo văn bản. Các chi tiết bài KHÔNG nêu (độ lệch chuẩn khởi tạo σ_init,
    số nút ngoại sinh k, tham số lựa chọn nút nhân quả) là GIẢ ĐỊNH của mình, ghi rõ trong mã.
  * Mã chính thức của tác giả (anonymous.4open.science/r/puicl-58B1) và trọng số huấn luyện sẵn: mình KHÔNG truy cập được.
    Bài báo huấn luyện 100.000 bước ≈ 15 giờ trên 2×H100; bản mình chạy ở đây chỉ để KIỂM TRA CƠ CHẾ chạy đúng, KHÔNG phải mô hình đã huấn luyện đủ.
    Mọi con số PUICL chỉ có giá trị khi nạp trọng số công bố hoặc chạy đủ giáo trình trên GPU.
"""
import math, copy, numpy as np, torch, torch.nn as nn, torch.nn.functional as Fn

# ═══════════════ Prior: SCM ngẫu nhiên (Mục 2) ═══════════════
ACTS = {'tanh': torch.tanh, 'relu': torch.relu, 'gelu': Fn.gelu, 'identity': lambda x: x, 'sign': torch.sign,
        'heaviside': lambda x: (x > 0).float(), 'rbf': lambda x: torch.exp(-x ** 2), 'sin': torch.sin,
        'square': lambda x: x ** 2, 'abs': torch.abs}
ACT_NAMES = list(ACTS)

def _standardize_clip(a):
    return ((a - a.mean(0, keepdim=True)) / (a.std(0, keepdim=True) + 1e-8)).clamp(-20, 20)

def gen_labeled_dataset(g, n, d, pi, causal, noise, uniform_input=False):
    """Một bộ dữ liệu có nhãn đầy đủ từ SCM = MLP khởi tạo ngẫu nhiên (Mục 2.1–2.2). Trả X (n,d), y (n,) với y=1 là DƯƠNG.
    Nhãn: top ⌈π n⌉ điểm tiềm ẩn là ÂM (đúng văn bản)."""
    Lg = int(torch.randint(4, 13, (1,), generator=g)); h = int(torch.randint(12, 37, (1,), generator=g))
    k = d if (not causal) else int(torch.randint(max(2, d // 2), d + 3, (1,), generator=g))   # giả định: bài không nêu k
    u = (torch.rand(n, k, generator=g) if uniform_input else torch.randn(n, k, generator=g))
    def W(i, o): return torch.randn(i, o, generator=g) / math.sqrt(i)                          # giả định σ_init = 1/sqrt(fan_in)
    acts = [ACTS[ACT_NAMES[int(torch.randint(0, 10, (1,), generator=g))]] for _ in range(Lg)]
    hs = [u @ W(k, h)]                                                                          # h^(0) = W0 u
    for l in range(1, Lg):
        hs.append(acts[l](hs[-1]) @ W(h, h) + noise * torch.randn(n, h, generator=g))
    if not causal:
        feats_from_u = bool(torch.rand(1, generator=g) < 0.3) and d == k
        x = u.clone() if feats_from_u else hs[-1] @ W(h, d)
        s = hs[-1] @ W(h, 1)
    else:
        pool = torch.cat(hs[1:], 1)                                                              # (Lg-1)·h nút nội sinh
        blocks = pool.shape[1] // h; first = bool(torch.rand(1, generator=g) < 0.5)
        lo = 0 if first else (blocks - 1) * h
        li = lo + int(torch.randint(0, h, (1,), generator=g)); s = pool[:, li:li + 1]
        rest = [j for j in range(pool.shape[1]) if j != li]
        if bool(torch.rand(1, generator=g) < 0.5):                                               # lân cận quanh nút nhãn
            rest.sort(key=lambda j: abs(j - li)); sel = rest[:d]
        else:
            sel = [rest[i] for i in torch.randperm(len(rest), generator=g)[:d].tolist()]
        sel = (sel + rest)[:d]; x = pool[:, sel]
    x = _standardize_clip(x); s = _standardize_clip(s).squeeze(1)
    n_neg = int(math.ceil(pi * n)); order = torch.argsort(s, descending=True)
    y = torch.ones(n); y[order[:n_neg]] = 0
    return x, y

def make_pu_instance(g, d, P, eta, pi, causal, noise, uniform_input=False):
    """Mục 2.3: dựng bộ PU. Trả X_lab (P,d), X_unl (n_u,d), y_unl (n_u) (1 = dương, chỉ dùng tính mất mát)."""
    n_tr = int(math.ceil(P / (1 - pi))); n_u = int(math.ceil(P * eta))
    n_pos_u = int(round((1 - pi) * n_u)); n_neg_u = n_u - n_pos_u
    n_neg_tr = n_tr - P
    n = n_tr + n_u + 8
    for _ in range(6):                                                                           # sinh đủ mẫu mỗi lớp
        x, y = gen_labeled_dataset(g, n, d, pi, causal, noise, uniform_input)
        pos = torch.where(y == 1)[0]; neg = torch.where(y == 0)[0]
        pos = pos[torch.randperm(len(pos), generator=g)]; neg = neg[torch.randperm(len(neg), generator=g)]
        if len(pos) >= P + n_pos_u and len(neg) >= n_neg_u: break
        n = int(n * 1.6)
    pos_ok = len(pos) >= P + n_pos_u and len(neg) >= n_neg_u
    if not pos_ok: return None
    xl = x[pos[:P]]; ui = torch.cat([pos[P:P + n_pos_u], neg[:n_neg_u]])
    perm = torch.randperm(len(ui), generator=g)
    return xl, x[ui[perm]], y[ui[perm]]

# ═══════════════ Mô hình (Mục 3) ═══════════════
class Block(nn.Module):
    def __init__(self, e=128, heads=8, ff=256):
        super().__init__()
        self.row = nn.MultiheadAttention(e, heads, batch_first=True); self.ln1 = nn.LayerNorm(e)
        self.col = nn.MultiheadAttention(e, heads, batch_first=True); self.ln2 = nn.LayerNorm(e)
        self.w1 = nn.Linear(e, ff); self.w2 = nn.Linear(ff, e); self.ln3 = nn.LayerNorm(e)
    def forward(self, H):                       # H: (B, n, c, e)  c = d+1 cột (d đặc trưng + cột nhãn)
        B, n, c, e = H.shape
        r = H.reshape(B * n, c, e); r = self.ln1(r + self.row(r, r, r, need_weights=False)[0]); H = r.reshape(B, n, c, e)
        k = H.permute(0, 2, 1, 3).reshape(B * c, n, e)                      # chú ý giữa các hàng, KHÔNG mặt nạ
        k = self.ln2(k + self.col(k, k, k, need_weights=False)[0]); H = k.reshape(B, c, n, e).permute(0, 2, 1, 3)
        return self.ln3(H + self.w2(Fn.gelu(self.w1(H))))

class PUICL(nn.Module):
    def __init__(self, e=128, L=6, heads=8, ff=256, dec=256):
        super().__init__()
        self.fx = nn.Linear(1, e); self.fy = nn.Linear(1, e); self.unl = nn.Parameter(torch.randn(e) * 0.02)
        self.blocks = nn.ModuleList([Block(e, heads, ff) for _ in range(L)])
        self.dec = nn.Sequential(nn.Linear(e, dec), nn.GELU(), nn.Linear(dec, 2))
    def forward(self, Xl, Xu):
        """Xl: (B,P,d) dương có nhãn; Xu: (B,n_u,d) không nhãn. Trả logits (B,n_u,2) [dương, âm]."""
        B, P, d = Xl.shape; nu = Xu.shape[1]
        mu = Xl.mean(1, keepdim=True); sd = Xl.std(1, keepdim=True, unbiased=False) + 1e-6          # chuẩn hóa CHỈ từ dương có nhãn
        X = torch.cat([Xl, Xu], 1); X = ((X - mu) / sd).clamp(-100, 100)
        Hx = self.fx(X.unsqueeze(-1))                                                               # (B,n,d,e)
        Hy = torch.cat([self.fy(torch.ones(B, P, 1, device=Xl.device)), self.unl.expand(B, nu, -1)], 1).unsqueeze(2)   # [v7] sửa: tạo trên cùng thiết bị (trước đây lỗi khi chạy GPU)   # cột nhãn: dương=1, còn lại = token học được
        H = torch.cat([Hx, Hy], 2)
        for b in self.blocks: H = b(H)
        return self.dec(H[:, P:, -1, :])

def n_params(m): return sum(p.numel() for p in m.parameters())

@torch.no_grad()
def predict_proba(model, Xl, Xu, chunk=400):
    """Điểm P(y=+|x) cho các hàng không nhãn. Cụm hóa theo `chunk` hàng/lần vì phạm vi huấn luyện công bố là n_u ≲ 600."""
    model.eval(); dev = next(model.parameters()).device
    Xl = torch.as_tensor(Xl, dtype=torch.float32, device=dev); Xu = torch.as_tensor(Xu, dtype=torch.float32, device=dev); out = []
    for i in range(0, len(Xu), chunk):
        lg = model(Xl[None], Xu[i:i + chunk][None])[0]; out.append(torch.softmax(lg, -1)[:, 0])
    return torch.cat(out).cpu().numpy()

# ═══════════════ Huấn luyện (Mục 4.1) ═══════════════
def lr_at(step, total1, peak=1.6e-4, floor=1.6e-5, warm=4000, power=1.5, phase2_scale=0.25):
    if step < total1:                                                                              # pha 1
        if step < warm: return peak * (step + 1) / warm
        fr = (step - warm) / max(1, total1 - warm); return floor + (peak - floor) * (1 - fr) ** power
    pk, fl = peak * phase2_scale, floor * phase2_scale; w = 2000                                    # pha 2: lr/4, khởi động 2.000 bước
    s = step - total1; return pk * (s + 1) / w if s < w else fl + (pk - fl) * max(0.0, 1 - (s - w) / 25000) ** power

def train(steps_per_stage=750, n_stages=100, tail_steps=25000, batch=24, P_range=(100, 300), d_range=(5, 20),
          seed=0, log_every=50, max_steps=None, size_scale=1.0, device='cpu'):
    """size_scale<1 thu nhỏ P và d để chạy thử trên CPU. size_scale=1, batch=24 (×2 GPU), steps 750×100+25.000 = ĐÚNG công bố."""
    torch.manual_seed(seed); g = torch.Generator().manual_seed(seed); rng = np.random.default_rng(seed)
    model = PUICL().to(device); ema = copy.deepcopy(model)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, betas=(0.9, 0.95), weight_decay=1e-4)
    use_amp = bool(amp) and str(device).startswith('cuda')
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)
    total1 = steps_per_stage * n_stages; total = total1 + tail_steps; step = 0; hist = []
    while step < total and (max_steps is None or step < max_steps):
        st = min(n_stages - 1, step // steps_per_stage) if step < total1 else n_stages - 1; fr = st / max(1, n_stages - 1)
        eta = rng.uniform(1 - 0.5 * fr, 1 + 1.0 * fr); pi = rng.uniform(0.5 - 0.4 * fr, 0.5 + 0.4 * fr)
        p_causal = (st + 1) / (2 * n_stages) if step < total1 else 0.5
        d = int(rng.integers(max(2, int(d_range[0] * size_scale)), max(3, int(d_range[1] * size_scale)) + 1))
        P = int(rng.integers(max(8, int(P_range[0] * size_scale)), max(9, int(P_range[1] * size_scale)) + 1))
        noise = float(rng.choice([0.005, 0.01, 0.02])); causal = bool(rng.random() < p_causal); uni = bool(rng.random() < 0.5)
        XL, XU, YU = [], [], []
        while len(XL) < batch:
            inst = make_pu_instance(g, d, P, eta, pi, causal, noise, uni)
            if inst is None: continue
            XL.append(inst[0]); XU.append(inst[1]); YU.append(inst[2])
        XL, XU, YU = torch.stack(XL).to(device), torch.stack(XU).to(device), torch.stack(YU).to(device)
        for gp in opt.param_groups: gp['lr'] = lr_at(step, total1)
        model.train(); logits = model(XL, XU)
        loss = Fn.cross_entropy(logits.reshape(-1, 2), (1 - YU).long().reshape(-1))                 # lớp 0 = dương
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        with torch.no_grad():
            for pe, pm in zip(ema.parameters(), model.parameters()): pe.mul_(0.95).add_(pm, alpha=0.05)   # EMA 0,95
        hist.append(float(loss.detach())); step += 1
        if log_every and step % log_every == 0: print(f'bước {step}  loss {np.mean(hist[-log_every:]):.4f}  (d={d}, P={P}, π={pi:.2f}, η={eta:.2f})', flush=True)
    return ema, hist

def train_resumable(ckpt, steps_per_stage=150, n_stages=100, tail_steps=5000, batch=24, P_range=(100, 300), d_range=(5, 20),
                    seed=0, log_every=200, save_every=500, time_budget=None, size_scale=1.0, device=None,
                    max_rows=6000, amp=True):
    """[v7] Huấn luyện CHẠY TIẾP ĐƯỢC (lưu trạng thái vào `ckpt`, ví dụ trên Google Drive) để chạy qua nhiều phiên Colab.
    Mặc định là giáo trình RÚT GỌN: 150×100 + 5.000 = 20.000 bước (bài công bố: 750×100 + 25.000 = 100.000 bước).
    Cùng hình dạng giáo trình (η, π, tỷ lệ nhân quả tăng dần theo giai đoạn; lr pha 1 rồi pha 2) nhưng ngắn hơn 5 lần.
    [v8.1] Tiết kiệm bộ nhớ GPU: chia mỗi lô thành các lô con có tổng số hàng ≤ max_rows rồi cộng dồn gradient
    (tương đương một lô đầy đủ), và tính ở fp16 (amp) trên GPU. Trên T4 16 GB dùng khoảng 3–6 GB.
    Trả (ema, hist, xong?)."""
    import os, time as _t, pathlib
    device = device or ('cuda' if torch.cuda.is_available() else 'cpu'); t0 = _t.time()
    model = PUICL().to(device); ema = copy.deepcopy(model)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, betas=(0.9, 0.95), weight_decay=1e-4)
    use_amp = bool(amp) and str(device).startswith('cuda')
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)
    total1 = steps_per_stage * n_stages; total = total1 + tail_steps; step = 0; hist = []
    g = torch.Generator().manual_seed(seed); rng = np.random.default_rng(seed); torch.manual_seed(seed)
    ck = pathlib.Path(ckpt)
    if ck.exists():
        S = torch.load(ck, map_location=device, weights_only=False)
        model.load_state_dict(S['model']); ema.load_state_dict(S['ema']); opt.load_state_dict(S['opt'])
        step, hist = S['step'], S['hist']; g.set_state(S['g']); rng.bit_generator.state = S['rng']; torch.set_rng_state(S['torch'])
        if use_amp and 'scaler' in S: scaler.load_state_dict(S['scaler'])
        print(f'Chạy tiếp từ bước {step}/{total}', flush=True)
    def save():
        tmp = ck.with_suffix('.tmp')
        torch.save(dict(model=model.state_dict(), ema=ema.state_dict(), opt=opt.state_dict(), step=step, hist=hist,
                        g=g.get_state(), rng=rng.bit_generator.state, torch=torch.get_rng_state(), total=total,
                        scaler=scaler.state_dict()), tmp)
        os.replace(tmp, ck)
    while step < total:
        if time_budget and _t.time() - t0 > time_budget: save(); print(f'Hết ngân sách thời gian ở bước {step}; chạy lại để tiếp tục', flush=True); return ema, hist, False
        st = min(n_stages - 1, step // steps_per_stage) if step < total1 else n_stages - 1; fr = st / max(1, n_stages - 1)
        eta = rng.uniform(1 - 0.5 * fr, 1 + 1.0 * fr); pi = rng.uniform(0.5 - 0.4 * fr, 0.5 + 0.4 * fr)
        p_causal = (st + 1) / (2 * n_stages) if step < total1 else 0.5
        d = int(rng.integers(max(2, int(d_range[0] * size_scale)), max(3, int(d_range[1] * size_scale)) + 1))
        P = int(rng.integers(max(8, int(P_range[0] * size_scale)), max(9, int(P_range[1] * size_scale)) + 1))
        noise = float(rng.choice([0.005, 0.01, 0.02])); causal = bool(rng.random() < p_causal); uni = bool(rng.random() < 0.5)
        XL, XU, YU = [], [], []
        while len(XL) < batch:
            inst = make_pu_instance(g, d, P, eta, pi, causal, noise, uni)
            if inst is None: continue
            XL.append(inst[0]); XU.append(inst[1]); YU.append(inst[2])
        XL, XU, YU = torch.stack(XL), torch.stack(XU), torch.stack(YU)
        warm = max(1, int(4000 * total1 / 75000))                                                   # khởi động co theo độ dài giáo trình
        for gp in opt.param_groups: gp['lr'] = lr_at(step, total1, warm=warm)
        model.train(); opt.zero_grad(set_to_none=True)
        rows = XL.shape[1] + XU.shape[1]; mb = max(1, min(batch, max_rows // rows)); loss_sum = 0.0
        for i0 in range(0, batch, mb):                                                              # lô con, cộng dồn gradient
            xl, xu, yu = XL[i0:i0 + mb].to(device), XU[i0:i0 + mb].to(device), YU[i0:i0 + mb].to(device)
            with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=use_amp):
                logits = model(xl, xu)
            l = Fn.cross_entropy(logits.float().reshape(-1, 2), (1 - yu).long().reshape(-1)) * (len(xl) / batch)
            scaler.scale(l).backward(); loss_sum += float(l.detach())
        scaler.unscale_(opt); nn.utils.clip_grad_norm_(model.parameters(), 1.0); scaler.step(opt); scaler.update()
        loss = torch.tensor(loss_sum)
        with torch.no_grad():
            for pe, pm in zip(ema.parameters(), model.parameters()): pe.mul_(0.95).add_(pm, alpha=0.05)
        hist.append(float(loss.detach())); step += 1
        if log_every and step % log_every == 0: print(f'bước {step}/{total}  loss {np.mean(hist[-log_every:]):.4f}  ({_t.time()-t0:.0f}s)', flush=True)
        if save_every and step % save_every == 0: save()
    save(); return ema, hist, True

def load_ema(ckpt, device='cpu'):
    """Nạp mô hình EMA từ tệp checkpoint của train_resumable, hoặc từ state_dict thuần (trọng số công bố, nếu có)."""
    S = torch.load(ckpt, map_location=device, weights_only=False); m = PUICL().to(device)
    m.load_state_dict(S['ema'] if isinstance(S, dict) and 'ema' in S else S); m.eval(); return m

if __name__ == '__main__':
    m = PUICL(); print('Tổng tham số:', n_params(m), '(công bố ≈ 1,23 M)')
    print('Trong 6 khối:', sum(n_params(b) for b in m.blocks), '| bộ mã hóa:', n_params(m.fx) + n_params(m.fy) + m.unl.numel(), '| bộ giải mã:', n_params(m.dec))
