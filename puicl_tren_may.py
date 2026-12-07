# -*- coding: utf-8 -*-
"""puicl_tren_may.py — HUẤN LUYỆN PUICL BẢN MINI TRÊN CPU (máy không có GPU NVIDIA), rồi đưa PUICL vào bảng so sánh v7.

Chạy SAU chay_toan_bo.py (cần các đặc trưng và kết quả v7 đã có trong thư mục kết quả):
    python pu2026_final/puicl_tren_may.py --out ket_qua_chay --gio 3

  --out   thư mục kết quả đã dùng với chay_toan_bo.py (mặc định ket_qua_chay)
  --gio   số giờ tối đa cho lần chạy này (mặc định 3). Hết giờ thì lưu lại; chạy lại đúng lệnh để học tiếp.

Chọn bằng --che-do: mini (mặc định, ~2–3 giờ), vua (~1 ngày), day-du (~3–5 ngày; giống bản chạy trên GPU Colab).
Bản mini: 6.000 bước (50 × 100 giai đoạn + 1.000), lô 8 bài toán, kích thước bài toán × 0,5 (P = 50–150, d = 2–10).
So với bài gốc (100.000 bước, lô 24, P = 100–300, d = 5–20) nhỏ hơn rất nhiều -> kết quả phải gọi là "PUICL (mini CPU)".
Thời gian ước tính trên CPU 4 nhân: khoảng 2–3 giờ.
"""
import argparse, os, sys, pathlib, subprocess, time
ap = argparse.ArgumentParser(); ap.add_argument('--out', default='ket_qua_chay'); ap.add_argument('--gio', type=float, default=3.0)
ap.add_argument('--che-do', choices=['mini', 'vua', 'day-du'], default='mini', help='mini ~2-3 giờ | vua ~1 ngày | day-du ~3-5 ngày (CPU 4 nhân)')
ap.add_argument('--thiet-bi', choices=['auto', 'cpu', 'cuda'], default='auto', help='auto: dùng GPU NVIDIA nếu có')
ap.add_argument('--buoc-thu', type=int, default=0, help=argparse.SUPPRESS)          # chỉ để kiểm tra nhanh script
a = ap.parse_args()
HERE = pathlib.Path(__file__).resolve().parent; PUCODE = HERE / 'code'; OUT = pathlib.Path(a.out).resolve()
src = list((OUT / '_lam_viec' / 'code').rglob('data_prep.py')) if (OUT / '_lam_viec').exists() else []
if not src or not (OUT / 'processed' / 'dac_trung.csv').exists():
    sys.exit(f'Chưa thấy kết quả của chay_toan_bo.py trong {OUT}. Hãy chạy chay_toan_bo.py trước (có thể thêm --bo-qua-v6).')
SRC = src[0].parent
sys.path.insert(0, str(PUCODE))
import torch, numpy as np, puicl
NT = max(1, (os.cpu_count() or 4) // 2) if (os.cpu_count() or 0) >= 4 else (os.cpu_count() or 1)   # số nhân thật (bỏ siêu phân luồng)
torch.set_num_threads(NT)
DEV = ('cuda' if torch.cuda.is_available() else 'cpu') if a.thiet_bi == 'auto' else a.thiet_bi
if DEV == 'cuda': os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
CFG = {'mini':   dict(steps_per_stage=50,  n_stages=100, tail_steps=1000, batch=8,  size_scale=0.5),    # 6.000 bước
       'vua':    dict(steps_per_stage=100, n_stages=100, tail_steps=2000, batch=12, size_scale=0.75),   # 12.000 bước
       'day-du': dict(steps_per_stage=150, n_stages=100, tail_steps=5000, batch=24, size_scale=1.0)}    # 20.000 bước = bản Colab GPU
TEN = {'mini': 'PUICL (mini CPU)', 'vua': 'PUICL (vua CPU)', 'day-du': 'PUICL (rut gon)'}[a.che_do]   # tên theo cấu hình, không theo thiết bị
CK = OUT / f'puicl_ckpt_{a.che_do}.pt'
cfg = CFG[a.che_do]
if a.buoc_thu: cfg = dict(steps_per_stage=max(1, a.buoc_thu // 10), n_stages=10, tail_steps=0, batch=4, size_scale=0.3)
total = cfg['steps_per_stage'] * cfg['n_stages'] + cfg['tail_steps']

print(f'=== 1/3. Huấn luyện PUICL [{a.che_do}] trên {DEV.upper()} ' + (torch.cuda.get_device_name(0) if DEV == 'cuda' else f'({NT} luồng)') + f', {total} bước, tối đa {a.gio} giờ lần này ===', flush=True)
print('Mốc: loss 0,693 là đoán bừa; loss giảm dần xuống dưới mức này nghĩa là mô hình đang học.', flush=True)
ema, hist, xong = puicl.train_resumable(str(CK), **cfg, log_every=100 if not a.buoc_thu else 1, save_every=100 if not a.buoc_thu else 5,
                                        time_budget=a.gio * 3600, device=DEV, max_rows=6000)
print(f'Đã học {len(hist)}/{total} bước. Loss 100 bước gần nhất: {np.mean(hist[-100:]):.4f}', flush=True)
if not xong:
    print('\n>>> CHƯA XONG. Chạy lại ĐÚNG lệnh vừa rồi để học tiếp từ chỗ dừng (tiến độ đã lưu ở', CK, ')'); sys.exit(0)

print('\n=== 2/3. Kiểm tra nhanh trên bài toán tổng hợp (trong phạm vi huấn luyện) ===', flush=True)
from sklearn.metrics import roc_auc_score
m = puicl.load_ema(str(CK), DEV); g = torch.Generator().manual_seed(123); aucs = []
while len(aucs) < 20:
    inst = puicl.make_pu_instance(g, d=6, P=100, eta=1.5, pi=0.5, causal=False, noise=0.01)
    if inst is None: continue
    xl, xu, yu = inst; aucs.append(roc_auc_score(yu.numpy(), puicl.predict_proba(m, xl.numpy(), xu.numpy())))
pass
print(f'AUC trung bình trên 20 bài toán tổng hợp: {np.mean(aucs):.3f}  (0,5 = ngẫu nhiên; càng gần 1 càng tốt)', flush=True)

print('\n=== 3/3. Chấm PUICL trên 24 thế giới v7 (cùng thế giới, cùng bộ nhãn với các mô hình khác) ===', flush=True)
ENV = dict(os.environ, EXAM_SRC=str(SRC), EXAM_DATA_PROCESSED=str(OUT / 'processed'), EXAM_OUTPUTS=str(OUT / 'outputs_pipeline'),
           PU2026_OUT=str(OUT / 'bench'), PU2026_FIG=str(OUT / 'hinh'), EXAM_SIM_CACHE=str(OUT / 'bench' / 'sim_cache.npz'),
           PUICL_CKPT=str(CK), PUICL_NAME=TEN, PYTHONWARNINGS='ignore')
for i in range(40):
    r = subprocess.run([sys.executable, 'bench_hard_v2.py', '900'], cwd=str(PUCODE), env=ENV, capture_output=True, text=True)
    out = [l for l in r.stdout.splitlines() if l.strip()]; print(' ', out[-1] if out else r.stderr[-400:], flush=True)
    if r.returncode != 0: sys.exit('LỖI khi chấm PUICL:\n' + r.stderr[-800:])
    if out and out[-1] == 'XONG': break
r = subprocess.run([sys.executable, 'thong_ke_v2.py'], cwd=str(PUCODE), env=ENV, capture_output=True, text=True)
print('\n'.join(l for l in r.stdout.splitlines() if l.strip())[-3000:])
import pandas as pd
d = pd.read_csv(OUT / 'bench' / 'ket_qua_kho_v2.csv')
print('\nTrung bình trên 24 thế giới v7 (k = 3, 5, 10):')
print(d.groupby('model')[['auc', 'ap']].mean().round(3).sort_values('ap', ascending=False).to_string())
print('\nXONG. Bảng và kiểm định mới nằm trong', OUT / 'bench', '(ket_qua_kho_v2.csv, kiem_dinh_v2.csv); hình trong', OUT / 'hinh')
