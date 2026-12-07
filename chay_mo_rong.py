# -*- coding: utf-8 -*-
"""chay_mo_rong.py — CHẠY TOÀN BỘ PHẦN PUICL + THÍ NGHIỆM MỞ RỘNG (v8–v9) bằng MỘT lệnh. Chạy SAU chay_toan_bo.py.

    python pu2026_final/chay_mo_rong.py --out ket_qua_chay --puicl <tệp trọng số PUICL> [--cong-khai <thư mục .npz>]

  --puicl     tệp trọng số: trong_so/puicl_trong_so_20000buoc.pt (có sẵn trong gói) hoặc ket_qua_chay/puicl_ckpt_day-du.pt
              (tự huấn luyện bằng puicl_tren_may.py). Bắt buộc.
  --cong-khai thư mục chứa 13_fraud.npz, 2_annthyroid.npz, 6_cardio.npz (mặc định: du_lieu_cong_khai/ trong gói;
              nếu không có thì tự tải từ GitHub của ADBench).
Các bước (bước nào đã xong sẽ bỏ qua — chạy lại được):
  0. PUICL trên 24 thế giới v7 (bench_hard_v2) + bảng/kiểm định v7      4. GĐ5: PUICL trong phạm vi huấn luyện; PUICL theo số nhãn
  1. PUICL trên 24 thế giới kiểm tra cuối v8 (so với V4)              5. GĐ3: độ nhạy π
  2. GĐ1: 3 bộ dữ liệu công khai                                      6. GĐ4: vụ thật 2018
  3. GĐ2: kiểu gian lận B (dồn ngưỡng), C (hỗn hợp)
Thời gian (CPU 2–4 nhân): khoảng 1–1,5 giờ. Trên GPU nhanh hơn ở các bước PUICL.
"""
import argparse, os, sys, subprocess, pathlib, time
ap = argparse.ArgumentParser(); ap.add_argument('--out', default='ket_qua_chay'); ap.add_argument('--puicl', required=True); ap.add_argument('--cong-khai', default=None)
a = ap.parse_args()
HERE = pathlib.Path(__file__).resolve().parent; PUCODE = HERE / 'code'; OUT = pathlib.Path(a.out).resolve(); CK = str(pathlib.Path(a.puicl).resolve())
src = list((OUT / '_lam_viec' / 'code').rglob('data_prep.py')) if (OUT / '_lam_viec').exists() else []
if not src or not (OUT / 'processed' / 'dac_trung.csv').exists(): sys.exit(f'Chưa thấy kết quả chay_toan_bo.py trong {OUT}. Chạy chay_toan_bo.py trước.')
PUB = pathlib.Path(a.cong_khai).resolve() if a.cong_khai else HERE / 'du_lieu_cong_khai'
# GitHub web chỉ nhận tệp < 25 MB nên 13_fraud.npz được cắt thành 13_fraud.npz.part1, .part2: ghép lại ở đây
if list(PUB.glob('*.npz.part1')):
    import shutil
    try:
        for p1 in PUB.glob('*.npz.part1'):
            if not (PUB / p1.name[:-6]).exists(): (PUB / p1.name[:-6]).write_bytes(b''.join(q.read_bytes() for q in sorted(PUB.glob(p1.name[:-1] + '*'))))
    except OSError:   # thư mục chỉ đọc -> ghép vào thư mục kết quả
        D = OUT / '_lam_viec' / 'du_lieu_cong_khai'; D.mkdir(parents=True, exist_ok=True)
        for f in PUB.glob('*.npz'): shutil.copy(f, D / f.name)
        for p1 in PUB.glob('*.npz.part1'):
            if not (D / p1.name[:-6]).exists(): (D / p1.name[:-6]).write_bytes(b''.join(q.read_bytes() for q in sorted(PUB.glob(p1.name[:-1] + '*'))))
        PUB = D
BENCH = OUT / 'bench'; MR = OUT / 'mo_rong'
ENV = dict(os.environ, EXAM_SRC=str(src[0].parent), EXAM_DATA_PROCESSED=str(OUT / 'processed'), EXAM_OUTPUTS=str(OUT / 'outputs_pipeline'),
           EXAM_SIM_CACHE=str(BENCH / 'sim_cache.npz'), PU2026_FIG=str(OUT / 'hinh'), PUICL_CKPT=CK, PUB_DATA=str(PUB), PYTHONWARNINGS='ignore')

def buoc(t): print(f'\n{"=" * 70}\n{t}\n{"=" * 70}', flush=True)
def sh(args, out_dir, extra=None):
    out_dir.mkdir(parents=True, exist_ok=True); e = dict(ENV, PU2026_OUT=str(out_dir), **(extra or {})); t = time.time()
    r = subprocess.run([sys.executable] + args, cwd=str(PUCODE), env=e, capture_output=True, text=True)
    lines = [l for l in (r.stdout + r.stderr).splitlines() if l.strip() and 'arning' not in l and 'WARN' not in l]
    print('\n'.join(lines[-30:])); print(f'-> mã thoát {r.returncode}, {time.time() - t:.0f}s', flush=True)
    if r.returncode != 0: sys.exit('LỖI ở: ' + ' '.join(args))
    return lines
def until_done(args, out_dir, extra=None):
    for _ in range(60):
        lines = sh(args + ['900'], out_dir, extra)
        if lines and 'XONG' in lines[-2:][0] + lines[-1]: return
    sys.exit('Chưa xong sau 60 lượt: ' + ' '.join(args))

buoc('0/8. PUICL trên 24 thế giới v7 + bảng và kiểm định v7')
until_done(['bench_hard_v2.py'], BENCH); sh(['thong_ke_v2.py'], BENCH)

buoc('1/8. PUICL trên 24 thế giới kiểm tra cuối v8 (so với V4)')
sh(['-c', "import numpy as np, torch, puicl, os\nfrom danh_gia_vong import run, compare\nm=puicl.load_ema(os.environ['PUICL_CKPT'],'cuda' if torch.cuda.is_available() else 'cpu')\n"
    "def f(X,p,w):\n s=np.zeros(len(X)); u=np.setdiff1d(np.arange(len(X)),p); perm=np.random.default_rng(0).permutation(u)\n s[perm]=puicl.predict_proba(m,X[p],X[perm],chunk=400); s[p]=1.0; return s\n"
    "run('PUICL (rut gon)',f,'test'); compare('PUICL (rut gon)',['V4 +huong nguyen mau (ban cuoi)','PU-bagging','IsolationForest (khong nhan)'],'test')"], BENCH / 'cai_tien_v8')

buoc('2/8. GĐ1: 3 bộ dữ liệu công khai (Credit Card Fraud, Annthyroid, Cardio)')
if not all((PUB / f).exists() for f in ('13_fraud.npz', '2_annthyroid.npz', '6_cardio.npz')): sh(['tai_du_lieu_cong_khai.py', str(PUB)], MR)
until_done(['bench_cong_khai.py'], MR / 'gd1'); sh(['thong_ke_mo_rong.py', str(MR / 'gd1' / 'diem_cong_khai.csv'), 'bo'], MR / 'gd1')

buoc('3/8. GĐ2: kiểu gian lận A (nâng điểm), B (dồn ngưỡng), C (hỗn hợp)')
until_done(['bench_kieu_gian_lan.py'], MR / 'gd2'); sh(['thong_ke_mo_rong.py', str(MR / 'gd2' / 'diem_kieu_gian_lan.csv'), 'kich_ban'], MR / 'gd2')

buoc('4/8. GĐ5: PUICL trong phạm vi huấn luyện (A) và theo số nhãn (B)')
until_done(['kiem_chung_puicl.py', 'A'], MR / 'gd5'); until_done(['kiem_chung_puicl.py', 'B'], MR / 'gd5')

buoc('5/8. GĐ3: độ nhạy với tỷ lệ gian lận π')
until_done(['do_nhay_pi.py'], MR / 'gd3')

buoc('6/8. GĐ4: vụ thật 2018 (Hà Giang, Hoà Bình)')
if not (MR / 'gd4' / 'vu_that_giau_tinh.csv').exists(): sh(['vu_that_2018.py'], MR / 'gd4')

buoc('7/8. SV-PU (thuật toán đề xuất) + PUICL chính thức: kiểm tra cuối 6 bộ, hạt giống mới')
until_done(['bench_svpu.py'], MR / 'svpu', dict(PUICL_OFF=str(HERE / 'ben_ngoai')))

buoc('8/8. Thí nghiệm bổ sung: tinh chỉnh nnPU/ScalePU, mốc mới (LOF, ECOD, PU-bagging SVM), 4 bộ ADBench mới, SAR, nhóm năm, tham chiếu quan sát được')
BS = MR / 'bo_sung'
for mode in ('tune', 'baseline', 'bo_moi', 'sar', 'nam', 'thamchieu'):
    until_done(['bench_bo_sung.py'], BS, dict(MODE=mode, PUICL_OFF=str(HERE / 'ben_ngoai')))

buoc('XONG. Kết quả trong ' + str(OUT))
import pandas as pd
d = pd.read_csv(MR / 'gd1' / 'diem_cong_khai.csv'); print('GĐ1 — AP trung bình:'); print(d.groupby(['bo', 'model']).ap.mean().unstack('bo').round(3).to_string())
d = pd.read_csv(MR / 'svpu' / 'diem_svpu.csv'); print('SV-PU — AP trung bình 6 bộ:'); print(d.groupby(['bo', 'model']).ap.mean().unstack('bo').round(3).to_string())
d = pd.read_csv(MR / 'gd2' / 'diem_kieu_gian_lan.csv'); print('\nGĐ2 — AP trung bình:'); print(d.groupby(['kich_ban', 'model']).ap.mean().unstack('kich_ban').round(3).to_string())
