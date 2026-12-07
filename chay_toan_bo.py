# -*- coding: utf-8 -*-
"""chay_toan_bo.py — CHẠY TOÀN BỘ nhánh B bằng MỘT lệnh, trên máy tính (không cần Colab).

Cách dùng (đứng trong thư mục PU2026_FULL):
    python pu2026_final/chay_toan_bo.py --code exam_anomaly_code.zip --data du_lieu_diem_thi_2016-2025.zip

Tuỳ chọn:
    --out THU_MUC      nơi ghi kết quả (mặc định: ket_qua_chay)
    --bo-qua-v6        bỏ qua thí nghiệm cũ v6 (S1, S2, H1, H2 bốn thế giới), tiết kiệm ~40 phút
Chạy lại cùng lệnh nếu bị ngắt: các bước đã xong sẽ được bỏ qua.
Thời gian (2 lõi CPU): khoảng 25 phút nếu bỏ qua v6, khoảng 65 phút nếu chạy đủ.
"""
import argparse, os, sys, subprocess, zipfile, shutil, pathlib, time

ap = argparse.ArgumentParser()
ap.add_argument('--code', required=True, help='tệp exam_anomaly_code.zip hoặc thư mục đã giải nén')
ap.add_argument('--data', required=True, help='tệp du_lieu_diem_thi_2016-2025.zip hoặc .rar (dữ liệu điểm thi)')
ap.add_argument('--out', default='ket_qua_chay')
ap.add_argument('--bo-qua-v6', action='store_true')
a = ap.parse_args()

HERE = pathlib.Path(__file__).resolve().parent; PUCODE = HERE / 'code'
OUT = pathlib.Path(a.out).resolve(); OUT.mkdir(parents=True, exist_ok=True)
WORK = OUT / '_lam_viec'; WORK.mkdir(exist_ok=True)

def buoc(ten): print(f'\n{"=" * 70}\n{ten}\n{"=" * 70}', flush=True)

# 1. Giải nén mã đề tài + dữ liệu
buoc('Bước 1/8. Giải nén mã đề tài và dữ liệu')
if not list((WORK / 'code').rglob('data_prep.py')):
    if os.path.isdir(a.code): shutil.copytree(a.code, WORK / 'code' / 'src_goc', dirs_exist_ok=True)   # đã giải nén sẵn (Kaggle)
    else: zipfile.ZipFile(a.code).extractall(WORK / 'code')
SRC = next((WORK / 'code').rglob('data_prep.py')).parent; RAW = SRC.parent / 'data' / 'raw'; RAW.mkdir(parents=True, exist_ok=True)
if not list(RAW.glob('*.csv')):
    if os.path.isdir(a.data) or str(a.data).lower().endswith('.csv'):              # thư mục đã giải nén / tệp CSV
        for f in ([pathlib.Path(a.data)] if str(a.data).lower().endswith('.csv') else pathlib.Path(a.data).rglob('*.csv')):
            shutil.copy(f, RAW / f.name)
    elif str(a.data).lower().endswith('.rar'):
        tools = [t for t in (shutil.which('7z'), r'C:\Program Files\7-Zip\7z.exe', shutil.which('unrar'), r'C:\Program Files\WinRAR\UnRAR.exe') if t and os.path.exists(t)]
        if not tools and shutil.which('tar'): tools = [shutil.which('tar')]          # Windows 11 có sẵn tar đọc được .rar
        if not tools: sys.exit('Tệp dữ liệu là .rar nhưng máy chưa có 7-Zip hoặc WinRAR. Cài 7-Zip (7-zip.org) hoặc giải nén tay rồi nén lại thành .zip.')
        t = tools[0]
        if '7z' in t.lower(): cmd = [t, 'x', '-y', f'-o{RAW}', str(a.data)]
        elif os.path.basename(t).lower().startswith('tar'): cmd = [t, '-xf', str(a.data), '-C', str(RAW)]
        else: cmd = [t, 'x', '-o+', str(a.data), str(RAW) + os.sep]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0: sys.exit('Giải nén .rar lỗi:\n' + r.stdout[-500:] + r.stderr[-500:])
    else:
        zipfile.ZipFile(a.data).extractall(RAW)
    for f in list(RAW.rglob('*.csv')):
        if f.parent != RAW: shutil.move(str(f), RAW / f.name)
print('mã đề tài:', SRC); print('dữ liệu  :', [p.name for p in RAW.glob('*.csv')])

PROC, OUTD, BENCH, FIG = (OUT / n for n in ('processed', 'outputs_pipeline', 'bench', 'hinh'))
for d in (PROC, OUTD, BENCH, FIG): d.mkdir(exist_ok=True)
ENV = dict(os.environ, EXAM_SRC=str(SRC), EXAM_DATA_PROCESSED=str(PROC), EXAM_OUTPUTS=str(OUTD),
           PU2026_OUT=str(BENCH), PU2026_FIG=str(FIG), EXAM_SIM_CACHE=str(BENCH / 'sim_cache.npz'), PYTHONWARNINGS='ignore')

def sh(args, cwd, env=None, ok_fail=False):
    t = time.time(); r = subprocess.run([sys.executable] + args, cwd=str(cwd), env=env or ENV, capture_output=True, text=True)
    lines = [l for l in (r.stdout + r.stderr).splitlines() if l.strip() and 'Warning' not in l and 'warn(' not in l]
    print('\n'.join(lines[-25:])); print(f'-> mã thoát {r.returncode}, {time.time() - t:.0f}s', flush=True)
    if r.returncode != 0 and not ok_fail: sys.exit(f'LỖI ở bước: {" ".join(args)}')
    return r

def run_until_done(script, env=None):
    for i in range(60):
        r = subprocess.run([sys.executable, script, '600'], cwd=str(PUCODE), env=env or ENV, capture_output=True, text=True)
        out = [l for l in r.stdout.splitlines() if l.strip() and 'WARN' not in l]
        print(f'  lượt {i}:', out[-1] if out else r.stderr[-300:], flush=True)
        if out and out[-1] == 'XONG': return
        if r.returncode != 0: sys.exit(f'LỖI: {script}\n{r.stderr[-800:]}')
    sys.exit(f'{script} chưa xong sau 60 lượt')

# 2. Dựng dữ liệu và 17 đặc trưng
buoc('Bước 2/8. Dựng phổ điểm và 17 đặc trưng (data_prep.py, features.py)')
if not (PROC / 'dac_trung.csv').exists():
    sh(['data_prep.py'], SRC); sh(['features.py'], SRC)
import pandas as pd
d = pd.read_csv(PROC / 'dac_trung.csv', dtype={'tinh_ma': str})
print('số đơn vị:', len(d), '| bị cờ thiếu dữ liệu:', int(d.thieu_du_lieu.sum()), '(kỳ vọng 3969 và 297)')

# 3. Thí nghiệm cũ v6
if not a.bo_qua_v6:
    buoc('Bước 3/8. Thí nghiệm v6: S1, S2 (bench_fraud.py) và H1, H2 bốn thế giới (explore_hard.py)')
    run_until_done('bench_fraud.py'); run_until_done('explore_hard.py'); sh(['make_figures.py'], PUCODE, ok_fail=True)
else: buoc('Bước 3/8. (bỏ qua thí nghiệm v6)')

# 4. Kiểm tra mã không lỗi dấu
buoc('Bước 4/8. Kiểm tra mã nnPU/ScalePU không lỗi dấu (kiem_tra_dau.py)')
sh(['kiem_tra_dau.py', '5'], PUCODE); shutil.move(str(PUCODE / 'kiem_tra_dau.csv'), BENCH / 'kiem_tra_dau.csv')

# 5. Thí nghiệm chính v7
buoc('Bước 5/8. Thí nghiệm v7: H1, H2, 12 thế giới giữ riêng (bench_hard_v2.py, thong_ke_v2.py)')
run_until_done('bench_hard_v2.py'); sh(['thong_ke_v2.py'], PUCODE)

# 6-8. Cải tiến qua từng vòng (v8)
ENV8 = dict(ENV, PU2026_OUT=str(BENCH / 'cai_tien_v8')); pathlib.Path(ENV8['PU2026_OUT']).mkdir(exist_ok=True)
buoc('Bước 6/8. v8: tạo bộ thế giới phát triển (3031) và kiểm tra cuối (4049)')
for which, R in (('dev', '8'), ('test', '12')):
    if not (pathlib.Path(ENV8['PU2026_OUT']) / f'worlds_{which}.pkl').exists(): sh(['dev_worlds.py', which, R], PUCODE, ENV8)
buoc('Bước 7/8. v8: chấm V0–V4 và 4 mô hình cũ (cai_tien_kiem_tra.py dev, test)')
sh(['cai_tien_kiem_tra.py', 'dev'], PUCODE, ENV8); sh(['cai_tien_kiem_tra.py', 'test'], PUCODE, ENV8)
buoc('Bước 8/8. v8: giới hạn của V4 và hình tiến trình')
sh(['kiem_tra_gioi_han_v4.py'], PUCODE, ENV8); shutil.move(str(PUCODE / 'kiem_tra_gioi_han_v4.csv'), pathlib.Path(ENV8['PU2026_OUT']) / 'kiem_tra_gioi_han_v4.csv')
sh(['hinh_cai_tien.py'], PUCODE, ENV8)

t = pd.read_csv(pathlib.Path(ENV8['PU2026_OUT']) / 'bang_test.csv', index_col=0)
buoc('XONG. Đối chiếu với báo cáo')
print(t[['auc_tb', 'ap_tb']].round(4).to_string())
dt = pd.read_csv(pathlib.Path(ENV8['PU2026_OUT']) / 'diem_test.csv')
for m, bc in (('V4 +huong nguyen mau (ban cuoi)', '0,9436 và 0,8435'), ('PU-bagging', '0,8915 và 0,7800')):
    x = dt[dt.model == m]; print(f"{m}: AUC {x.auc.mean():.4f}, AP {x.ap.mean():.4f}   (báo cáo: {bc})")
print('Kết quả nằm trong:', OUT)
