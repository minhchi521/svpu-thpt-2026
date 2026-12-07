# -*- coding: utf-8 -*-
"""chay_tat_ca.py — CHẠY TOÀN BỘ ĐỀ TÀI (cả 3 bước) bằng MỘT lệnh.

    python pu2026_final/chay_tat_ca.py --data du_lieu_diem_thi_2016-2025.zip [--out ket_qua_chay] [--huan-luyen-puicl]

Đề tài gồm 3 bước, chạy lần lượt:
  BƯỚC 1 — Thử trên VỤ THẬT 2018 (Hà Giang, Hoà Bình), dùng mã gốc của đề tài (pipeline.py, year_checks.py,
           peer_group_experiment.py). Kết quả: <out>/buoc1_vu_that/ (lopo_summary.csv, year_checks..., peer_group_results.csv)
  BƯỚC 2 — So sánh mô hình trên BÃI THỬ MÔ PHỎNG từ dữ liệu THPT (gian lận giả có đáp án): kiểm tra dấu, v7, cải tiến V0–V4.
           Kết quả: <out>/bench/
  BƯỚC 3 — PUICL và KIỂM TRA MỞ RỘNG: dữ liệu công khai, kiểu gian lận khác, π sai, vụ thật trong khung so sánh.
           Kết quả: <out>/bench/ (PUICL) và <out>/mo_rong/
Mã gốc của đề tài (exam_anomaly_code.zip) và dữ liệu công khai đã nằm sẵn trong gói; chỉ cần đưa tệp dữ liệu điểm thi.
--huan-luyen-puicl: tự huấn luyện lại PUICL (cần GPU NVIDIA, ~1,5 giờ); mặc định dùng trọng số có sẵn trong trong_so/.
Thời gian (CPU 2–4 nhân, không huấn luyện PUICL): khoảng 2,5–3 giờ. Chạy lại cùng lệnh nếu bị ngắt.
"""
import argparse, os, sys, subprocess, pathlib, shutil, time
ap = argparse.ArgumentParser(); ap.add_argument('--data', required=True); ap.add_argument('--out', default='ket_qua_chay')
ap.add_argument('--code', default=None, help='mặc định: ma_goc/exam_anomaly_code.zip trong gói'); ap.add_argument('--huan-luyen-puicl', action='store_true')
a = ap.parse_args()
HERE = pathlib.Path(__file__).resolve().parent; OUT = pathlib.Path(a.out).resolve(); PY = sys.executable
def tim_ma_goc():
    """Tìm mã gốc: tệp zip, hoặc thư mục Kaggle đã tự giải nén (có data_prep.py)."""
    if a.code: return a.code
    for goc in [HERE / 'ma_goc', HERE, pathlib.Path('/kaggle/input')]:
        if not goc.exists(): continue
        for p in goc.rglob('data_prep.py'):
            return str(p.parent.parent if p.parent.name == 'src' else p.parent)
        for p in goc.rglob('exam_anomaly_code*.zip'): return str(p)
    sys.exit('KHÔNG tìm thấy mã gốc (exam_anomaly_code.zip / thư mục có data_prep.py). Kiểm tra gói pu2026_de_tai đã được Add Input chưa.')
CODE = tim_ma_goc(); print('Mã gốc:', CODE, '| Dữ liệu:', a.data, flush=True)
if not os.path.exists(a.data): sys.exit('KHÔNG tìm thấy dữ liệu: ' + a.data)
def buoc(t): print(f'\n{"#" * 72}\n# {t}\n{"#" * 72}', flush=True)
def run(args, cwd=None, env=None):
    p = subprocess.Popen([PY, '-u'] + [str(x) for x in args], cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in p.stdout:
        if 'arning' not in line and 'warn(' not in line: print(line, end='', flush=True)
    if p.wait() != 0: sys.exit('LỖI ở: ' + ' '.join(map(str, args)))

buoc('CHUẨN BỊ + BƯỚC 2 (phần chính): dữ liệu, 17 đặc trưng, kiểm tra dấu, v7, cải tiến V0–V4')
run([HERE / 'chay_toan_bo.py', '--code', CODE, '--data', a.data, '--out', OUT, '--bo-qua-v6'])

buoc('BƯỚC 1: thử trên vụ thật 2018 (mã gốc của đề tài)')
import importlib.util
thieu = [m for m in ('pulearn', 'shap') if importlib.util.find_spec(m) is None]
if thieu:                                                       # mã gốc cần pulearn (Elkan–Noto) và shap (giải thích)
    print('Cài thêm thư viện cho bước 1:', thieu, flush=True); subprocess.run([PY, '-m', 'pip', 'install', '-q'] + thieu, check=False)
SRC = next((OUT / '_lam_viec' / 'code').rglob('pipeline.py')).parent; B1 = OUT / 'buoc1_vu_that'; B1.mkdir(exist_ok=True)
env1 = dict(os.environ, EXAM_SRC=str(SRC), EXAM_DATA_PROCESSED=str(OUT / 'processed'), EXAM_OUTPUTS=str(B1), PYTHONWARNINGS='ignore')
if not (B1 / 'lopo_summary.csv').exists(): run(['pipeline.py', '--model', 'pu', '--from-step', '3'], cwd=SRC, env=env1)
if not list(B1.glob('year_checks*')): run(['year_checks.py'], cwd=SRC, env=env1)
if not (B1 / 'peer_group_results.csv').exists(): run(['peer_group_experiment.py'], cwd=SRC, env=env1)

buoc('BƯỚC 3: PUICL và kiểm tra mở rộng')
if a.huan_luyen_puicl:
    run([HERE / 'puicl_tren_may.py', '--out', OUT, '--che-do', 'day-du', '--gio', '6']); CK = OUT / 'puicl_ckpt_day-du.pt'
else:
    CK = HERE / 'trong_so' / 'puicl_trong_so_20000buoc.pt'
run([HERE / 'chay_mo_rong.py', '--out', OUT, '--puicl', CK])
buoc('XONG CẢ 3 BƯỚC. Kết quả trong ' + str(OUT))
