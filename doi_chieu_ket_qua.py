# -*- coding: utf-8 -*-
"""doi_chieu_ket_qua.py — So kết quả MỚI chạy với kết quả THAM CHIẾU dùng trong bài báo (thư mục ket_qua_tham_chieu/).
Chạy:  python doi_chieu_ket_qua.py <thư mục kết quả mới, vd ket_qua_chay>
Ghép từng dòng theo (bộ/kịch bản, thế giới, k, mô hình, ...) rồi so ROC-AUC và AP. In ra và lưu bao_cao_doi_chieu.txt."""
import sys, pathlib, pandas as pd, numpy as np
HERE = pathlib.Path(__file__).resolve().parent; REF = HERE / 'ket_qua_tham_chieu'
NEW = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else 'ket_qua_chay').resolve()
CAP = [  # (tên, tệp mới (tương đối NEW), tệp tham chiếu)
 ('Bước 1 – LOPO vụ 2018', 'buoc1_vu_that/lopo_summary.csv', 'buoc1/lopo_summary.csv'),
 ('Bước 2 – bộ giữ riêng H1/H2 (v7)', 'bench/ket_qua_kho_v2.csv', 'v7_diem_tho_kho.csv'),
 ('Bước 3 – 3 bộ công khai', 'mo_rong/gd1/diem_cong_khai.csv', 'gd1_diem_tho.csv'),
 ('Bước 3 – 3 kiểu gian lận', 'mo_rong/gd2/diem_kieu_gian_lan.csv', 'gd2_diem_tho.csv'),
 ('Bước 3 – độ nhạy π', 'mo_rong/gd3/do_nhay_pi.csv', 'gd3_do_nhay_pi.csv'),
 ('Bước 3 – vụ 2018 giấu tỉnh', 'mo_rong/gd4/vu_that_giau_tinh.csv', 'gd4_giau_tinh.csv'),
 ('Bước 3 – PUICL theo k', 'mo_rong/gd5/puicl_theo_so_nhan.csv', 'gd5_theo_so_nhan.csv'),
 ('Bước 3 – PUICL trong phạm vi', 'mo_rong/gd5/puicl_trong_pham_vi.csv', 'gd5_trong_pham_vi.csv'),
 ('SV-PU – kiểm tra cuối 6 bộ', 'mo_rong/svpu/diem_svpu.csv', 'svpu_diem_tho.csv'),
 ('Bổ sung – tinh chỉnh nnPU/ScalePU', 'mo_rong/bo_sung/diem_tune.csv', 'bosung_tune_diem_tho.csv'),
 ('Bổ sung – mốc mới trên 6 bộ', 'mo_rong/bo_sung/diem_baseline.csv', 'bosung_baseline_diem_tho.csv'),
 ('Bổ sung – 4 bộ ADBench mới', 'mo_rong/bo_sung/diem_bo_moi.csv', 'bosung_bo_moi_diem_tho.csv'),
 ('Bổ sung – SAR, π thật', 'mo_rong/bo_sung/diem_sar.csv', 'bosung_sar_diem_tho.csv'),
 ('Bổ sung – nhóm năm', 'mo_rong/bo_sung/diem_nam.csv', 'bosung_nam_diem_tho.csv'),
 ('Bổ sung – tham chiếu quan sát được', 'mo_rong/bo_sung/diem_thamchieu.csv', 'bosung_thamchieu_diem_tho.csv'),
]
KEYS = ['bo', 'kich_ban', 'scenario', 'sc', 'w', 'world', 'k', 'model', 'co_che', 'pi', 'nhom_nam', 'giao_thuc', 'cfg', 'pi_gia_dinh', 'task', 'tinh_biet', 'fold', 'run']
MET = ['auc', 'ap', 'roc_auc', 'pr_auc', 'ROC-AUC', 'PR-AUC']
out = [f'Đối chiếu: mới = {NEW}\n          tham chiếu = {REF}\n']
tong = khop = 0
for ten, fn, fr in CAP:
    pn, pr = NEW / fn, REF / fr
    if not pn.exists():
        cand = list(NEW.rglob(pathlib.Path(fn).name)); pn = cand[0] if cand else pn
    if not pn.exists(): out.append(f'[THIẾU] {ten}: chưa thấy {fn} trong kết quả mới'); continue
    a, b = pd.read_csv(pn), pd.read_csv(pr)
    keys = [c for c in KEYS if c in a.columns and c in b.columns]; mets = [c for c in MET if c in a.columns and c in b.columns]
    if not mets:
        mets = [c for c in a.select_dtypes('number').columns if c in b.columns and c not in keys]
    m = a.merge(b, on=keys, suffixes=('_moi', '_bai')) if keys else None
    if m is None or len(m) == 0: out.append(f'[?] {ten}: không ghép được dòng (khóa {keys})'); continue
    d = np.concatenate([np.abs(m[f'{c}_moi'].values.astype(float) - m[f'{c}_bai'].values.astype(float)) for c in mets]); d = d[~np.isnan(d)]
    k1 = (d <= 0.001).mean() * 100; k2 = (d <= 0.01).mean() * 100
    tong += len(d); khop += (d <= 0.01).sum()
    out.append(f'[{"KHỚP" if k2 > 99 else "LỆCH"}] {ten}: {len(m)} dòng, {len(d)} số; lệch lớn nhất {d.max():.4f}; ≤0,001: {k1:.1f}%; ≤0,01: {k2:.1f}%')
out.append(f'\nTỔNG: {khop}/{tong} số lệch không quá 0,01 ({100 * khop / max(tong, 1):.1f}%).')
out.append('Ghi chú: mô hình không dùng mạng nơ-ron (IF, Elkan–Noto, PU-bagging, Rocchio, SV-PU…) phải khớp gần như tuyệt đối; '
           'nnPU, ScalePU, PUICL có thể lệch nhỏ do khác phiên bản PyTorch/CPU–GPU.')
txt = '\n'.join(out); print(txt); (NEW / 'bao_cao_doi_chieu.txt').write_text(txt, encoding='utf-8')
