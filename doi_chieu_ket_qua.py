# -*- coding: utf-8 -*-
"""doi_chieu_ket_qua.py: so kết quả MỚI chạy với kết quả THAM CHIẾU dùng trong bài báo (thư mục ket_qua_tham_chieu/).
Chạy:  python doi_chieu_ket_qua.py <thư mục kết quả mới, vd ket_qua_chay>

Mô hình được chia hai nhóm:
  Nhóm 1 - TẤT ĐỊNH: Isolation Forest, PU-bagging (LR, SVM), Rocchio, LOF, PUICL (chỉ suy luận), V4, các luật...
           Phải khớp gần như tuyệt đối (lệch <= 0,001) trên MỌI dòng.
  Nhóm 2 - PHỤ THUỘC MÔI TRƯỜNG: mạng nơ-ron huấn luyện (nnPU, ScalePU, V0-V3), Elkan-Noto (hồi quy logistic có thể dừng ở
           nghiệm hơi khác tùy thư viện BLAS/CPU) và SV-PU (dùng Elkan-Noto làm một chuyên gia), ECOD (thứ tự điểm hòa),
           các mô hình rừng ngẫu nhiên của mã gốc Bước 1 (đổi theo phiên bản scikit-learn).
           Từng dòng có thể lệch; điều cần xem là TRUNG BÌNH theo bảng (con số in trong bài) có giữ nguyên không.
In ra màn hình và lưu bao_cao_doi_chieu.txt trong thư mục kết quả mới."""
import sys, re, pathlib, pandas as pd, numpy as np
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
MET = re.compile(r'(auc|^ap$|^ap_|p20|precision|recall|_sd$|_mean$|fold|^rec|uoc_luong)', re.I)   # cột số đo
NHOM2 = re.compile(r'(?:nnpu|scalepu|^v[0-3]\b|elkan-noto|^sv-pu(?! bo elkan)|ecod|^pu_bagging$|two_step|^ensemble|uoc_luong)', re.I)
THE_GIOI = {'w', 'world', 'bai', 'd', 'P', 'pi_u', 'nhan_qua', 'fold', 'run'}   # gộp các cột này khi lấy trung bình theo bảng
out = [f'Đối chiếu: mới = {NEW}\n          tham chiếu = {REF}\n']
T1 = K1 = 0; MAXB = 0.0
for ten, fn, fr in CAP:
    pn, pr = NEW / fn, REF / fr
    if not pn.exists():
        c = list(NEW.rglob(pathlib.Path(fn).name)); pn = c[0] if c else pn
    if not pn.exists(): out.append(f'[THIẾU] {ten}: chưa thấy {fn}'); continue
    a, b = pd.read_csv(pn), pd.read_csv(pr)
    com = [c for c in a.columns if c in b.columns]
    mets = [c for c in com if MET.search(c) and a[c].dtype.kind == 'f' and not c.startswith('w_')]
    keys = [c for c in com if c not in mets and not c.startswith('w_')]
    m = a.merge(b, on=keys, suffixes=('_moi', '_bai'))
    if len(m) == 0 or len(m) > max(len(a), len(b)): out.append(f'[?] {ten}: không ghép được dòng (khóa {keys})'); continue
    mod = 'model' if 'model' in m else keys[-1]
    d = np.nanmax(np.abs(np.stack([m[c + '_moi'].astype(float) - m[c + '_bai'].astype(float) for c in mets])), axis=0)
    g2 = m[mod].astype(str).str.contains(NHOM2)
    d1 = d[~g2.values]; d1 = d1[~np.isnan(d1)]; k1 = (d1 <= 0.001).sum(); T1 += len(d1); K1 += k1
    # trung bình theo bảng (gộp thế giới), làm tròn 3 chữ số như trong bài
    gk = [c for c in keys if c not in THE_GIOI]
    tb = m.groupby(gk)[[c + s for c in mets for s in ('_moi', '_bai')]].mean()
    db = np.nanmax(np.abs(np.stack([tb[c + '_moi'].round(3) - tb[c + '_bai'].round(3) for c in mets])), axis=0)
    MAXB = max(MAXB, float(np.nanmax(db)))
    nb = (db <= 0.0015).mean() * 100
    tt = 'KHỚP' if (len(d1) == 0 or k1 == len(d1)) and nb >= 90 else ('GẦN KHỚP' if (len(d1) == 0 or k1 / len(d1) > 0.99) else 'LỆCH')
    s1 = f'nhóm 1: {k1}/{len(d1)} dòng khớp' if len(d1) else 'nhóm 1: (không có)'
    l2 = sorted(set(m.loc[g2, mod].astype(str)))
    out.append(f'[{tt}] {ten}: {len(m)} dòng | {s1} | trung bình theo bảng: {nb:.0f}% ô trùng 3 chữ số, lệch lớn nhất {np.nanmax(db):.3f}'
               + (f'\n        nhóm 2 trong bảng này: {", ".join(l2)}' if l2 else ''))
out.append(f'\nTỔNG nhóm 1 (tất định): {K1}/{T1} dòng khớp ({100 * K1 / max(T1, 1):.2f}%).')
out.append(f'Lệch lớn nhất của một ô trung bình (mọi mô hình, mọi bảng): {MAXB:.3f}.')
out.append('Cách đọc: nhóm 1 phải khớp 100%. Nhóm 2 lệch từng dòng là bình thường khi khác phiên bản thư viện/CPU; '
           'các ô trung bình của SV-PU, Elkan–Noto thường chỉ lệch ở chữ số thứ 3. Riêng nnPU (mạng nơ-ron dễ dao động) '
           'và ba mô hình rừng ngẫu nhiên của Bước 1 có thể lệch nhiều hơn; bài báo đã ghi chú điều này ở phụ lục.')
txt = '\n'.join(out); print(txt); (NEW / 'bao_cao_doi_chieu.txt').write_text(txt, encoding='utf-8')
