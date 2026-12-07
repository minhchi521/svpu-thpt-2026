# PU2026 — bản cuối để chạy thực nghiệm

Chỉ gồm những gì cần để chạy lại 3 bước:
- `chay_tat_ca.py` — một lệnh chạy hết (gọi `chay_toan_bo.py` → Bước 1 mã gốc → `chay_mo_rong.py`)
- `code/` — mã các mô hình và thí nghiệm
- `ma_goc/exam_anomaly_code.zip` — mã gốc (Bước 1)
- `trong_so/` — trọng số PUICL tự huấn luyện rút gọn (20.000 bước)
- `ben_ngoai/puicl_chinh_thuc/` — gói PUICL chính thức của tác giả (MIT) kèm checkpoint `latest.pt` (124.999 bước)
- `code/sv_pu.py` — **thuật toán đề xuất SV-PU**; `code/bench_svpu.py` — kiểm tra cuối SV-PU (hạt giống mới)
- `code/bench_bo_sung.py` — thí nghiệm bổ sung: tinh chỉnh nnPU/ScalePU, LOF/ECOD/PU-bagging SVM, 4 bộ ADBench mới, SAR và π thật, nhóm năm, tham chiếu quan sát được
- `du_lieu_cong_khai/` — 3 bộ dữ liệu ADBench (Bước 3)
- `kaggle_de_tai.ipynb` — notebook chạy trên Kaggle

Chạy trên máy (Python 3.10+):

    pip install numpy pandas scikit-learn scipy torch matplotlib pulearn shap
    python pu2026_final/chay_tat_ca.py --data du_lieu_diem_thi_2016-2025.zip --out ket_qua_chay

Thêm `--huan-luyen-puicl` nếu muốn tự huấn luyện lại PUICL (cần GPU, ~3–4 giờ).
Kết quả: `ket_qua_chay/` (Bước 1: buoc1_vu_that/, Bước 2: bench/ và cai_tien_v8/, Bước 3: mo_rong/gd1..gd5, SV-PU: mo_rong/svpu/diem_svpu.csv, bổ sung: mo_rong/bo_sung/).

Lưu ý: chạy đủ cả 8 bước trên CPU mất khoảng 6–8 giờ (bước 7–8 nặng nhất); trên Kaggle nên dùng Save & Run All.

## Đối chiếu với kết quả trong bài báo
- `ket_qua_tham_chieu/`: điểm thô (raw scores) đã dùng để làm mọi bảng trong bài báo và tệp Excel.
- `doi_chieu_ket_qua.py`: chạy `python doi_chieu_ket_qua.py ket_qua_chay` để so từng con số; notebook Kaggle tự chạy bước này và ghi `bao_cao_doi_chieu.txt`.
