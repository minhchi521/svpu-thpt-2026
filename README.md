# SV-PU: phát hiện bất thường điểm thi THPT với rất ít nhãn (PU learning, k = 3–10)

Mã nguồn, trọng số và điểm thô của toàn bộ thực nghiệm trong bài báo. Thuật toán đề xuất **SV-PU** nằm ở `code/sv_pu.py`.

## Dữ liệu
- **Điểm thi THPT 2016–2025** (khoảng 725 MB, không để trên GitHub): tải tại
  [OneDrive PU2026_du_lieu]([https://sthuflitedu-my.sharepoint.com/:f:/r/personal/mit26102_ms_huflit_edu_vn/_layouts/15/onedrive.aspx?id=%2Fpersonal%2Fmit26102%5Fms%5Fhuflit%5Fedu%5Fvn%2FDocuments%2FPU2026%5Fdu%5Flieu&share=cgrczRz1vPXXTIQ2E8wVK9SfEgUC6%5FvO8q3VZ3v%5Fk2YqHwN4UQ](https://drive.google.com/drive/folders/126kv8ZJQfJPSlODSlp6p3-viT9J-CFLO?usp=sharing))
  → tệp `du_lieu_diem_thi_2016-2025.zip`.
- **7 bộ dữ liệu công khai ADBench** (fraud, annthyroid, cardio, mammography, pendigits, satellite, shuttle): có sẵn trong `du_lieu_cong_khai/`. Riêng `13_fraud.npz` (44 MB) được cắt thành `13_fraud.npz.part1`, `.part2`, `.part3` vì GitHub chỉ nhận tệp dưới 25 MB khi tải qua web; `chay_mo_rong.py` tự ghép lại khi chạy.

## Cách 1: xem kết quả trong 10 giây (không cần dữ liệu điểm thi, không cần chạy lại)
```bash
pip install numpy pandas scipy
python xem_nhanh_ket_qua.py
```
Tệp này đọc điểm thô trong `ket_qua_tham_chieu/` (điểm từng thế giới, từng k, từng mô hình, dùng để làm mọi bảng trong bài) và in bảng AP, ROC-AUC, Precision@20 của SV-PU và các mô hình so sánh trên 10 bộ dữ liệu.

## Cách 2: chạy lại toàn bộ trên Kaggle (khoảng 6–8 giờ CPU, không cần GPU)
1. Bấm **Code → Download ZIP** trên trang GitHub này; tải `du_lieu_diem_thi_2016-2025.zip` từ OneDrive.
2. Trên Kaggle: **Datasets → New Dataset**, tải lên cả hai tệp zip, rồi bấm Create.
3. **Code → New Notebook → File → Import Notebook**, chọn `kaggle_de_tai.ipynb`. Bấm **Add Input** để gắn dataset vừa tạo.
4. Settings: Internet **On**, Accelerator **None**. Sau đó bấm **Save Version → Save & Run All**.
5. Khi chạy xong, tải `ket_qua_de_tai.zip` ở tab Output. Bên trong có `bao_cao_doi_chieu.txt`, cho biết từng phần KHỚP hay LỆCH so với số trong bài báo.

## Cách 3: chạy lại trên máy (Python 3.10+)
```bash
pip install numpy pandas scikit-learn scipy torch matplotlib pulearn shap
python chay_tat_ca.py --data du_lieu_diem_thi_2016-2025.zip --out ket_qua_chay
python doi_chieu_ket_qua.py ket_qua_chay      # so từng con số với ket_qua_tham_chieu/
python xem_nhanh_ket_qua.py ket_qua_chay      # in bảng từ kết quả vừa chạy
```
Các mô hình không dùng mạng nơ-ron (Isolation Forest, Elkan–Noto, PU-bagging, Rocchio, SV-PU) cho kết quả khớp gần như tuyệt đối. nnPU, ScalePU, PUICL có thể lệch nhỏ (khoảng chữ số thứ 3) nếu khác phiên bản PyTorch hoặc chạy trên GPU.

## Cấu trúc thư mục
| Thư mục / tệp | Nội dung |
|---|---|
| `code/sv_pu.py` | Thuật toán đề xuất SV-PU |
| `code/` | Các mô hình so sánh và script thực nghiệm (`bench_svpu.py`: kiểm tra cuối SV-PU; `bench_bo_sung.py`: tinh chỉnh, mô hình mới, SAR/π, nhóm năm, tham chiếu quan sát được) |
| `chay_tat_ca.py` | Một lệnh chạy hết 8 bước (gọi `chay_toan_bo.py` → Bước 1 → `chay_mo_rong.py`) |
| `ma_goc/exam_anomaly_code.zip` | Mã xử lý dữ liệu và Bước 1 (vụ 2018) |
| `trong_so/puicl_trong_so_20000buoc.pt` | Trọng số PUICL rút gọn (20.000 bước) |
| `ben_ngoai/puicl_chinh_thuc/` | Gói PUICL chính thức của tác giả (giấy phép MIT), checkpoint `latest.pt` (124.999 bước) |
| `du_lieu_cong_khai/` | 7 bộ ADBench (.npz) |
| `ket_qua_tham_chieu/` | Điểm thô của mọi thực nghiệm trong bài báo |
| `xem_nhanh_ket_qua.py`, `doi_chieu_ket_qua.py` | Xem nhanh và đối chiếu kết quả |
| `kaggle_de_tai.ipynb` | Notebook chạy trên Kaggle |

---
**English summary.** Code, checkpoints and raw per-world scores for the SV-PU paper (PU learning with k = 3–10 labels on Vietnamese national exam scores). Quick look in ~10 s: `python xem_nhanh_ket_qua.py`. Full reproduction (~6–8 h CPU): download the exam data from the OneDrive link above, then run `python chay_tat_ca.py --data du_lieu_diem_thi_2016-2025.zip --out ket_qua_chay` followed by `python doi_chieu_ket_qua.py ket_qua_chay` to compare every number with `ket_qua_tham_chieu/`.
