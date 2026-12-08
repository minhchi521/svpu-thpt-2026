# SV-PU: phát hiện bất thường điểm thi THPT với rất ít nhãn (PU learning, k = 3–10)

Kho này chứa toàn bộ mã nguồn, trọng số mô hình và điểm thô của mọi thực nghiệm trong bài báo. Thuật toán đề xuất **SV-PU** nằm ở `code/sv_pu.py`.

**Chọn cách phù hợp với bạn:**

| Cách | Bạn muốn | Cần dữ liệu điểm thi? | Cần cài đặt? | Thời gian |
|---|---|---|---|---|
| [1](#cach-1) | Xem bảng kết quả của bài báo | Không | Python | khoảng 1 phút |
| [2](#cach-2) | Chạy lại toàn bộ, không cần máy mạnh | Có | Không (chạy trên web Kaggle) | 6–8 giờ |
| [3](#cach-3) | Chạy lại toàn bộ trên máy của mình | Có | Python | 6–8 giờ |
| [4](#cach-4) | Huấn luyện lại cả hai bộ trọng số PUICL | Có | Python + GPU | thêm 1,5 giờ (GPU) đến vài ngày (CPU) |

---

## Bước chuẩn bị chung

### A. Tải mã nguồn từ GitHub
1. Ở đầu trang GitHub này, bấm nút xanh **`<> Code`**.
2. Chọn **Download ZIP**. Bạn sẽ nhận được tệp `svpu-thpt-2026-main.zip` (khoảng 60 MB).
3. Giải nén tệp ZIP (chuột phải → *Extract All* / *Giải nén*). Bạn được thư mục `svpu-thpt-2026-main`.

### B. Tải dữ liệu điểm thi (chỉ cần cho Cách 2, 3, 4)
1. Mở thư mục Google Drive: [PU2026_du_lieu](https://drive.google.com/drive/folders/126kv8ZJQfJPSlODSlp6p3-viT9J-CFLO?usp=sharing).
2. Chuột phải vào tệp **`du_lieu_diem_thi_2016-2025.zip`** (khoảng 200 MB) → **Tải xuống**.
3. Google sẽ báo không quét được virus vì tệp lớn. Bấm **Vẫn tải xuống**.
4. **Không cần giải nén** tệp này; chương trình tự đọc tệp ZIP.

### C. Cài Python (chỉ cần cho Cách 1, 3, 4)
1. Tải Python **3.10 trở lên** tại <https://www.python.org/downloads/>.
2. Khi cài trên Windows, **tick ô "Add Python to PATH"** ở màn hình đầu tiên.
3. Mở cửa sổ lệnh **ngay trong thư mục mã nguồn**:
   - **Windows:** mở thư mục `svpu-thpt-2026-main` trong File Explorer, bấm vào thanh địa chỉ, gõ `cmd` rồi Enter.
   - **macOS:** chuột phải vào thư mục → *New Terminal at Folder*.
   - **Linux:** chuột phải trong thư mục → *Open in Terminal*.
4. Kiểm tra bằng lệnh `python --version` (macOS/Linux có thể phải gõ `python3`). Màn hình phải hiện `Python 3.10` hoặc mới hơn.

---

<a id="cach-1"></a>
## Cách 1: xem kết quả trong 1 phút (không cần dữ liệu điểm thi)

1. Làm bước chuẩn bị **A** và **C**.
2. Trong cửa sổ lệnh, gõ lần lượt:
   ```bash
   pip install numpy pandas scipy
   python xem_nhanh_ket_qua.py
   ```
3. Kết quả hiện trên màn hình gồm 4 phần:
   - bảng **AP** trung bình theo 10 bộ dữ liệu × 9 mô hình;
   - bảng **ROC-AUC** và bảng **Precision@20** với cùng cấu trúc;
   - so sánh SV-PU với từng mô hình: chênh lệch AP, số thế giới SV-PU thắng (trên 120) và giá trị p của kiểm định Wilcoxon.

Tệp này đọc điểm thô đã lưu trong `ket_qua_tham_chieu/`, gồm điểm của từng thế giới, từng k và từng mô hình. Đây chính là dữ liệu dùng để lập mọi bảng trong bài báo.

---

<a id="cach-2"></a>
## Cách 2: chạy lại toàn bộ trên Kaggle (miễn phí, không cần máy mạnh)

**Cần có:** tài khoản Kaggle (miễn phí) đã xác minh số điện thoại, để được bật Internet trong notebook.

**Bước 1. Chuẩn bị tệp.** Làm bước chuẩn bị **A** (chỉ cần giữ tệp `svpu-thpt-2026-main.zip`, không cần giải nén) và **B**.

**Bước 2. Tạo dataset trên Kaggle.**
1. Vào <https://www.kaggle.com>, chọn **Create → New Dataset**.
2. Kéo hai tệp `svpu-thpt-2026-main.zip` và `du_lieu_diem_thi_2016-2025.zip` vào.
3. Đặt tên, ví dụ `svpu-thpt-2026`, để chế độ **Private**, rồi bấm **Create**.
4. Chờ vài phút đến khi Kaggle xử lý xong. Kaggle có thể tự giải nén các tệp ZIP; điều này không ảnh hưởng gì.

**Bước 3. Tạo notebook.**
1. Ở trang dataset vừa tạo, bấm **New Notebook** (hoặc **Code → New Notebook**). Notebook mới sẽ tự gắn dataset.
2. Trong notebook: **File → Import Notebook** → chọn tệp `kaggle_de_tai.ipynb` trong thư mục mã nguồn đã giải nén → **Import**.
3. Kiểm tra khung bên phải, mục **Input**: phải thấy dataset vừa tạo. Nếu không thấy, bấm **Add Input → Your Work → Datasets** rồi bấm dấu **+** cạnh dataset.

**Bước 4. Cài đặt.** Trong khung bên phải, hoặc menu **Settings**:
- **Internet: On.** Nếu trong menu Settings thấy dòng "Turn off internet" nghĩa là Internet đã bật.
- **Accelerator: None.** Mọi kết quả trong bài báo được chạy bằng CPU.

**Bước 5. Chạy.**
1. Bấm **Save Version** ở góc trên bên phải.
2. Chọn **Save & Run All (Commit)** → **Save**.
3. Có thể đóng trình duyệt; Kaggle tự chạy khoảng **6–8 giờ** (giới hạn của Kaggle là 12 giờ).
4. Nếu chỉ vài phút đã xong thì là bị lỗi. Xem tệp `nhat_ky_chay.txt` ở bước 6 để biết lỗi ở đâu.

**Bước 6. Lấy kết quả.**
1. Vào lại notebook, chọn phiên bản vừa chạy → tab **Output**.
2. Tải tệp **`ket_qua_de_tai.zip`**. Bên trong có:
   - `bao_cao_doi_chieu.txt`: mỗi phần thực nghiệm được ghi **KHỚP** hoặc **LỆCH** so với số trong bài báo, kèm độ lệch lớn nhất;
   - `nhat_ky_chay.txt`: toàn bộ quá trình chạy;
   - các thư mục kết quả: `buoc1_vu_that/` (vụ 2018), `bench/` (bãi thử mô phỏng), `mo_rong/gd1…gd5` (dữ liệu công khai, kiểu gian lận, π, giấu tỉnh, PUICL theo k), `mo_rong/svpu/` (SV-PU), `mo_rong/bo_sung/` (thực nghiệm bổ sung).

---

<a id="cach-3"></a>
## Cách 3: chạy lại toàn bộ trên máy của mình

1. Làm bước chuẩn bị **A**, **B**, **C**. Chép tệp `du_lieu_diem_thi_2016-2025.zip` vào thư mục `svpu-thpt-2026-main`.
2. Cài thư viện (chỉ làm một lần, khoảng 5–10 phút):
   ```bash
   pip install numpy pandas scikit-learn scipy torch matplotlib pulearn shap
   ```
3. Chạy toàn bộ 8 bước (khoảng 6–8 giờ trên CPU 4 nhân; để máy chạy, không cho máy ngủ):
   ```bash
   python chay_tat_ca.py --data du_lieu_diem_thi_2016-2025.zip --out ket_qua_chay
   ```
   Màn hình sẽ in lần lượt `Bước 1/8 … Bước 8/8`. Nếu bị tắt giữa chừng, **chạy lại đúng lệnh trên**; chương trình bỏ qua phần đã xong và chạy tiếp phần còn lại.
4. Đối chiếu với bài báo:
   ```bash
   python doi_chieu_ket_qua.py ket_qua_chay
   python xem_nhanh_ket_qua.py ket_qua_chay
   ```
   Lệnh thứ nhất so từng con số và ghi ra `ket_qua_chay/bao_cao_doi_chieu.txt`. Lệnh thứ hai in bảng kết quả từ lần chạy của bạn, giống Cách 1.

---

<a id="cach-4"></a>
## Cách 4: huấn luyện lại cả hai bộ trọng số PUICL từ đầu

Các cách trên dùng hai bộ trọng số PUICL có sẵn trong kho. Nếu muốn kiểm tra cả bước huấn luyện:

### 4a. Bản rút gọn 20.000 bước
Đây là bản cài đặt lại của nhóm tác giả bài báo, mã ở `code/puicl.py`. Huấn luyện mất khoảng **1,5 giờ trên GPU**, hoặc **3–5 ngày trên CPU**.

**Trên Kaggle:**
1. Làm Cách 2 đến hết Bước 3.
2. Trong ô code đầu tiên của notebook, sửa `HUAN_LUYEN_PUICL = False` thành `HUAN_LUYEN_PUICL = True`.
3. Ở Bước 4, chọn **Accelerator: GPU T4 x2** thay vì None.
4. Làm tiếp Bước 5 và 6 như Cách 2.

**Trên máy:**
1. Làm Cách 3, nhưng ở bước 3 thêm `--huan-luyen-puicl`:
   ```bash
   python chay_tat_ca.py --data du_lieu_diem_thi_2016-2025.zip --out ket_qua_chay --huan-luyen-puicl
   ```
2. Trọng số mới được lưu ở `ket_qua_chay/puicl_ckpt_day-du.pt` và tự được dùng cho mọi thực nghiệm phía sau. Quá trình huấn luyện có lưu giữa chừng: nếu bị dừng, chạy lại đúng lệnh để học tiếp.

### 4b. Bản chính thức 125.000 bước
Đây là bản do tác giả PUICL huấn luyện: 100 giai đoạn × 1.000 bước, cộng 25.000 bước cuối. Tác giả dùng 2 GPU H100.
1. Lấy mã huấn luyện từ kho của tác giả: <https://github.com/qinglong-tian/puicl> (thư mục `train/`, `simplified_prior/` và tệp `run_pretrain_two_phase_hpc_v2.sbatch`).
2. Huấn luyện theo hướng dẫn trong kho đó.
3. Chép tệp `latest.pt` thu được đè lên `ben_ngoai/puicl_chinh_thuc/checkpoints/latest.pt` trong kho này.
4. Chạy lại theo Cách 2 hoặc Cách 3.

**Lưu ý:** huấn luyện mạng nơ-ron trên GPU không cho ra trọng số giống hệt từng bit, nên các dòng PUICL có thể lệch nhẹ so với bài báo; `bao_cao_doi_chieu.txt` sẽ ghi LỆCH ở những dòng này. Các mô hình còn lại, kể cả SV-PU, không phụ thuộc PUICL nên vẫn khớp.

---

## Kết quả thế nào là "khớp"?
`doi_chieu_ket_qua.py` chia mô hình thành hai nhóm:
- **Nhóm 1, tất định** (Isolation Forest, PU-bagging, Rocchio, LOF, PU-bagging SVM, PUICL khi chỉ suy luận, V4, các luật): phải khớp **100% từng dòng**, lệch ≤ 0,001.
- **Nhóm 2, phụ thuộc môi trường**: các mạng nơ-ron huấn luyện (nnPU, ScalePU, V0–V3); Elkan–Noto, vì hồi quy logistic có thể dừng ở nghiệm hơi khác tùy thư viện tính toán của CPU; SV-PU, vì dùng Elkan–Noto làm một chuyên gia; ECOD, vì thứ tự các điểm hòa; và ba mô hình rừng ngẫu nhiên của mã gốc Bước 1, vốn thay đổi theo phiên bản scikit-learn. Từng dòng có thể lệch. Điều cần xem là **ô trung bình trong bảng** có giữ nguyên không: với SV-PU và Elkan–Noto thường chỉ lệch ≤ 0,002; nnPU có thể lệch vài phần trăm.

Ví dụ một lần chạy lại trên Kaggle (12/2026): nhóm 1 khớp 6318/6318 dòng; các ô trung bình AP của SV-PU trên 10 bộ dữ liệu lệch nhiều nhất 0,001; mọi kết luận kiểm định giữ nguyên.

## Lỗi thường gặp
| Hiện tượng | Cách xử lý |
|---|---|
| `'python' is not recognized…` | Cài lại Python và tick "Add Python to PATH", hoặc thử gõ `py` thay cho `python`. |
| `ModuleNotFoundError: No module named …` | Chạy lại lệnh `pip install …` ở bước tương ứng. |
| Kaggle chạy vài phút đã xong | Mở `nhat_ky_chay.txt` trong Output, xem dòng `LỖI ở bước …`; thường do chưa gắn dataset (Bước 3) hoặc chưa bật Internet (Bước 4). |
| Kaggle không thấy dataset khi Add Input | Mở trang dataset và bấm **New Notebook** ngay tại đó (Bước 3.1). |
| Google Drive không cho tải | Đăng nhập Google rồi thử lại, hoặc chọn **Vẫn tải xuống** khi có cảnh báo virus. |

## Siêu tham số các mô hình
Giống Bảng "Siêu tham số các mô hình" trong bài báo. Mọi mô hình dùng cùng ma trận đặc trưng đã chuẩn hóa (dữ liệu THPT: 17 đặc trưng; ADBench: chuẩn hóa z theo từng cột). Hạt giống ngẫu nhiên đặt theo từng thế giới.

| Mô hình | Siêu tham số | Vị trí trong code |
|---|---|---|
| Isolation Forest | 300 cây (`n_estimators=300`), các mặc định khác của scikit-learn, không dùng nhãn | `code/pu_models2026.py` |
| Elkan–Noto | hồi quy logistic, `class_weight='balanced'`, tối đa 2.000 vòng lặp; điểm = g(x) | `code/pu_models2026.py` |
| PU-bagging | T = 50 vòng; mỗi vòng lấy K = max(k, 10) mẫu không nhãn làm âm tạm thời; hồi quy logistic cân bằng, tối đa 1.000 vòng lặp; điểm = trung bình trên các vòng mà mẫu không bị rút | `code/pu_models2026.py` |
| **PU-bagging (SVM)** | như PU-bagging (T = 50, K = max(k, 10)) nhưng bộ phân loại là SVM nhân RBF: `gamma='scale'` (γ = 1/(d·Var(X))), C = 1, `class_weight='balanced'` | `code/bench_bo_sung.py`, hàm `pu_bag_svm` |
| **LOF** | `n_neighbors=20`, khoảng cách Euclid, các mặc định khác của scikit-learn; khớp trên mọi đơn vị của thế giới, không dùng nhãn; điểm = −`negative_outlier_factor_` | `code/bench_bo_sung.py`, hàm `lof` |
| **ECOD** | không có siêu tham số; hạng thực nghiệm theo từng đặc trưng (điểm hòa xếp theo thứ tự xuất hiện); điểm = giá trị lớn nhất trong ba tổng −log xác suất đuôi trái, đuôi phải và đuôi chọn theo độ lệch | `code/bench_bo_sung.py`, hàm `ecod` |
| Rocchio | không tham số: s(x) = vᵀx (v là hướng nguyên mẫu); Rocchio-AW thêm trọng số w = 1 − r⁴ theo hạng Isolation Forest | `code/scalepu_plus.py` (`chi_nguyen_mau`), `code/bench_bo_sung.py` (`rocchio_w1`) |
| nnPU, ScalePU | MLP 17→64→32→1 (ReLU); π = 0,05; 100 epoch; Adam, tốc độ học 10⁻³; weight decay 10⁻³ chỉ trên lớp phân loại; lô không nhãn 256; ScalePU: λ = 0,5, γ = 0,1, β = 1, m = σ = 1 | `code/pu_models2026.py` |
| nnPU, ScalePU (tinh chỉnh) | lưới tốc độ học {10⁻³, 3×10⁻⁴} × weight decay {10⁻⁴, 10⁻³, 10⁻²} trên thế giới phát triển (hạt giống 1212), chọn theo AP; bản trong bài: tốc độ học 3×10⁻⁴, weight decay 10⁻² cho cả hai | `code/bench_bo_sung.py` (MODE=tune) |
| V1–V4 | V1: như ScalePU, đầu vào \|x\|, 30 epoch, w = 1 − r⁴; V2: bộ chấm tuyến tính 18 tham số, 30 epoch, tốc độ học 10⁻², weight decay 10⁻³; V3: V2 với weight decay 0,1; V4: V2 khởi tạo bằng hướng nguyên mẫu, phạt λ‖w − v‖², λ = 1 | `code/scalepu_plus.py` |
| PUICL (rút gọn) | 6 khối, e = 128, 8 đầu, FFN 256; 20.000 bước, lô 24; 1.226.882 tham số | `code/puicl.py`, `trong_so/` |
| PUICL (chính thức) | checkpoint của tác giả (124.999 bước), dùng nguyên, chỉ suy luận; điểm = 1 − P(ngoại lai) | `ben_ngoai/puicl_chinh_thuc/` |
| **SV-PU** | 4 chuyên gia {Rocchio-AW, PU-bagging, Elkan–Noto, Isolation Forest}; giấu lần lượt từng nhãn dương, r = hạng phân vị của nó trong tập không nhãn; chất lượng q = tỷ lệ r ≥ 0,95 + 10⁻³·trung bình r; trọng số softmax(q/τ), τ = 0,1; điểm cuối = tổng có trọng số của hạng đã chuẩn hóa | `code/sv_pu.py` |

Lưu ý: bước tinh chỉnh nnPU/ScalePU dùng mạng nơ-ron nên khi chạy lại ở máy khác có thể chọn cấu hình khác. Ví dụ, lần chạy lại trên Kaggle (12/2026) chọn weight decay 10⁻⁴ cho nnPU. Kết luận "nnPU, ScalePU vẫn kém xa PU-bagging" không đổi.

## Cấu trúc thư mục
| Thư mục / tệp | Nội dung |
|---|---|
| `code/sv_pu.py` | Thuật toán đề xuất SV-PU |
| `code/` | Các mô hình so sánh và script thực nghiệm (`bench_svpu.py`: kiểm tra cuối SV-PU; `bench_bo_sung.py`: tinh chỉnh, mô hình mới, SAR/π, nhóm năm, tham chiếu quan sát được) |
| `chay_tat_ca.py` | Một lệnh chạy hết 8 bước (gọi `chay_toan_bo.py` → Bước 1 → `chay_mo_rong.py`) |
| `ma_goc/exam_anomaly_code.zip` | Mã xử lý dữ liệu và Bước 1 (vụ 2018) |
| `trong_so/puicl_trong_so_20000buoc.pt` | Trọng số PUICL rút gọn (20.000 bước) |
| `ben_ngoai/puicl_chinh_thuc/` | Gói PUICL chính thức của tác giả (giấy phép MIT), checkpoint `latest.pt` (124.999 bước) |
| `du_lieu_cong_khai/` | 7 bộ ADBench (.npz). Riêng `13_fraud.npz` (44 MB) được cắt thành `13_fraud.npz.part1`, `.part2`, `.part3` vì GitHub web chỉ nhận tệp dưới 25 MB; chương trình tự ghép lại khi chạy. |
| `ket_qua_tham_chieu/` | Điểm thô của mọi thực nghiệm trong bài báo |
| `xem_nhanh_ket_qua.py` | Xem nhanh bảng kết quả (Cách 1) |
| `doi_chieu_ket_qua.py` | So từng con số của lần chạy mới với bài báo |
| `kaggle_de_tai.ipynb` | Notebook chạy trên Kaggle (Cách 2, 4a) |

---

## English quick guide
1. **Quick look (~1 min, no exam data needed):** download this repository (`Code → Download ZIP`), unzip, then run `pip install numpy pandas scipy` and `python xem_nhanh_ket_qua.py`.
2. **Full re-run on Kaggle (~6–8 h, CPU):** download the exam data `du_lieu_diem_thi_2016-2025.zip` from the [Google Drive folder](https://drive.google.com/drive/folders/126kv8ZJQfJPSlODSlp6p3-viT9J-CFLO?usp=sharing). Upload it and the repository ZIP as a Kaggle dataset, open a new notebook from that dataset, import `kaggle_de_tai.ipynb`, set Internet **On** and Accelerator **None**, then click **Save Version → Save & Run All**. Download `ket_qua_de_tai.zip` from the Output tab; `bao_cao_doi_chieu.txt` marks every part as KHỚP (match) or LỆCH (mismatch).
3. **Full re-run locally:** `pip install numpy pandas scikit-learn scipy torch matplotlib pulearn shap`, then `python chay_tat_ca.py --data du_lieu_diem_thi_2016-2025.zip --out ket_qua_chay` and `python doi_chieu_ket_qua.py ket_qua_chay`.
4. **Hyperparameters** of every model (incl. LOF, ECOD, PU-bagging with SVM, SV-PU) are listed in the section "Siêu tham số các mô hình" above, with the file where each is set.
5. **Retrain PUICL:** add `--huan-luyen-puicl` (or set `HUAN_LUYEN_PUICL = True` with a GPU on Kaggle) to retrain the 20k-step checkpoint. For the official 125k-step checkpoint, train with the authors' code at <https://github.com/qinglong-tian/puicl> and replace `ben_ngoai/puicl_chinh_thuc/checkpoints/latest.pt`.
