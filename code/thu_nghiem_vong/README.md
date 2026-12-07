# Các lần thử trong quá trình cải tiến (chỉ trên BỘ PHÁT TRIỂN, hạt giống 3031)
Giữ lại để minh bạch: mọi ý tưởng đã thử, kể cả ý tưởng bị bỏ. Kết quả nằm trong `ket_qua/cai_tien_v8/diem_dev.csv`.
Chạy trong thư mục này, theo thứ tự (cần `PU2026_OUT` trỏ tới thư mục có `worlds_dev.pkl`, tạo bằng `python ../dev_worlds.py dev 8`):
1. `screen0.py`: mốc so sánh (mô hình cũ, ScalePU gốc, V1)
2. `screen.py`: bộ chấm tuyến tính với x / |x| / cả hai  → chọn V2 (x, có AW)
3. `screen2.py`: số epoch, tốc độ học, gán nhãn giả, trộn Isolation Forest
4. `screen3.py`: weight decay (→ V3), khởi tạo + neo theo hướng nguyên mẫu (→ V4)
5. `screen4.py`: phép thử tách riêng (chỉ nguyên mẫu; bỏ AW; bỏ phạt phương sai/hình học)
6. `screen5.py`: thử thêm trên nền nguyên mẫu (lặp, Fisher, nhãn giả + ScalePU, trộn IF): không cải thiện → dừng
Bộ kiểm tra cuối (hạt giống 4049) KHÔNG được dùng ở bất kỳ bước nào ở đây.
