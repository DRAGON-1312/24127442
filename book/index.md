# Tiền xử lý dữ liệu

**Cao Hoàng Long — MSSV 24127442**

Đồ án Data Mining khảo sát thống kê, thiết kế pipeline tiền xử lý và đánh giá
tác động định lượng cho dữ liệu bảng và văn bản theo thiết kế V3.

```{note}
Đây là trang khởi tạo của Phase 1 (Setup). Các thí nghiệm chưa được thực hiện;
trang này chưa phải bản nộp bài hoàn chỉnh. Trạng thái triển khai công khai
được xác nhận riêng sau khi GitHub Pages chạy thành công.
```

## Dữ liệu dự kiến

- **Hotel Booking Demand**: dữ liệu đặt phòng khách sạn, dự đoán `is_canceled`.
  Nguồn: [Kaggle — jessemostipak/hotel-booking-demand](https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand).
- **IMDb**: đánh giá phim với hai nhãn cảm xúc. Dùng train làm development và test
  làm holdout. Nguồn: [Hugging Face — stanfordnlp/imdb](https://huggingface.co/datasets/stanfordnlp/imdb).

Phase 2 sẽ cố định version/SHA-256 của Hotel và revision của IMDb, kiểm tra điều
kiện dữ liệu, loại trùng và chia tập. Phase 1 không tải dữ liệu.

## Cấu trúc chương theo V3

1. `01_EDA_tabular.ipynb`: phân phối, tương quan và giá trị thiếu.
2. `02_preprocessing_tabular.ipynb`: tiền xử lý, lựa chọn đặc trưng và đánh giá.
3. `03_EDA_text.ipynb`: thống kê văn bản và phân phối Zipf.
4. `04_preprocessing_text.ipynb`: chuẩn hóa, tokenization và biểu diễn văn bản.
5. `report.md`: so sánh tổng hợp, thảo luận, hạn chế và kết luận.

Các chương sẽ được đưa vào mục lục khi có nội dung ở phase tương ứng. Bản cuối
phải chạy sạch toàn bộ notebook với `FAST=False`, có đầy đủ bảng kết quả và
vượt qua kiểm tra xuất bản trong GitHub Actions. CI chỉ dựng book từ output đã
chạy local, không thực thi lại notebook.
