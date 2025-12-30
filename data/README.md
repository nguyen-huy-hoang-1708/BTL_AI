# Hướng Dẫn Tải Dữ Liệu

## ⚠️ Lưu ý quan trọng

Dữ liệu dự án có dung lượng lớn (>1GB) nên **không được upload lên GitHub**.

## 📥 Cách tải dữ liệu:

### Phương án 1: Tải từ Kaggle (Khuyến nghị)

1. Truy cập: https://www.kaggle.com/c/santander-product-recommendation/data
2. Đăng nhập tài khoản Kaggle (hoặc tạo tài khoản mới - miễn phí)
3. Tải các file sau:
   - `train_ver2.csv.zip` (~640 MB)
   - `test_ver2.csv.zip` (~100 MB)
   - `sample_submission.csv.zip` (~15 MB)

4. Giải nén và đặt vào thư mục này (`data/`)

### Phương án 2: Chạy trực tiếp trên Kaggle

Nếu máy không đủ mạnh, bạn có thể:
1. Upload notebook lên Kaggle
2. Sử dụng dataset có sẵn trên Kaggle (không cần tải về)
3. Chạy miễn phí với GPU/TPU của Kaggle

## 📂 Cấu trúc thư mục sau khi tải:

```
data/
├── README.md (file này)
├── train_ver2.csv
├── test_ver2.csv
└── sample_submission.csv
```

## 💡 Mô tả dữ liệu:

- **train_ver2.csv**: Dữ liệu huấn luyện (13.6M rows, 48 columns)
- **test_ver2.csv**: Dữ liệu test (929K rows, 24 columns)
- **sample_submission.csv**: Định dạng file submission mẫu

Xem chi tiết các cột tại: https://www.kaggle.com/c/santander-product-recommendation/data
