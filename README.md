# 🏦 Santander Product Recommendation - BTL_AI



## 🎯 Giới Thiệu Dự Án

Dự án **Santander Product Recommendation** sử dụng Machine Learning để dự đoán sản phẩm ngân hàng mà khách hàng có khả năng mua thêm trong tháng tiếp theo. Đây là bài toán thực tế từ [Kaggle Competition](https://www.kaggle.com/c/santander-product-recommendation).

### Mục tiêu:
- Phân tích và tiền xử lý dữ liệu khách hàng ngân hàng Santander
- Xây dựng mô hình Machine Learning để dự đoán sản phẩm
- Sử dụng Ensemble Learning kết hợp nhiều mô hình (XGBoost, Naive Bayes, k-NN)
- Đạt được độ chính xác cao trong việc recommend top 7 sản phẩm cho mỗi khách hàng

---

## 📁 Cấu Trúc Thư Mục

```
BTL_AI/
├── README.md                    # File này - Hướng dẫn tổng quan
├── DEMO.md                      # Hướng dẫn demo chi tiết
├── requirements.txt             # Danh sách thư viện cần thiết
├── notebooks/                   # Jupyter notebooks
│   ├── bản_đã_chạy.ipynb       # Notebook đã chạy với kết quả
│   └── BTL_AI.ipynb            # Notebook gốc
├── docs/                        # Tài liệu
│   ├── GiaiThichCode.md        # Giải thích chi tiết từng cell code
│   └── BaoCao.pdf              # Báo cáo đồ án (nếu có)
├── data/                        # Dữ liệu (không upload lên GitHub vì quá lớn)
│   └── README.md               # Hướng dẫn tải dữ liệu
└── results/                     # Kết quả dự đoán
    └── submission.csv          # File submission mẫu
```

---

## 🛠️ Công Nghệ Sử Dụng

### Ngôn ngữ & Framework:
- **Python 3.8+**
- **Jupyter Notebook** - Môi trường phát triển

### Thư viện chính:
- **Polars** - Xử lý dữ liệu lớn hiệu quả
- **Pandas** - Thao tác dữ liệu
- **NumPy** - Tính toán số học
- **Scikit-learn** - Các thuật toán Machine Learning
- **XGBoost** - Gradient Boosting mạnh mẽ
- **Matplotlib & Seaborn** - Trực quan hóa dữ liệu

---

## 📊 Quy Trình Xử Lý

```mermaid
flowchart TD
    A[Bắt Đầu] --> B[Tải & Giải Nén Dữ Liệu]
    B --> C[Tiền Xử Lý Dữ Liệu]
    C --> C1[Xử Lý Null Values]
    C --> C2[Xử Lý Outliers]
    C --> C3[Label Encoding]
    C --> D[Feature Engineering]
    D --> D1[Tạo Days Feature]
    D --> D2[Tạo Lag Features]
    D --> E[Huấn Luyện Mô Hình]
    E --> E1[XGBoost]
    E --> E2[Naive Bayes]
    E --> E3[k-NN]
    E --> F[Ensemble Predictions]
    F --> G[Tạo Submission File]
    G --> H[Kết Thúc]
```

---

## 🚀 Hướng Dẫn Cài Đặt & Chạy

### Bước 1: Clone Repository

```bash
git clone https://github.com/nguyen-huy-hoang-1708/BTL_AI.git
cd BTL_AI
```

### Bước 2: Cài Đặt Thư Viện

```bash
pip install -r requirements.txt
```

### Bước 3: Tải Dữ Liệu

Do dữ liệu quá lớn (>1GB), không thể upload lên GitHub. Vui lòng:

1. Truy cập: https://www.kaggle.com/c/santander-product-recommendation/data
2. Tải các file:
   - `train_ver2.csv.zip`
   - `test_ver2.csv.zip`
   - `sample_submission.csv.zip`
3. Giải nén và đặt vào thư mục `data/`

### Bước 4: Chạy Notebook

```bash
jupyter notebook notebooks/final_santander_3thuatoan.ipynb
```

Hoặc trên Kaggle:
1. Upload notebook lên Kaggle
2. Add dataset "Santander Product Recommendation"
3. Run All Cells

---

## 📈 Kết Quả

### Hiệu suất mô hình:

| Mô hình | Trọng số Ensemble | Đặc điểm |
|---------|-------------------|----------|
| XGBoost | 50% | Mô hình mạnh nhất, xử lý tốt dữ liệu phức tạp |
| Gaussian Naive Bayes | 20% | Nhanh, phù hợp với dữ liệu liên tục |
| Bernoulli Naive Bayes | 20% | Tốt cho dữ liệu binary (sản phẩm có/không) |
| k-NN (k=5) | 10% | Bổ trợ dựa trên similar customers |

### Output:
- File `submission.csv` chứa top 7 sản phẩm dự đoán cho mỗi khách hàng
- Format: `ncodpers, added_products` (customer ID và danh sách sản phẩm)

---

## 📖 Tài Liệu Tham Khảo

- [Kaggle Competition](https://www.kaggle.com/c/santander-product-recommendation)
- [Polars Documentation](https://pola-rs.github.io/polars-book/)
- [XGBoost Documentation](https://xgboost.readthedocs.io/)
- [Scikit-learn User Guide](https://scikit-learn.org/stable/user_guide.html)

---

## 📝 Chi Tiết Kỹ Thuật

### Tiền Xử Lý Dữ Liệu:
1. **Xử lý Null Values:**
   - Age: Điền median theo nhóm
   - Antiguedad: Điền 0 cho khách hàng mới
   - Renta: Điền median theo tỉnh (nomprov)

2. **Xử lý Outliers:**
   - Age: Clip trong khoảng [18, 100]
   - Renta: Cap giá trị ngoại lệ bằng IQR method

3. **Feature Engineering:**
   - **Days Feature:** Chuyển đổi ngày thành số ngày từ epoch
   - **Lag Features:** Dữ liệu sản phẩm từ 1-5 tháng trước
   - **Target:** Sản phẩm mới mua (không owned ở tháng trước)

### Mô Hình:
- **XGBoost:** `max_depth=5, n_estimators=50, learning_rate=0.3`
- **Naive Bayes:** Gaussian & Bernoulli variants
- **k-NN:** `n_neighbors=5, weights='distance'`

---


## 📜 License

Dự án này được phát triển cho mục đích học tập trong môn Trí Tuệ Nhân Tạo.

