# 🎥 Hướng Dẫn Demo Dự Án Santander Product Recommendation

## 📋 Mục Lục
1. [Chuẩn Bị Môi Trường]
2. [Chạy Demo Trên Máy Cá Nhân]
3. [Chạy Demo Trên Kaggle]
4. [Giải Thích Kết Quả]

---

## 🛠️ Chuẩn Bị Môi Trường

### Yêu cầu hệ thống:
- **RAM:** Tối thiểu 8GB (khuyến nghị 16GB)
- **Dung lượng:** Ít nhất 3GB trống
- **Python:** Version 3.8 trở lên
- **Jupyter Notebook** hoặc **JupyterLab**

### Kiểm tra Python version:
```bash
python --version
# Hoặc
python3 --version
```

---

## 💻 Chạy Demo Trên Máy Cá Nhân

### Bước 1: Clone Repository
```bash
git clone https://github.com/[your-username]/BTL_AI.git
cd BTL_AI
```

### Bước 2: Tạo Virtual Environment (Khuyến nghị)
```bash
# Tạo virtual environment
python -m venv venv

# Kích hoạt virtual environment
# Trên Windows:
venv\Scripts\activate
# Trên macOS/Linux:
source venv/bin/activate
```

### Bước 3: Cài Đặt Dependencies
```bash
pip install -r requirements.txt
```

### Bước 4: Tải Dữ Liệu
1. Truy cập: https://www.kaggle.com/c/santander-product-recommendation/data
2. Tải 3 file: `train_ver2.csv.zip`, `test_ver2.csv.zip`, `sample_submission.csv.zip`
3. Giải nén và đặt vào thư mục `data/`

### Bước 5: Chạy Jupyter Notebook
```bash
jupyter notebook notebooks/bản_đã_chạy.ipynb
```

### Bước 6: Chạy Code
**Option 1: Chạy toàn bộ**
- Menu: `Kernel` → `Restart & Run All`

**Option 2: Chạy từng cell**
- Nhấn `Shift + Enter` để chạy từng cell

### Thời gian chạy dự kiến:
- ✅ Cells 1-31 (Preprocessing): ~10-15 phút
- ✅ Cells 32-46 (Feature Engineering): ~5-10 phút
- ✅ Cell 47 (Training): ~30-45 phút
- ✅ Cells 48-49 (Prediction): ~10-15 phút
- **Tổng:** Khoảng 1-1.5 giờ

---

## ☁️ Chạy Demo Trên Kaggle (Khuyến nghị)

### Ưu điểm:
- ✅ Không cần cài đặt gì
- ✅ Không cần tải dữ liệu
- ✅ Có GPU/TPU miễn phí
- ✅ Chạy nhanh hơn

### Các bước:

#### Bước 1: Tạo Tài Khoản Kaggle
- Truy cập: https://www.kaggle.com
- Đăng ký miễn phí (dùng email hoặc Google)

#### Bước 2: Upload Notebook
1. Vào: https://www.kaggle.com/code
2. Click `New Notebook`
3. Click `File` → `Upload Notebook`
4. Chọn file `notebooks/bản_đã_chạy.ipynb`

#### Bước 3: Add Dataset
1. Bên phải màn hình, click `+ Add Data`
2. Tìm kiếm: `santander-product-recommendation`
3. Click `Add` dataset chính thức

#### Bước 4: Chạy Notebook
1. Sửa đường dẫn trong Cell 1:
```python
# Thay đổi từ:
input_dir = "/kaggle/input/santander-product-recommendation/"
output_dir = "/kaggle/working/"

# Không cần giải nén trên Kaggle, data đã có sẵn!
# Xóa hoặc comment phần giải nén zip
```

2. Click `Run All` hoặc nhấn `Shift + Enter` từng cell

#### Bước 5: Lưu Kết Quả
- Kết quả sẽ được lưu tại `/kaggle/working/submission.csv`
- Download về: Click `Output` tab → `Download`


## 📊 Giải Thích Kết Quả

### Output Chính:

#### 1. File Submission (`submission.csv`)
```csv
ncodpers,added_products
15889,ind_recibo_ult1 ind_nom_pens_ult1 ind_nomina_ult1 ...
15890,ind_cco_fin_ult1 ind_recibo_ult1 ind_tjcr_fin_ult1 ...
...
```

**Ý nghĩa:**
- Mỗi dòng = 1 khách hàng
- 7 sản phẩm được recommend (xác suất cao nhất)
- Chỉ recommend sản phẩm **chưa sở hữu**

#### 2. Training Progress
Trong quá trình chạy, bạn sẽ thấy:
```
Training XGBoost...
[100%] 50/50 [00:30<00:00]

Training Gaussian Naive Bayes...
Training Bernoulli Naive Bayes...
Training k-NN...

Ensemble predictions created!
```

#### 3. Metrics
- Không có validation set trong code này (do giới hạn thời gian)
- Đánh giá thực tế: Submit lên Kaggle để xem MAP@7 score

---

## ⚠️ Xử Lý Lỗi Thường Gặp

### Lỗi 1: Out of Memory
**Triệu chứng:** `MemoryError` hoặc kernel crash

**Giải pháp:**
- Chạy trên Kaggle (có 16GB RAM)
- Giảm `n_estimators` trong XGBoost
- Xóa biến không dùng: `del df; gc.collect()`

### Lỗi 2: Module Not Found
**Triệu chứng:** `ModuleNotFoundError: No module named 'polars'`

**Giải pháp:**
```bash
pip install -r requirements.txt
# Hoặc cài riêng:
pip install polars
```

### Lỗi 3: File Not Found
**Triệu chứng:** `FileNotFoundError: train_ver2.csv`

**Giải pháp:**
- Kiểm tra dữ liệu đã tải về chưa
- Đảm bảo đường dẫn đúng
- Giải nén file zip

### Lỗi 4: Kernel Died
**Triệu chứng:** Kernel crashes khi training

**Giải pháp:**
- Restart kernel: `Kernel` → `Restart & Clear Output`
- Chạy từng cell nhỏ thay vì Run All
- Giảm kích thước training data

