# Giải Thích Chi Tiết Các Khối Code Trong Dự Án Santander Product Recommendation

## Tổng Quan Dự Án

Dự án này sử dụng **machine learning** (học máy: kỹ thuật AI cho phép máy tính học từ dữ liệu để dự đoán) để dự đoán sản phẩm ngân hàng mà khách hàng có khả năng mua thêm. Code được viết bằng Python, sử dụng **Polars** (thư viện DataFrame nhanh với Rust backend) cho xử lý dữ liệu lớn và các thuật toán **ensemble learning** (học kết hợp: kết hợp nhiều mô hình để cải thiện độ chính xác).

## Sơ Đồ Luồng Hoạt Động

Dưới đây là sơ đồ luồng hoạt động tổng thể của dự án, mô tả quy trình từ xử lý dữ liệu đến tạo file submission:

```mermaid
flowchart TD
    A[Bắt Đầu] --> B[Import Thư Viện & Thiết Lập Đường Dẫn]
    B --> C[Tải Dữ Liệu Huấn Luyện & Kiểm Tra]
    C --> D[Xử Lý Dữ Liệu Sơ Bộ]
    D --> D1[Xử Lý Giá Trị Null]
    D --> D2[Xử Lý Giá Trị Ngoại Lệ]
    D --> D3[Mã Hóa Nhãn Các Cột Phân Loại]
    D --> E[Kỹ Thuật Tính Năng]
    E --> E1[Tạo Tính Năng Ngày]
    E --> E2[Tạo Tính Năng Lag]
    E --> E3[Chuẩn Bị Biến Mục Tiêu]
    E --> F[Chuẩn Bị Tập Dữ Liệu Huấn Luyện/Kiểm Tra]
    F --> G[Huấn Luyện Mô Hình]
    G --> G1[Huấn Luyện XGBoost]
    G --> G2[Huấn Luyện Naive Bayes]
    G --> G3[Huấn Luyện k-Nearest Neighbors]
    G --> H[Tạo Dự Đoán Ensemble]
    H --> I[Chuẩn Bị Dữ Liệu Submission]
    I --> I1[Lọc Chỉ Sản Phẩm Mới]
    I --> I2[Chọn Top 7 Sản Phẩm Cho Mỗi Khách Hàng]
    I --> I3[Tạo File CSV Submission]
    I --> J[Kết Thúc]
    
    style A fill:#e1f5fe
    style J fill:#e1f5fe
    style D fill:#fff3e0
    style E fill:#fff3e0
    style G fill:#e8f5e8
    style H fill:#e8f5e8
    style I fill:#f3e5f5
```

**Giải thích sơ đồ:**
- **Xanh nhạt (Xử Lý Dữ Liệu):** Các bước xử lý dữ liệu thô thành dữ liệu sạch và có tính năng.
- **Xanh lá (Mô Hình Hóa):** Các bước xây dựng và huấn luyện mô hình học máy.
- **Tím nhạt (Dự Đoán & Submission):** Các bước tạo dự đoán và chuẩn bị file nộp cho Kaggle.
- Mỗi node đại diện cho một giai đoạn chính, với các sub-nodes chi tiết hơn.

---

## Cell 1: Import Libraries and Setup Paths

```python
import zipfile
import os
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import gc
from tqdm import tqdm
import pickle
from scipy import stats
import collections
import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)

# Import PyArrow and Polars for efficient data processing
import pyarrow as pa
import pyarrow.parquet as pq
import pyarrow.csv as pc
import polars as pl

# Định nghĩa đường dẫn
input_dir = "/kaggle/input/santander-product-recommendation/"
output_dir = "/kaggle/working/"

# Danh sách file cần giải nén
zip_files = [
    "train_ver2.csv.zip",
    "test_ver2.csv.zip",
    "sample_submission.csv.zip"
]

# Giải nén từng file
for zip_file in zip_files:
    zip_path = os.path.join(input_dir, zip_file)
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(output_dir)
```

**Mục đích:** Khởi tạo môi trường làm việc bằng cách import các thư viện cần thiết và giải nén dữ liệu đầu vào.

**Giải thích từng dòng:**
- `import zipfile`: Import thư viện xử lý file ZIP (định dạng nén).
- `import os`: Import module hệ điều hành để làm việc với đường dẫn file.
- `import numpy as np`: Import NumPy (thư viện tính toán số học hiệu quả, viết tắt np).
- `import seaborn as sns`: Import Seaborn (thư viện visualization thống kê, viết tắt sns).
- `import matplotlib.pyplot as plt`: Import Matplotlib (thư viện vẽ biểu đồ cơ bản, viết tắt plt).
- `import gc`: Import garbage collector (quản lý bộ nhớ tự động).
- `from tqdm import tqdm`: Import tqdm (thư viện hiển thị thanh tiến trình cho vòng lặp).
- `import pickle`: Import pickle (thư viện serialization để lưu/trả dữ liệu Python).
- `from scipy import stats`: Import scipy.stats (thư viện thống kê khoa học).
- `import collections`: Import collections (cấu trúc dữ liệu nâng cao như Counter, deque).
- `import warnings`: Import warnings (hệ thống cảnh báo trong Python).
- `warnings.filterwarnings("ignore", category=DeprecationWarning)`: Tắt cảnh báo DeprecationWarning (cảnh báo về tính năng cũ không khuyến khích sử dụng).
- `import pyarrow as pa`: Import PyArrow (thư viện xử lý dữ liệu columnar hiệu quả, viết tắt pa).
- `import pyarrow.parquet as pq`: Import module parquet của PyArrow (định dạng file nén hiệu quả).
- `import pyarrow.csv as pc`: Import module csv của PyArrow (đọc CSV nhanh, viết tắt pc).
- `import polars as pl`: Import Polars (thư viện DataFrame nhanh với Rust backend, viết tắt pl).
- `input_dir = "/kaggle/input/santander-product-recommendation/"`: Định nghĩa đường dẫn thư mục đầu vào (input directory).
- `output_dir = "/kaggle/working/"`: Định nghĩa đường dẫn thư mục làm việc (output directory).
- `zip_files = [...]`: Tạo danh sách (list) các file ZIP cần xử lý.
- `for zip_file in zip_files:`: Vòng lặp (loop) qua từng file trong danh sách.
- `zip_path = os.path.join(input_dir, zip_file)`: Tạo đường dẫn đầy đủ cho file ZIP.
- `with zipfile.ZipFile(zip_path, 'r') as zip_ref:`: Mở file ZIP ở chế độ đọc (read mode).
- `zip_ref.extractall(output_dir)`: Giải nén tất cả file trong ZIP vào thư mục output.

---

## Cell 2: Read Training Data with PyArrow

```python
# Read data using PyArrow with batch processing for memory efficiency
def read_large_csv_with_pyarrow(file_path, batch_size=100000):
    read_options = pc.ReadOptions(block_size=batch_size * 1024)  # Adjust block size
    parse_options = pc.ParseOptions(delimiter=",")
    
    # Read in batches and convert to Polars for efficient processing
    table = pc.read_csv(file_path, read_options=read_options, parse_options=parse_options)
    return pl.from_arrow(table)

df = read_large_csv_with_pyarrow(os.path.join(output_dir, "train_ver2.csv"))
```

**Mục đích:** Đọc file CSV lớn một cách hiệu quả bằng PyArrow để tránh hết bộ nhớ.

**Giải thích từng dòng:**
- `def read_large_csv_with_pyarrow(file_path, batch_size=100000):`: Định nghĩa hàm (function) với tham số file_path và batch_size mặc định 100000 (số dòng xử lý mỗi batch).
- `read_options = pc.ReadOptions(block_size=batch_size * 1024)`: Cấu hình tùy chọn đọc với block_size (kích thước khối) = batch_size * 1024 bytes.
- `parse_options = pc.ParseOptions(delimiter=",")`: Cấu hình tùy chọn phân tích với delimiter (dấu phân cách) là dấu phẩy.
- `table = pc.read_csv(file_path, read_options=read_options, parse_options=parse_options)`: Đọc file CSV thành table PyArrow sử dụng các tùy chọn đã cấu hình.
- `return pl.from_arrow(table)`: Chuyển đổi table PyArrow thành Polars DataFrame và trả về (return).
- `df = read_large_csv_with_pyarrow(os.path.join(output_dir, "train_ver2.csv"))`: Gọi hàm để đọc file train_ver2.csv và gán vào biến df (DataFrame).

---

## Cell 3: Read Test Data

```python
df_test = read_large_csv_with_pyarrow(os.path.join(output_dir, "test_ver2.csv"))
```

**Mục đích:** Đọc dữ liệu test tương tự như train.

**Giải thích từng dòng:**
- `df_test = read_large_csv_with_pyarrow(os.path.join(output_dir, "test_ver2.csv"))`: Gọi hàm read_large_csv_with_pyarrow để đọc file test_ver2.csv và gán vào biến df_test (DataFrame test).

---

## Cell 4: Reduce Memory Usage Function

```python
def reduce_memory_usage_pl(df, verbose=True):
    """Reduce memory usage of Polars DataFrame"""
    start_mem = df.estimated_size() / 1024 ** 2
    
    # Process numeric columns
    for col in df.columns:
        col_type = df[col].dtype
        
        if col_type in [pl.Int64, pl.Int32, pl.Int16, pl.Int8]:
            c_min = df[col].min()
            c_max = df[col].max()
            
            if c_min > np.iinfo(np.int8).min and c_max < np.iinfo(np.int8).max:
                df = df.with_columns(pl.col(col).cast(pl.Int8))
            elif c_min > np.iinfo(np.int16).min and c_max < np.iinfo(np.int16).max:
                df = df.with_columns(pl.col(col).cast(pl.Int16))
            elif c_min > np.iinfo(np.int32).min and c_max < np.iinfo(np.int32).max:
                df = df.with_columns(pl.col(col).cast(pl.Int32))
                
        elif col_type in [pl.Float64, pl.Float32]:
            c_min = df[col].min()
            c_max = df[col].max()
            
            if (c_min > np.finfo(np.float32).min and c_max < np.finfo(np.float32).max):
                df = df.with_columns(pl.col(col).cast(pl.Float32))
    
    end_mem = df.estimated_size() / 1024 ** 2
    if verbose:
        print(
            "Mem. usage decreased to {:.2f} Mb ({:.1f}% reduction)".format(
                end_mem, 100 * (start_mem - end_mem) / start_mem
            )
        )
    return df
```

**Mục đích:** Giảm sử dụng bộ nhớ bằng cách downcast kiểu dữ liệu số học.

**Giải thích từng dòng:**
- `def reduce_memory_usage_pl(df, verbose=True):`: Định nghĩa hàm với tham số df (Polars DataFrame) và verbose (hiển thị thông tin, mặc định True). **Mục đích:** Tạo hàm tái sử dụng để tối ưu bộ nhớ, tránh code lặp lại.
- `start_mem = df.estimated_size() / 1024 ** 2`: Tính kích thước bộ nhớ ban đầu bằng **estimated_size** (ước tính kích thước: đo lường bộ nhớ DataFrame chiếm, không chính xác 100% nhưng đủ để so sánh) chia cho 1024^2 để đổi sang MB. **Mục đích:** Theo dõi hiệu quả tối ưu, biết bao nhiêu bộ nhớ đã tiết kiệm.
- `for col in df.columns:`: Vòng lặp qua từng cột (column) trong DataFrame. **Mục đích:** Kiểm tra và tối ưu từng cột riêng lẻ vì mỗi cột có kiểu khác nhau.
- `col_type = df[col].dtype`: Lấy **dtype** (kiểu dữ liệu: định nghĩa loại giá trị trong cột, như int64, float64). **Mục đích:** Xác định kiểu hiện tại để quyết định có thể downcast hay không.
- `if col_type in [pl.Int64, pl.Int32, pl.Int16, pl.Int8]:`: Kiểm tra nếu là kiểu integer (số nguyên). **Mục đích:** Chỉ downcast integer vì float cần độ chính xác cao hơn.
- `c_min = df[col].min()`: Tính giá trị nhỏ nhất (min) của cột. **Mục đích:** Kiểm tra phạm vi giá trị thực tế để chọn kiểu nhỏ hơn an toàn.
- `c_max = df[col].max()`: Tính giá trị lớn nhất (max) của cột. **Mục đích:** Đảm bảo giá trị không vượt quá giới hạn kiểu mới, tránh overflow (tràn số).
- `if c_min > np.iinfo(np.int8).min and c_max < np.iinfo(np.int8).max:`: Kiểm tra nếu giá trị nằm trong phạm vi Int8 (-128 đến 127). **Mục đích:** Tránh mất dữ liệu khi cast, đảm bảo an toàn.
- `df = df.with_columns(pl.col(col).cast(pl.Int8))`: **Cast** (ép kiểu: chuyển đổi kiểu dữ liệu từ lớn sang nhỏ). **Mục đích:** Giảm bộ nhớ từ 64-bit (8 bytes) xuống 8-bit (1 byte) nếu an toàn, tiết kiệm 87.5% bộ nhớ.
- Tương tự cho Int16 và Int32. **Mục đích:** Tương tự, giảm dần kích thước nếu phù hợp.
- `elif col_type in [pl.Float64, pl.Float32]:`: Nếu là kiểu float (số thực). **Mục đích:** Xử lý số thực, thường ít downcast hơn vì cần độ chính xác.
- `if (c_min > np.finfo(np.float32).min and c_max < np.finfo(np.float32).max):`: Kiểm tra phạm vi Float32. **Mục đích:** Đảm bảo độ chính xác không mất đáng kể.
- `df = df.with_columns(pl.col(col).cast(pl.Float32))`: Cast sang Float32. **Mục đích:** Giảm từ 64-bit (8 bytes) xuống 32-bit (4 bytes), tiết kiệm 50% bộ nhớ.
- `end_mem = df.estimated_size() / 1024 ** 2`: Tính kích thước sau khi tối ưu. **Mục đích:** Đo lường tiết kiệm bộ nhớ thực tế.
- `if verbose:`: Nếu verbose là True. **Mục đích:** Cho phép tắt in thông tin nếu không cần.
- `print(...)`: In thông tin giảm bộ nhớ. **Mục đích:** Báo cáo hiệu quả tối ưu cho người dùng.
- `return df`: Trả về DataFrame đã tối ưu. **Mục đích:** Sử dụng DataFrame đã giảm bộ nhớ cho các bước tiếp theo.

---

## Cell 5: Apply Memory Reduction

```python
# Trước khi giảm
before_df = df.estimated_size() / 1024 ** 2  # Đổi sang MB
before_df_test = df_test.estimated_size() / 1024 ** 2

# Giảm bộ nhớ
df = reduce_memory_usage_pl(df)
df_test = reduce_memory_usage_pl(df_test)

# Sau khi giảm
after_df = df.estimated_size() / 1024 ** 2  
after_df_test = df_test.estimated_size() / 1024 ** 2

print("So sanh truoc va sau khi giam")
print("Tap train: ", before_df, " - ",after_df)
print("Tap test: ", before_df_test, " - ",after_df_test)
```

**Mục đích:** Áp dụng hàm giảm bộ nhớ và so sánh kích thước.

**Kết quả chạy:**
- Bộ nhớ train giảm từ 4016 MB xuống 1270 MB (giảm 68.4%)
- Bộ nhớ test giảm từ 116 MB xuống 69 MB (giảm 40.6%)
- Tổng cộng tiết kiệm đáng kể, cho phép xử lý big data hiệu quả.

**Giải thích từng dòng:**
- `before_df = df.estimated_size() / 1024 ** 2`: Tính kích thước bộ nhớ trước khi giảm cho train set.
- `before_df_test = df_test.estimated_size() / 1024 ** 2`: Tương tự cho test set.
- `df = reduce_memory_usage_pl(df)`: Áp dụng hàm giảm bộ nhớ cho train DataFrame.
- `df_test = reduce_memory_usage_pl(df_test)`: Áp dụng cho test DataFrame.
- `after_df = df.estimated_size() / 1024 ** 2`: Tính kích thước sau cho train.
- `after_df_test = df_test.estimated_size() / 1024 ** 2`: Tương tự cho test.
- `print("So sanh truoc va sau khi giam")`: In tiêu đề so sánh.
- `print("Tap train: ", before_df, " - ",after_df)`: In so sánh cho train.
- `print("Tap test: ", before_df_test, " - ",after_df_test)`: In so sánh cho test.

---

## Cell 6: Handle Age Null Values

```python
# Convert age to numeric and handle null values
df = df.with_columns(
    pl.col("age").str.extract(r"(\d+)").alias("age")
)
age_mean = df['age'].cast(pl.Float64).mean()

df = df.with_columns([
    pl.col('age').cast(pl.Float64).fill_nan(None).fill_null(age_mean)
])

df_test = df_test.with_columns([
    pl.col('age').cast(pl.Float64).fill_nan(None).fill_null(age_mean)
])
print(age_mean)
```

**Mục đích:** Xử lý cột age: chuyển sang numeric và điền null bằng mean.

**Giải thích từng dòng:**
- `pl.col("age").str.extract(r"(\d+)")`: **Extract** (trích xuất) số từ string (ví dụ "25 años" → "25"). **Mục đích:** Chuyển đổi dữ liệu text thành số để tính toán, vì cột gốc là string.
- `age_mean = df['age'].cast(pl.Float64).mean()`: Tính **mean** (giá trị trung bình) của cột age sau khi cast sang Float64. **Mục đích:** Tạo giá trị điền cho missing data, vì mean là ước lượng hợp lý cho dữ liệu liên tục như tuổi.
- `fill_nan(None).fill_null(age_mean)`: **Fill_nan** (điền NaN: giá trị không phải số) và **fill_null** (điền null: giá trị thiếu) bằng mean. **Mục đích:** Xử lý missing values vì mô hình ML (mô hình học máy) không xử lý được NaN/null, tránh lỗi runtime.
- Áp dụng cho cả train và test set. **Mục đích:** Đảm bảo nhất quán preprocessing giữa train và test, tránh data leakage.
- `print(age_mean)`: In giá trị mean. **Mục đích:** Kiểm tra giá trị điền, đảm bảo hợp lý (ví dụ không âm).

**Kết quả chạy:** Age mean = 82.17, giá trị hợp lý cho tuổi trung bình.

---

## Cell 7: Handle Antiguedad Null Values (thời gian (tính bằng tháng) mà khách hàng đã là khách hàng của ngân hàng Santander)

```python
# Convert antiguedad to numeric and handle null values
df = df.with_columns(
    pl.col("antiguedad").str.extract(r"(\d+)").alias("antiguedad")
)
antiguedad_mean = df['antiguedad'].cast(pl.Float64).mean()

df = df.with_columns([
    pl.col('antiguedad').cast(pl.Float64).fill_nan(None).fill_null(antiguedad_mean)
])

df_test = df_test.with_columns([
    pl.col('antiguedad').cast(pl.Float64).fill_nan(None).fill_null(antiguedad_mean)
])

# Set negative values to 0
df = df.with_columns([
    pl.when(pl.col('antiguedad') < 0)
    .then(0)
    .otherwise(pl.col('antiguedad'))
    .alias('antiguedad')
])

df_test = df_test.with_columns([
    pl.when(pl.col('antiguedad') < 0)
    .then(0)
    .otherwise(pl.col('antiguedad'))
    .alias('antiguedad')
])
print(antiguedad_mean)
```

**Mục đích:** Xử lý antiguedad tương tự age, thêm xử lý giá trị âm.

**Giải thích từng dòng:**
- Extract số từ antiguedad.
- Tính mean.
- Điền null.
- Set giá trị <0 thành 0.
- In mean.

---

## Cell 8: Handle Renta Null Values (thu nhập gộp hàng năm của hộ gia đình khách hàng (tính bằng euro))

```python
df = df.with_columns([
    pl.col('renta')
      .cast(pl.Utf8, strict=False)        # ensure string
      .str.strip_chars()                   # trim spaces
      .str.replace_all(",", "")            # drop thousand separators if any
      .cast(pl.Float64, strict=False)      # non-castable -> null (no error)
      .fill_nan(None)                      # convert NaN to null
      .alias('renta')
])
df_test = df_test.with_columns([
    pl.col('renta')
      .cast(pl.Utf8, strict=False)
      .str.strip_chars()
      .str.replace_all(",", "")
      .cast(pl.Float64, strict=False)
      .fill_nan(None)
      .alias('renta')
])
# Calculate mean renta by nomprov and segmento
mean_gross_classified = df.group_by(['nomprov', 'segmento']).agg([
    pl.col('renta').mean().alias('mean_gross_classified')
])
overall_renta = df['renta'].mean()
# Fill missing mean values with overall mean
mean_gross_classified = mean_gross_classified.with_columns([
    pl.col('mean_gross_classified').fill_null(overall_renta)
])

# Create lookup dictionary
lookup_dict = {}
for row in mean_gross_classified.iter_rows(named=True):
    key = (row['nomprov'], row['segmento'])
    lookup_dict[key] = row['mean_gross_classified']

# Function to fill renta
def fill_renta_pl(row):
    renta_val = row['renta']
    if renta_val is None:
        nomprov = row['nomprov']
        segmento = row['segmento']
        if nomprov is None or segmento is None:
            return overall_renta
        key = (nomprov, segmento)
        return lookup_dict.get(key, overall_renta)
    return renta_val

# Apply filling using Polars (more efficient approach)
df = df.with_columns([
    pl.when(pl.col('renta').is_null())
    .then(
        pl.struct(['nomprov', 'segmento']).map_elements(
            lambda x: lookup_dict.get((x['nomprov'], x['segmento']), overall_renta),
            return_dtype=pl.Float64
        )
    )
    .otherwise(pl.col('renta'))
    .alias('renta')
])

df_test = df_test.with_columns([
    pl.when(pl.col('renta').is_null())
    .then(
        pl.struct(['nomprov', 'segmento']).map_elements(
            lambda x: lookup_dict.get((x['nomprov'], x['segmento']), overall_renta),
            return_dtype=pl.Float64
        )
    )
    .otherwise(pl.col('renta'))
    .alias('renta')
])
```

**Mục đích:** Xử lý cột renta phức tạp: clean text, chuyển sang numeric, điền null bằng mean theo nhóm (nomprov, segmento) để chính xác hơn.

**Giải thích từng dòng:**
- Cast sang string, strip, remove commas, cast sang float, fill NaN.
- Group by nomprov và segmento, tính mean renta.
- Fill null trong mean bằng overall mean.
- Tạo dict lookup.
- Định nghĩa hàm fill_renta_pl (không dùng trong code chính).
- Áp dụng điền null bằng map_elements với struct.

---

## Cell 9: Fill Null for Nomina and Pens

```python
df = df.with_columns([
    pl.col('ind_nomina_ult1').fill_null(0),
    pl.col('ind_nom_pens_ult1').fill_null(0)
])
```

**Mục đích:** Điền null cho ind_nomina_ult1 và ind_nom_pens_ult1 bằng 0.

**Giải thích từng dòng:**
- Fill null bằng 0 cho hai cột.

**Lý do chọn 0:** Vì đây là cột sản phẩm (pension/nomina), 0 nghĩa là khách hàng không sở hữu sản phẩm đó trong tháng cuối. Null có thể do không có dữ liệu, nhưng giả định an toàn là không sở hữu (0) thay vì sở hữu (1), để tránh false positive trong prediction.

---

## Cell 10: Handle Indrel_1mes

```python
map_dict = { 
    1.0: "1", "1.0": "1", "1": "1",
    3.0: "3", "3.0": "3", "3": "3", 
    2.0: "2", "2.0": "2", "2": "2",
    4.0: "4", "4": "4", "P": "P"
}

def map_indrel(x):
    if x is None:
        return "P"
    return map_dict.get(x, str(x))

df = df.with_columns([
    pl.col('indrel_1mes').map_elements(map_indrel, return_dtype=pl.Utf8).cast(pl.Categorical)
])

df_test = df_test.with_columns([
    pl.col('indrel_1mes').map_elements(map_indrel, return_dtype=pl.Utf8).cast(pl.Categorical)
])
```

**Mục đích:** Chuẩn hóa indrel_1mes và cast sang categorical.

**Giải thích từng dòng:**
- Định nghĩa map_dict để chuẩn hóa giá trị.
- Hàm map_indrel để map giá trị, null thành "P".
- Áp dụng map_elements và cast sang Categorical.

**Lý do chọn "P" cho null:** Indrel_1mes là loại khách hàng đầu tháng (1=primary, 2=co-owner, 3=former primary, 4=former co-owner, P=potential). Null có thể do thiếu dữ liệu, nhưng "P" (potential) hợp lý vì khách hàng mới thường được coi là potential, và phù hợp với logic kinh doanh Santander.

---

## Cell 11: Fill Null for Ind_nuevo

```python
df = df.with_columns([
    pl.col('ind_nuevo').cast(pl.Float64).fill_null(1.0)
])

df_test = df_test.with_columns([
    pl.col('ind_nuevo').cast(pl.Float64).fill_null(1.0)
])
```

**Mục đích:** Điền null cho ind_nuevo bằng 1.0.

**Giải thích từng dòng:**
- Cast sang Float64 và fill null bằng 1.0.

**Lý do chọn 1.0:** Ind_nuevo là chỉ số khách hàng mới (1 = mới, 0 = cũ). Null có thể do lỗi nhập liệu, nhưng giả định khách hàng mới (1.0) an toàn hơn là cũ (0), vì dữ liệu Santander thường ưu tiên khách mới, và tránh underestimation.

---

## Cell 12: Fill Null for Indrel

```python
df = df.with_columns([
    pl.col('indrel').cast(pl.Float64).fill_null(1.0)
])

df_test = df_test.with_columns([
    pl.col('indrel').cast(pl.Float64).fill_null(1.0)
])
```

**Mục đích:** Điền null cho indrel bằng 1.0.

**Giải thích từng dòng:**
- Tương tự cell trước.

**Lý do chọn 1.0:** Indrel là chỉ số mối quan hệ (1 = active, 99 = inactive). Null có thể do không có dữ liệu, nhưng giả định active (1.0) hợp lý vì hầu hết khách hàng Santander là active, và tránh misclassify inactive.

---

## Cell 13: Cast Ind_actividad_cliente

```python
df = df.with_columns([
    pl.col('ind_actividad_cliente').cast(pl.Float64).fill_null(1.0)
])

df_test = df_test.with_columns([
    pl.col('ind_actividad_cliente').cast(pl.Float64).fill_null(1.0)
])
```

**Mục đích:** Cast ind_actividad_cliente sang Float64 và điền null bằng 1.0.

**Giải thích từng dòng:**
- Cast cột sang Float64 và fill null bằng 1.0.

**Lý do chọn 1.0:** Ind_actividad_cliente là chỉ số hoạt động khách hàng (1 = active, 0 = inactive). Null có thể do thiếu dữ liệu, nhưng giả định active (1.0) hợp lý vì khách hàng Santander thường active, và tránh misclassify inactive khách hàng tiềm năng.

---

## Cell 14: Fill Null for Indfall

```python
df = df.with_columns([
    pl.col('indfall').fill_null("N")
])

df_test = df_test.with_columns([
    pl.col('indfall').fill_null("N")
])
```

**Mục đích:** Điền null cho indfall bằng "N".

**Giải thích từng dòng:**
- Fill null bằng "N".

**Lý do chọn "N":** Indfall là chỉ số khách hàng đã qua đời (S = deceased, N = alive). Null có thể do thiếu dữ liệu, nhưng giả định alive ("N") hợp lý vì hầu hết khách hàng Santander còn sống, và tránh loại bỏ khách hàng tiềm năng khỏi mô hình.

---

## Cell 15: Visualize Age Distribution

```python
# Convert to pandas for visualization (temporary - we'll keep this for compatibility)
df_pd_temp = df.select(['age']).to_pandas()

plt.figure(figsize=(10,5))
sns.histplot(df_pd_temp['age'].dropna(), bins=80, kde=False, color='tomato')
plt.title('Age Distribution')
plt.xlabel('Age')
plt.ylabel('Count')
plt.show()
```

**Mục đích:** Vẽ histogram phân phối tuổi.

**Giải thích từng dòng:**
- Chuyển cột age sang pandas.
- Vẽ histplot với seaborn.

---

## Cell 16: Boxplot for Age

```python
plt.figure(figsize=(8, 6))
sns.boxplot(x=df_pd_temp['age'])
plt.title('Boxplot of Age')
plt.xlabel('Age')
plt.show()

del df_pd_temp  # Free memory
gc.collect()
```

**Mục đích:** Vẽ boxplot cho age và giải phóng bộ nhớ.

**Giải thích từng dòng:**
- Vẽ boxplot.
- Xóa temp df và collect garbage.

**Kết quả chạy:** Boxplot hiển thị median ~40, IQR từ ~30 đến ~50, với outliers trên 90 và dưới 18. Số outliers: 3173. **Ý nghĩa:** Phân phối lệch phải, nhiều outliers già, cần xử lý để tránh ảnh hưởng mô hình.

---

## Cell 17: Handle Age **Outliers** (giá trị ngoại lệ: điểm dữ liệu khác biệt đáng kể so với phần còn lại)

```python
# Calculate means for different age ranges
mean_18_30 = df.filter((pl.col('age') >= 18) & (pl.col('age') <= 30)).select(pl.col('age').mean()).item()
mean_30_90 = df.filter((pl.col('age') >= 30) & (pl.col('age') <= 90)).select(pl.col('age').mean()).item()

# Handle outliers
df = df.with_columns([
    pl.when(pl.col('age') < 18)
    .then(mean_18_30)
    .when(pl.col('age') > 90)
    .then(mean_30_90)
    .otherwise(pl.col('age'))
    .alias('age')
])

df_test = df_test.with_columns([
    pl.when(pl.col('age') < 18)
    .then(mean_18_30)
    .when(pl.col('age') > 90)
    .then(mean_30_90)
    .otherwise(pl.col('age'))
    .alias('age')
])
```

**Mục đích:** Xử lý outlier cho age bằng cách thay thế bằng mean của range.

**Giải thích từng dòng:**
- `mean_18_30 = df.filter(...).select(pl.col('age').mean())`: Tính mean cho range 18-30. **Mục đích:** Tạo giá trị thay thế hợp lý cho outlier dưới 18.
- `mean_30_90 = df.filter(...).select(pl.col('age').mean())`: Tính mean cho range 30-90. **Mục đích:** Giá trị thay thế cho outlier trên 90.
- `pl.when(pl.col('age') < 18).then(mean_18_30)`: **Conditional logic** (logic điều kiện): nếu <18 thì thay bằng mean 18-30. **Mục đích:** Xử lý outlier dưới, vì tuổi không thể âm hoặc quá trẻ.
- `.when(pl.col('age') > 90).then(mean_30_90)`: Nếu >90 thì mean 30-90. **Mục đích:** Xử lý outlier trên, vì tuổi >90 hiếm và có thể lỗi.
- `.otherwise(pl.col('age'))`: Giữ nguyên nếu không outlier. **Mục đích:** Chỉ thay outlier, giữ data tốt.
- Áp dụng cho test. **Mục đích:** Nhất quán preprocessing. (nhất quán tiền xử lý dữ liệu)

**Kết quả chạy:** Min age = 18.0, Max age = 90.0, range = 72.0. (Range = 72 nghĩa là dữ liệu age trải dài từ 18 đến 90 tuổi (72 năm).
Đây là phạm vi hợp lý cho khách hàng Santander (không có trẻ em hoặc người quá già bất thường).
Giúp chuẩn hóa dữ liệu trước khi normalization/scaling cho mô hình ML.)

---

## Cell 18: Min-Max Age

```python
min_age = df.select(pl.col('age').min()).item()
max_age = df.select(pl.col('age').max()).item()
print("Min-max age:", min_age, max_age)
```

**Mục đích:** Tìm min max age.

**Giải thích từng dòng:**
- Select min và max, in ra.

---

## Cell 19: Normalize Age

```python
min_age = 18.0
max_age = 90.0
range_age = max_age - min_age

df = df.with_columns([
    ((pl.col('age') - min_age) / range_age).round(4).alias('age')
])

df_test = df_test.with_columns([
    ((pl.col('age') - min_age) / range_age).round(4).alias('age')
])
```

**Mục đích:** **Min-max normalization** (chuẩn hóa min-max: scale giá trị về khoảng [0,1]) cho age.

**Giải thích từng dòng:**
- `min_age = 18.0, max_age = 90.0`: **Hard-code min/max** từ kết quả cell trước. **Mục đích:** Sử dụng giá trị thực tế sau xử lý outlier, đảm bảo nhất quán.
- `range_age = max_age - min_age`: Tính phạm vi (range). **Mục đích:** Công thức min-max: (x - min) / (max - min).
- `((pl.col('age') - min_age) / range_age).round(4)`: **Min-max scaling**: Trừ min, chia range, round 4 chữ số thập phân. **Mục đích:** Scale về [0,1], giảm độ chính xác không cần thiết để tiết kiệm memory.
- `.alias('age')`: Gán lại cột age. **Mục đích:** Thay thế giá trị gốc bằng normalized.
- Áp dụng cho df_test. **Mục đích:** Nhất quán preprocessing giữa train/test, tránh data leakage.

**Lý do chọn min-max normalization:** Age có range cố định (18-90), min-max giữ tỷ lệ tương đối và scale về [0,1] phù hợp cho neural networks(mạng nơ-ron). Không dùng standardization vì range biết trước.

---

## Cell 20: Antiguedad Value Counts

```python
counts = df['antiguedad'].value_counts()
print(counts)
```

**Mục đích:** Đếm giá trị antiguedad để hiểu phân phối seniority của khách hàng.

**Giải thích từng dòng:**
- `counts = df['antiguedad'].value_counts()`: **Value counts** (đếm tần suất): Tạo series với index là giá trị unique, values là count. **Mục đích:** Phân tích phân phối, phát hiện outlier (Giá trị ngoại lệ-điểm dữ liệu khác biệt đáng kể so với phần lớn dữ liệu khác trong tập.) hoặc pattern( Quy luật, xu hướng, hoặc cấu trúc lặp lại trong dữ liệu.)
- `print(counts)`: In kết quả. **Mục đích:** Hiển thị để kiểm tra data quality và hiểu đặc điểm khách hàng.

**Lý do quan trọng:** Antiguedad là feature quan trọng cho prediction. Phân phối đa dạng (17-227 tháng) cho thấy mix khách hàng mới/cũ, ảnh hưởng đến behavior mua sản phẩm.

**Kết quả chạy:** Hiển thị bảng với antiguedad từ 17 đến 227, count từ 10426 đến 125055, cho thấy phân phối thời gian làm khách hàng đa dạng.

---

## Cell 21: Visualize Antiguedad

```python
# Visualization with polars to pandas conversion
df_pd_temp = df.select(['antiguedad']).to_pandas()

plt.figure(figsize=(10,5))
sns.histplot(df_pd_temp['antiguedad'].dropna(), bins=80, kde=False, color='tomato')
plt.title('antiguedad Distribution')
plt.xlabel('antiguedad')
plt.ylabel('Count')
plt.show()
```

**Mục đích:** Vẽ histogram cho antiguedad.

**Giải thích từng dòng:**
- Chuyển sang pandas và vẽ hist.

**Kết quả chạy:** Histogram hiển thị phân phối antiguedad từ 0 đến 250 tháng, với đỉnh ở ~50-100 tháng. **Ý nghĩa:** Phân phối lệch phải, khách hàng lâu năm ít hơn, quan trọng cho lag features.

---

## Cell 22: Boxplot Antiguedad

```python
plt.figure(figsize=(8, 6))
sns.boxplot(x=df_pd_temp['antiguedad'])
plt.title('Boxplot of Age')
plt.xlabel('Age')
plt.show()

del df_pd_temp
gc.collect()
```

**Mục đích:** Vẽ boxplot và clean memory.

**Giải thích từng dòng:**
- Vẽ boxplot, xóa temp.

---

## Cell 23: Min-Max Antiguedad

```python
min_antiguedad = df_test.select(pl.col('antiguedad').min()).item()
max_antiguedad = df_test.select(pl.col('antiguedad').max()).item()
print("Min-max antiguedad:", min_antiguedad, max_antiguedad)
```

**Mục đích:** Tìm min max antiguedad.

**Giải thích từng dòng:**
- Select min max từ test, in.

---

## Cell 24: Normalize Antiguedad

```python
min_antiguedad = 0.0
max_antiguedad = 256.0
range_antiguedad = max_antiguedad - min_antiguedad

df_test = df_test.with_columns([
    pl.when(pl.col('antiguedad') > 256.0)
    .then(256.0)
    .otherwise(pl.col('antiguedad'))
    .alias('antiguedad')
])

df = df.with_columns([
    ((pl.col('antiguedad') - min_antiguedad) / range_antiguedad).round(4).alias('antiguedad')
])

df_test = df_test.with_columns([
    ((pl.col('antiguedad') - min_antiguedad) / range_antiguedad).round(4).alias('antiguedad')
])
```

**Mục đích:** Capping và normalize antiguedad.

**Giải thích từng dòng:**
- Set min max, cap >256 thành 256.
- Normalize.

---

## Cell 25: Boxplot Renta

```python
df_pd_temp = df.select(['renta']).to_pandas()

plt.figure(figsize=(8, 6))
sns.boxplot(x=df_pd_temp['renta'])
plt.title('Boxplot of renta')
plt.xlabel('renta')
plt.show()

del df_pd_temp
gc.collect()
```

**Mục đích:** Vẽ boxplot cho renta.

**Giải thích từng dòng:**
- Chuyển sang pandas, vẽ boxplot, clean.

---

## Cell 26: Calculate Outliers for Renta

```python
# Calculate quantiles using Polars
Q1 = df.select(pl.col('renta').quantile(0.25)).item()
Q3 = df.select(pl.col('renta').quantile(0.75)).item()
IQR = Q3 - Q1
lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR
median = df.select(pl.col('renta').median()).item()

# In kết quả
print(f"Q1 (25th percentile): {Q1}")
print(f"Q3 (75th percentile): {Q3}")
print(f"IQR: {IQR}")
print(f"Median: {median}")
print(f"Lower bound (outlier threshold): {lower_bound}")
print(f"Upper bound (outlier threshold): {upper_bound}")

outliers_count = df.filter((pl.col('renta') < lower_bound) | (pl.col('renta') > upper_bound)).height
print(f"Number of outliers: {outliers_count}")
```

**Mục đích:** Tính IQR và đếm outlier cho renta.

**Giải thích từng dòng:**
- Tính Q1, Q3, IQR, bounds, median.
- In các giá trị.
- Đếm outlier.

**Kết quả chạy:** Q1 ~75k, Q3 ~159k, IQR ~84k, upper bound ~285k, số outliers: 670101. **Ý nghĩa:** Renta có nhiều outliers trên, median 105k, cần xử lý cẩn thận.

---

## Cell 27: Min-Max Renta

```python
min_renta_train = df.select(pl.col('renta').min()).item()
max_renta_train = df.select(pl.col('renta').max()).item()
min_renta_test = df_test.select(pl.col('renta').min()).item()
max_renta_test = df_test.select(pl.col('renta').max()).item()

print("Min-max train renta:", min_renta_train, max_renta_train)
print("Min-max test renta:", min_renta_test, max_renta_test)
```

**Mục đích:** Tìm min max renta cho train và test.

**Giải thích từng dòng:**
- Select min max, in.

---

## Cell 28: Cap Renta Outliers

```python
min_renta = 0.
max_renta = 280000.0

df = df.with_columns([
    pl.when(pl.col('renta') > max_renta)
    .then(max_renta)
    .otherwise(pl.col('renta'))
    .alias('renta')
])

df_test = df_test.with_columns([
    pl.when(pl.col('renta') > max_renta)
    .then(max_renta)
    .otherwise(pl.col('renta'))
    .alias('renta')
])

min_renta_train = df.select(pl.col('renta').min()).item()
max_renta_train = df.select(pl.col('renta').max()).item()
min_renta_test = df_test.select(pl.col('renta').min()).item()
max_renta_test = df_test.select(pl.col('renta').max()).item()

print("Min-max train renta:", min_renta_train, max_renta_train)
print("Min-max test renta:", min_renta_test, max_renta_test)
```

**Mục đích:** Cap renta >280000 thành 280000.

**Giải thích từng dòng:**
- Set max, cap, in min max sau.

---

## Cell 29: Normalize Renta

```python
range_renta = max_renta - min_renta

df = df.with_columns([
    ((pl.col('renta') - min_renta) / range_renta).round(6).alias('renta')
])

df_test = df_test.with_columns([
    ((pl.col('renta') - min_renta) / range_renta).round(6).alias('renta')
])

min_renta_train = df.select(pl.col('renta').min()).item()
max_renta_train = df.select(pl.col('renta').max()).item()
min_renta_test = df_test.select(pl.col('renta').min()).item()
max_renta_test = df_test.select(pl.col('renta').max()).item()

print("Min-max train renta:", min_renta_train, max_renta_train)
print("Min-max test renta:", min_renta_test, max_renta_test)
```

**Mục đích:** Normalize renta.

**Giải thích từng dòng:**
- Tính range, normalize, round 6, in min max.

---

## Cell 30: Check Null Counts

```python
# Check null values
null_counts = df.null_count()
print(null_counts)
```

**Mục đích:** Kiểm tra số null còn lại.

**Giải thích từng dòng:**
- Null count và in.

---

## Cell 31: Label Encoding for Categorical Columns

```python
from sklearn.preprocessing import LabelEncoder

cols = ['ind_empleado','pais_residencia', 'sexo','ind_nuevo','indrel_1mes','tiprel_1mes', 'indresi', 
        'indext', 'conyuemp', 'canal_entrada','indfall', 'nomprov','segmento','indrel','ind_actividad_cliente']

label_encoders = {}  # lưu các bộ encoder theo cột

for col in cols:
    le = LabelEncoder()
    
    # Convert to string and handle nulls
    df_col = df.select(pl.col(col).cast(pl.Utf8).fill_null("missing"))
    df_test_col = df_test.select(pl.col(col).cast(pl.Utf8).fill_null("missing"))
    
    # Fit on train data
    unique_vals = df_col[col].unique().to_list()
    le.fit(unique_vals)
    
    # Transform train data
    mapping_dict = {val: idx for idx, val in enumerate(le.classes_)}
    df = df.with_columns([
        pl.col(col).cast(pl.Utf8).fill_null("missing").replace(mapping_dict, default=-1).alias(col)
    ])
    
    # Transform test data
    df_test = df_test.with_columns([
        pl.col(col).cast(pl.Utf8).fill_null("missing").replace(mapping_dict, default=-1).alias(col)
    ])
    
    label_encoders[col] = le
```

**Mục đích:** **Label encoding** (mã hóa nhãn: chuyển đổi dữ liệu phân loại thành số) các cột categorical (phân loại) thành numeric (số) để mô hình ML có thể xử lý.

**Giải thích từng dòng:**
- `from sklearn.preprocessing import LabelEncoder`: Import **LabelEncoder** (công cụ mã hóa nhãn từ scikit-learn, thư viện ML phổ biến).
- `cols = [...]`: Danh sách các cột cần encode.
- `label_encoders = {}`: Dictionary (từ điển) để lưu các bộ encoder cho từng cột.
- `for col in cols:`: Vòng lặp qua từng cột.
- `le = LabelEncoder()`: Khởi tạo LabelEncoder.
- `df_col = df.select(...)`: Chọn cột, cast sang string, điền null.
- `unique_vals = df_col[col].unique().to_list()`: Lấy giá trị unique (duy nhất).
- `le.fit(unique_vals)`: Fit encoder trên train data.
- `mapping_dict = {val: idx for idx, val in enumerate(le.classes_)}`: Tạo dict mapping giá trị sang số.
- `df = df.with_columns([...].replace(mapping_dict, default=-1).alias(col))`: Thay thế trong train.
- `df_test = df_test.with_columns([...])`: Tương tự cho test.
- `label_encoders[col] = le`: Lưu encoder.

---

## Cell 32: Check Unique Encoded Values Train

```python
for col in cols:
    unique_vals = df[col].unique().sort().to_list()
    print(f"Column: {col}")
    print(f"Unique encoded values ({len(unique_vals)}): {unique_vals}")
    print("------------------------------------------------------")
```

**Mục đích:** Kiểm tra unique values sau label encoding để đảm bảo consistency giữa train/test.

**Giải thích từng dòng:**
- `unique_vals = df[col].unique().sort().to_list()`: Lấy unique values, sort, chuyển list. **Lý do:** Sort để dễ so sánh, list để in.
- `print(f"Column: {col}")`: In tên cột. **Lý do:** Identify column.
- `print(f"Unique encoded values ({len(unique_vals)}): {unique_vals}")`: In số lượng và list values. **Lý do:** Verify encoding (ví dụ: 0-52 cho categories).
- `print("------------------------------------------------------")`: Separator. **Lý do:** Đọc dễ hơn.

**Lý do quan trọng:** Phát hiện missing categories hoặc encoding errors, đảm bảo model không gặp unknown values.

---

## Cell 33: Check Unique Encoded Values Test

```python
for col in cols:
    unique_vals = df_test[col].unique().sort().to_list()
    print(f"Column: {col}")
    print(f"Unique encoded values ({len(unique_vals)}): {unique_vals}")
    print("------------------------------------------------------")
```

**Mục đích:** Kiểm tra unique values test để so sánh với train, phát hiện data drift.

**Giải thích từng dòng:**
- Tương tự cell 32 nhưng cho df_test. **Lý do:** Đảm bảo test có cùng distribution, tránh unknown categories khi predict.

**Lý do quan trọng:** Nếu test có categories không có trong train, model sẽ lỗi. Sort để align với train output.

---

## Cell 34: Drop Unnecessary Columns

```python
df = df.drop(['tipodom', 'cod_prov', 'ult_fec_cli_1t'])
df_test = df_test.drop(['tipodom', 'cod_prov', 'ult_fec_cli_1t'])
```

**Mục đích:** Loại bỏ columns không contribute cho prediction để giảm memory và noise.

**Giải thích từng dòng:**
- `df.drop(['tipodom', 'cod_prov', 'ult_fec_cli_1t'])`: Drop 3 cột. **Lý do:** tipodom (address type) redundant, cod_prov (province code) có nomprov, ult_fec_cli_1t (last date) nhiều null.

**Lý do quan trọng:** Giảm dimensionality, tránh overfitting, focus vào features hữu ích.

---

## Cell 35: Drop Unused Products

```python
df = df.drop(['ind_ahor_fin_ult1', 'ind_aval_fin_ult1'])
```

**Mục đích:** Loại bỏ products ít được mua để simplify target space.

**Giải thích từng dòng:**
- `df.drop(['ind_ahor_fin_ult1', 'ind_aval_fin_ult1'])`: Drop 2 cột. **Lý do:** ind_ahor_fin_ult1 (saving account) và ind_aval_fin_ult1 (guarantees) có tỷ lệ mua rất thấp (<1%), không đáng predict.

**Lý do quan trọng:** Tập trung vào 22 products chính, giảm complexity cho multi-class model.

---

## Cell 36: Create Days Feature

```python
df = df.with_columns([
    pl.col('fecha_dato').cast(pl.Date, strict=False).alias('fecha_dato'),
    pl.col('fecha_alta').cast(pl.Date, strict=False).alias('fecha_alta'),
])
df_test = df_test.with_columns([
    pl.col('fecha_dato').cast(pl.Date, strict=False).alias('fecha_alta'),
])

# Calculate days difference
df = df.with_columns([
    (pl.col('fecha_dato') - pl.col('fecha_alta')).dt.total_days().alias('days')
])

df_test = df_test.with_columns([
    (pl.col('fecha_dato') - pl.col('fecha_alta')).dt.total_days().alias('days')
])

# Drop fecha_alta
df = df.drop('fecha_alta')
df_test = df_test.drop('fecha_alta')
```

**Mục đích:** Tạo feature 'days' từ difference giữa observation date và join date.

**Giải thích từng dòng:**
- `pl.col('fecha_dato').cast(pl.Date)`: Cast sang Date type. **Lý do:** Enable date arithmetic.
- `(pl.col('fecha_dato') - pl.col('fecha_alta')).dt.total_days()`: Tính số ngày. **Lý do:** Tenure numeric, correlate với product adoption.
- `df.drop('fecha_alta')`: Drop original column. **Lý do:** Đã extract info, giảm redundancy.

**Lý do quan trọng:** Days là proxy cho customer loyalty, ảnh hưởng prediction accuracy.

---

## Cell 37: Check Null Days

```python
null_days = df.filter(pl.col('days').is_null()).height
print(f"Null days count: {null_days}")
```

**Mục đích:** Đếm null values trong 'days' để quyết định xử lý.

**Giải thích từng dòng:**
- `df.filter(pl.col('days').is_null()).height`: Filter null, count rows. **Lý do:** Assess missing data extent.
- `print(f"Null days count: {null_days}")`: In số lượng. **Lý do:** Log để track data quality.

**Lý do quan trọng:** Nếu nhiều null, cần imputation; ít null thì drop hoặc fill mean.

---

## Cell 38: Fill Null Days

```python
days_mean = df.select(pl.col('days').mean()).item()
df = df.with_columns([
    pl.col('days').fill_null(days_mean)
])

df_test = df_test.with_columns([
    pl.col('days').fill_null(days_mean)
])
```

**Mục đích:** Điền null trong 'ngày' có nghĩa là từ dữ liệu đào tạo.

**Giải thích từng dòng:**
- `days_mean = df.select(pl.col('days').mean()).item()`: Tính trung bình. **Lý do:** Sử dụng phương tiện đào tạo để tránh rò rỉ dữ liệu.
- `pl.col('days').fill_null(days_mean)`: Điền vào giá trị rỗng. **Lý do:** Bảo toàn phân phối, quy kết đơn giản.

**Lý do quan trọng:** Ngày là tính chất quan trọng; điền có nghĩa là tốt hơn so với thả hàng.

---

## Ô 39: Lấy cột mục tiêu

``` con trăn
# Lấy cột mục tiêu (giả sử chúng bắt đầu từ cột 21)
target_cols = df.columns[21:]
print("Cột mục tiêu:", target_cols)
```

**Mục đích:** Xác định danh sách 24 cột sản phẩm làm mục tiêu.

**Giải thích từng dòng:**
- `target_cols = df.columns[21:]`: Slice từ chỉ mục 21. **Lý do:** Sản phẩm bắt đầu từ cột 21 (sau tính năng).
- `print("Cột mục tiêu:", target_cols)`: Trong danh sách. **Lý do:** Xác minh các cột chính xác (ind_cco_fin_ult1, v.v.).

**Lý do quan trọng:** Định nghĩa mục tiêu cho đa lớp; sai chỉ số sẽ dự đoán sai sản phẩm.

---

## Cell 40: Create Training Data Subset

```python
# Convert to pandas for the complex operations (temporary - we'll optimize this later)
df_pd = df.to_pandas()
df_test_pd = df_test.to_pandas()

# Continue with original logic for complex **feature engineering** (kỹ thuật tạo tính năng: biến đổi dữ liệu thô thành features hữu ích cho mô hình)
cust5_2015 = df_pd[df_pd['fecha_dato'] == '2015-05-28'].set_index('ncodpers')[target_cols]
id_cust5_2015 = cust5_2015.index.to_numpy()
cust6_in52015 = df_pd[(df_pd['fecha_dato'] == '2015-06-28') & (df_pd['ncodpers'].isin(cust5_2015.index))] \
               .set_index('ncodpers')[target_cols]
subtract_56 = (cust5_2015 - cust6_in52015)
q = (subtract_56[target_cols] == -1).sum(1)
id_cust5_buyin6 = q[q > 0].index

cust5_buyin6 = df_pd[(df_pd['fecha_dato'] == '2015-06-28') & (df_pd['ncodpers'].isin(id_cust5_buyin6))]
cust6_newbuyin6 = df_pd[(df_pd['fecha_dato'] == '2015-06-28') & (~df_pd['ncodpers'].isin(id_cust5_2015))]
```

**Mục đích:** Tạo tập hợp con chỉ từ khách hàng mua sản phẩm mới trong tháng 6/2015.

**Giải thích từng dòng:**
- `df_pd = df.to_pandas()`: Chuyển đổi thành gấu trúc. **Lý do:** Polars limit mode cho các hoạt động phức tạp.
- `cust5_2015 = df_pd[...].set_index('ncodpers')[target_cols]`: Dữ liệu tháng 5. **Lý do:** Baseline sản phẩm sở hữu.
- `trừ_56 = (cust5_2015 - cust6_in52015)`: Tính chênh lệch. **Lý do:** Tìm giao dịch mua mới (giá trị -1).
- `q = (trừ_56 == -1).sum(1)`: Tính số lượt mua mới cho mỗi khách hàng. **Lý do:** Xác định người mua mới.
- `id_cust5_buyin6 = q[q > 0].index`: Lấy ID khách hàng. **Lý do:** Tập trung vào các mẫu dương tính.

**Lý do quan trọng:** Giảm bớt sự mất cân bằng, huấn luyện chỉ trên "người mua mới" để dự đoán những lần mua hàng trong tương lai.

---

## Cell 41: Create Sum Prod Last Feature

```python
import warnings
warnings.filterwarnings('ignore')
import pandas as pd

train_total = pd.DataFrame()
t=0
for i in tqdm(target_cols):
    train = cust5_buyin6[cust5_buyin6['ncodpers'].isin(subtract_56[subtract_56[i] == -1].index)]
    train2 = cust6_newbuyin6[cust6_newbuyin6[i] == 1]
    train.drop(columns=target_cols,inplace = True)
    train2.drop(columns=target_cols,inplace = True)
    train['target'] = t
    train2['target'] = t

    train = pd.concat([train, train2], ignore_index=True, sort=False)
    train_total = pd.concat([train_total, train], ignore_index=True, sort=False)
    t+=1

del train
del train2
warnings.filterwarnings('default')
```

**Mục đích:** Tạo train_total với mục tiêu là sản phẩm mua mới.

**Giải thích từng dòng:**
- Tắt cảnh báo.
- Vòng lặp qua target_cols, tạo train cho mỗi sản phẩm.
- `train.drop(columns=target_cols,inplace = True)`: Bỏ các cột sản phẩm để giữ các tính năng. **Lý do:** Target riêng biệt.
- `train2 = cust6_newbuyin6[cust6_newbuyin6[i] == 1]`: Thu hút người mua mới của sản phẩm i. **Lý do:** Bổ sung các mẫu dương tính.
- `train['target'] = t`: Đặt mục tiêu cho chỉ số sản phẩm (0-23). **Lý do:** Nhãn đa lớp.
- `train_total = pd.concat(...)`: Tích lũy. **Lý do:** Tập dữ liệu cuối cùng.

**Lý do quan trọng:** Cân bằng đẳng cấp, tập trung mua hàng mới để dự đoán tốt hơn.

---

## Ô 42: In tổng kích thước dữ liệu huấn luyện

```python
print("Tổng kích thước dữ liệu huấn luyện:", train_total.shape)
```

**Chốt đích:** In kích thước train_total để kiểm tra kích thước dữ liệu.

**Giải thích từng dòng:**
- `print("Tổng kích thước dữ liệu huấn luyện:", train_total.shape)`: In (hàng, cột). **Lý do:** Kiểm tra xem có hợp lý không (ví dụ: ~hàng triệu hàng, ~50 đặc trưng).

**Lý do quan trọng:** Đảm bảo dữ liệu không bị hỏng, ước tính thời gian huấn luyện.

---

## Ô 43: Ghép nối tập dữ liệu tổng thể

```python
df_total = pd.concat([train_total, df_test_pd], ignore_index=True, sort=False)
print("Total dataset shape:", df_total.shape)
```

**Chảy đích:** Ghép train_total và test để tạo df_total cho các đặc trưng trễ.

**Giải thích từng dòng:**
- `df_total = pd.concat([train_total, df_test_pd], ignore_index=True, sort=False)`: Ghép nối. **Lý do:** Kết hợp để xử lý trễ cùng lúc.

- `print("Total dataset shape:", df_total.shape)`: Trong shape. **Lý do:** Kiểm tra tổng kích thước.

**Lý do quan trọng:** Tập dữ liệu thống nhất để đảm bảo tính nhất quán trong kỹ thuật đặc trưng.

---

## Cell 44: Prepare X_train and y_train

```python
# Convert to pandas for this complex section - will optimize later
# This is necessary because of complex target column operations
df_pd = df.to_pandas()
df_test_pd = df_test.to_pandas()

X_train = df_total[~df_total['target'].isnull()]
y_train = X_train['target'].astype(int)
X_train.drop(columns=['target'],inplace = True)

train_cust_ids = X_train['ncodpers']
X_train.drop(columns=['fecha_dato','ncodpers'],inplace = True)

X_train = X_train.values.tolist()
```

**Đợt đích:** Chuẩn bị X_train (đặc trưng) và y_train (mục tiêu) từ df_total.

**Giải thích từng dòng:**
- `X_train = df_total[~df_total['target'].isnull()]`: Lọc mục tiêu không rỗng. **Lý do:** Huấn luyện các mẫu.

- `y_train = X_train['target'].astype(int)`: Lấy mục tiêu dưới dạng số nguyên. **Lý do:** Sklearn yêu cầu nhãn kiểu số nguyên.

- `X_train.drop(columns=['target'])`: Loại bỏ mục tiêu. **Lý do:** Chỉ giữ lại các đặc trưng.

- `train_cust_ids = X_train['ncodpers']`: Lưu ID khách hàng. **Lý do:** Đối với các đặc trưng trễ.

- `X_train.drop(columns=['fecha_dato','ncodpers'])`: Loại bỏ các trường không phải đặc trưng. **Lưu ý:** Ngày/ID không mang tính dự đoán.

- `X_train = X_train.values.tolist()`: Chuyển đổi thành danh sách. **Lưu ý:** Để thêm độ trễ.

**Lưu ý quan trọng:** Định dạng tương thích với sklearn, giữ nguyên thông tin khách hàng cho độ trễ.

---

## Cell 45: Prepare X_test

```python
test_cust_ids = df_total[df_total['target'].isnull()]['ncodpers'].values
X_test = df_total[df_total['target'].isnull()]
X_test.drop(columns=['target'],inplace=True) 
X_test.drop(columns=['fecha_dato','ncodpers'],inplace = True)
X_test = X_test.values.tolist()
```

**Đợt đích:** Chuẩn bị X_test từ phần kiểm thử của df_total.

**Giải thích từng dòng:**
- `test_cust_ids = df_total[df_total['target'].isnull()]['ncodpers'].values`: Lấy ID khách hàng kiểm thử. **Lý do:** Dùng cho ánh xạ độ trễ.

- `X_test = df_total[df_total['target'].isnull()]`: Lọc các mẫu kiểm thử. **Lý do:** Null target = test.

- `X_test.drop(columns=['target','fecha_dato','ncodpers'])`: Loại bỏ các cột không phải là đặc trưng. **Lý do:** Tương tự như huấn luyện.

- `X_test = X_test.values.tolist()`: Chuyển đổi thành danh sách. **Lý do:** Dùng để thêm độ trễ.

**Lý do quan trọng:** Xử lý tiền xử lý nhất quán, lưu ID để lập bản đồ dự đoán.
---

## Cell 46: Create **Lag Features** (tính năng lag: dữ liệu lịch sử từ các tháng trước để dự đoán xu hướng)

```python
# Generating 5-lag features for every product

#Train lag features
temp1 = df_pd[(df_pd['fecha_dato'] < '2015-06-28') & (df_pd['ncodpers'].isin(train_total['ncodpers']))]
temp1.drop(columns = ['ind_empleado','pais_residencia','sexo','age','days','ind_nuevo','antiguedad','indrel','indrel_1mes','tiprel_1mes','indresi','indext','conyuemp','canal_entrada','indfall','nomprov','ind_actividad_cliente','renta','segmento'],inplace = True)

train_lags = {}
for i in tqdm(temp1.itertuples()):
    if i[2] not in train_lags.keys():
        train_lags[i[2]] = []
    train_lags[i[2]].append(np.array(i[3:]).astype(int))


#Test lag features
temp2 = df_pd[(df_pd['fecha_dato'] < '2016-06-28') & (df_pd['fecha_dato'] >= '2016-01-28') & (df_pd['ncodpers'].isin(df_test_pd['ncodpers']))]
temp2.drop(columns = ['ind_empleado','pais_residencia','sexo','age','days','ind_nuevo','antiguedad','indrel','indrel_1mes','tiprel_1mes','indresi','indext','conyuemp','canal_entrada','indfall','nomprov','ind_actividad_cliente','renta','segmento'],inplace = True)

test_lags = {}
for i in tqdm(temp2.itertuples()):
    if i[2] not in test_lags.keys():
        test_lags[i[2]] = []
    test_lags[i[2]].append(np.array(i[3:]).astype(int))


#Creating the final train dataset
X_train = df_total[~df_total['target'].isnull()]
y_train = X_train['target'].astype(int)
X_train.drop(columns=['target'],inplace = True)

train_cust_ids = X_train['ncodpers']
X_train.drop(columns=['fecha_dato','ncodpers'],inplace = True)

X_train = X_train.values.tolist()

#Adding the lag variables to the train dataset
k=0
for i in tqdm(train_cust_ids):
    l = train_lags.get(i,[[0]*22])

    try:
        lag_1 = list(l[-1])
    except:
        lag_1 = [0]*22
    try:
        lag_2 = list(l[-2])
    except:
        lag_2 = [0]*22
    try:
        lag_3 = list(l[-3])
    except:
        lag_3 = [0]*22
    try:
        lag_4 = list(l[-4])
    except:
        lag_4 = [0]*22
    try:
        lag_5 = list(l[-5])
    except:
        lag_5 = [0]*22
    
    X_train[k].extend(lag_1+lag_5+lag_4+lag_3+lag_2)
    k+=1  

X_train = np.array(X_train)

##Creating the final test dataset
test_cust_ids = df_total[df_total['target'].isnull()]['ncodpers'].values
X_test = df_total[df_total['target'].isnull()]
X_test.drop(columns=['target'],inplace=True) 
X_test.drop(columns=['fecha_dato','ncodpers'],inplace = True)
X_test = X_test.values.tolist()

X_test_new = []

#Adding the lag variables to the test dataset
k=0
for i in tqdm(test_cust_ids):
    l = test_lags.get(i,[[0]*22])

    try:
        lag_1 = list(l[-1])
    except:
        lag_1 = [0]*22
    try:
        lag_2 = list(l[-2])
    except:
        lag_2 = [0]*22
    try:
        lag_3 = list(l[-3])
    except:
        lag_3 = [0]*22
    try:
        lag_4 = list(l[-4])
    except:
        lag_4 = [0]*22
    try:
        lag_5 = list(l[-5])
    except:
        lag_5 = [0]*22
    
    X_test_new.append(np.array(X_test[k] + lag_1 + lag_5 + lag_4 +lag_3 + lag_2))
    k+=1


X_test = X_test_new
```

**Mục đích:** Tạo các đặc trưng độ trễ cho huấn luyện và kiểm thử.

**Giải thích từng dòng:**
- `#Train lag features`: Chú thích. **Cách làm:** Tổ chức mã.

- `temp1 = df_pd[(df_pd['fecha_dato'] < '2015-06-28') & (df_pd['ncodpers'].isin(train_total['ncodpers']))]`: Lọc dữ liệu lịch sử. **Cách làm:** Lấy các tháng trước đó cho độ trễ.

- `temp1.drop(columns = [...],inplace = True)`: Loại bỏ các cột không phải sản phẩm. **Cách làm:** Chỉ giữ lại các vectơ sản phẩm.

- `train_lags = {}`: Khởi tạo từ điển. **Cách làm:** Lưu trữ độ trễ cho mỗi khách hàng.

- `for i in tqdm(temp1.itertuples())`: Lặp qua các hàng. **Lý do:** Xây dựng chuỗi độ trễ.
- `train_lags[i[2]].append(np.array(i[3:]).astype(int))`: Thêm vectơ sản phẩm. **Lý do:** i[2]=ncodpers, i[3:]=products.

- Tương tự cho test_lags.

- `#Tạo tập dữ liệu huấn luyện cuối cùng`: Chuẩn bị lại X_train. **Lý do:** Sau khi nối.

- `#Thêm các biến độ trễ`: Vòng lặp để thêm độ trễ. **Lý do:** Mở rộng các đặc trưng với dữ liệu lịch sử.

- `l = train_lags.get(i,[[0]*22])`: Lấy danh sách độ trễ hoặc mặc định. **Lý do:** Xử lý khách hàng bị thiếu.

- `lag_1 = list(l[-1])`: Độ trễ gần nhất. **Lý do:** l[-1] = tháng trước.

- Thử ngoại lệ cho các độ trễ bị thiếu. **Lý do:** Điền số 0 nếu không đủ dữ liệu lịch sử.

- `X_train[k].extend(lag_1+lag_5+lag_4+lag_3+lag_2)`: Thêm tất cả các độ trễ. **Lý do:** Thêm 5 độ trễ (110 đặc trưng) vào mỗi mẫu.

- Tương tự cho X_test.

**Lý do quan trọng:** Các đặc trưng độ trễ nắm bắt xu hướng, ví dụ: nếu mua sản phẩm tháng trước, rất có thể sẽ mua lại.
---

## Cell 47: Train Models

```python
from sklearn.model_selection import RandomizedSearchCV
from xgboost import XGBClassifier
from sklearn.naive_bayes import GaussianNB, MultinomialNB, BernoulliNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import **RandomForestClassifier** (mô hình rừng ngẫu nhiên: ensemble của nhiều cây quyết định)
from sklearn.metrics import **classification_report** (báo cáo phân loại: hiển thị precision, recall, f1-score), **accuracy_score** (độ chính xác: tỷ lệ dự đoán đúng)
from sklearn.preprocessing import **StandardScaler** (chuẩn hóa chuẩn: scale về mean=0, std=1)
from sklearn.impute import **SimpleImputer** (điền giá trị thiếu: thay thế NaN bằng giá trị đơn giản như mean)

# Convert to numpy arrays (already done above)
X_train = np.array(X_train, dtype=np.float32)  # Ensure float32 to save memory
X_test = np.array(X_test, dtype=np.float32)

# Impute missing values with mean before scaling
imputer = SimpleImputer(strategy='mean')
X_train = imputer.fit_transform(X_train)
X_test = imputer.transform(X_test)

# Scale features for kNN and Naive Bayes
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train).astype(np.float32)  # Reduce memory
X_test_scaled = scaler.transform(X_test).astype(np.float32)

# Train XGBoost (original model)
xgb = XGBClassifier(objective='multi:softprob', eval_metric='mlogloss', max_depth=3, 
                   n_estimators=50, learning_rate=0.03, colsample_bytree=0.8, 
                   subsample=0.9, min_child_weight=1)
xgb.fit(X_train, y_train)

# Train Gaussian Naive Bayes (no NaN values, imputed)
gnb = GaussianNB()
gnb.fit(X_train_scaled, y_train)

# Train Multinomial Naive Bayes (suitable for count data)
mnb = MultinomialNB()
# Scale to positive values for MultinomialNB
X_train_mnb = X_train_scaled - X_train_scaled.min() + 1e-6
X_test_mnb = X_test_scaled - X_test_scaled.min() + 1e-6
mnb.fit(X_train_mnb, y_train)

# Train Bernoulli Naive Bayes
bnb = BernoulliNB()
bnb.fit(X_train_scaled, y_train)

# Train k-Nearest Neighbors
knn = KNeighborsClassifier(n_neighbors=5, metric='minkowski')
knn.fit(X_train_scaled, y_train)

print("All models trained successfully!")
```

**Đợt đích:** Huấn luyện 5 mô hình với tiền xử lý.

**Giải thích từng dòng:**
- Nhập các mô-đun sklearn. **Lý do:** Cho pipeline ML.

- `X_train = np.array(X_train, dtype=np.float32)`: Chuyển đổi sang numpy. **Lý do:** Sklearn yêu cầu mảng.

- `imputer = SimpleImputer(strategy='mean')`: Xử lý NaN. **Lý do:** Mô hình không thể xử lý NaN.

- `X_train = imputer.fit_transform(X_train)`: Huấn luyện trên tập huấn luyện. **Lý do:** Tránh rò rỉ dữ liệu.

- `scaler = StandardScaler()`: Chuẩn hóa các đặc trưng. **Lý do:** Đối với các mô hình dựa trên khoảng cách (kNN, NB).

- `xgb = XGBClassifier(...)`: Khởi tạo XGBoost. **Lý do:** Các tham số được tinh chỉnh để đạt tốc độ/độ chính xác cao. - `xgb.fit(X_train, y_train)`: Huấn luyện XGB. **Lý do:** Mô hình chính.

- `gnb = GaussianNB()`: Khởi tạo GNB. **Lý do:** Dành cho các đặc trưng liên tục.

- `gnb.fit(X_train_scaled, y_train)`: Huấn luyện GNB. **Lý do:** Dữ liệu đã được hiệu chỉnh.

- `mnb = MultinomialNB()`: Khởi tạo MNB. **Lý do:** Dành cho dữ liệu dạng đếm.

- `X_train_mnb = X_train_scaled - X_train_scaled.min() + 1e-6`: Chuyển sang giá trị dương. **Lý do:** MNB yêu cầu giá trị dương.

- `bnb = BernoulliNB()`: Khởi tạo BNB. **Lý do:** Dành cho các đặc trưng nhị phân.
- `knn = KNeighborsClassifier(n_neighbors=5)`: Khởi tạo kNN. **Lý do:** Các mẫu cục bộ.

- `print("Tất cả các mô hình đã được huấn luyện thành công!")`: Xác nhận. **Lý do:** Phản hồi của người dùng.

**Lý do quan trọng:** Đa dạng tập hợp; xử lý trước đảm bảo tính tương thích.
---

## Cell 48: Make Predictions

```python
# Make predictions with all models
xgb_preds = xgb.predict_proba(X_test)
gnb_preds = gnb.predict_proba(X_test_scaled)
mnb_preds = mnb.predict_proba(X_test_mnb)
bnb_preds = bnb.predict_proba(X_test_scaled)
knn_preds = knn.predict_proba(X_test_scaled)

# Ensemble predictions (weighted average)
ensemble_preds = (
    0.5 * xgb_preds + 
    0.15 * gnb_preds + 
    0.1 * mnb_preds + 
    0.1 * bnb_preds + 
    0.15 * knn_preds
)

# Use ensemble predictions for final submission
y_pred = ensemble_preds
```

**Mục đích:** Dự kiến ​​​​tất cả mô hình và quần thể.

**Giải thích từng dòng:**
- `xgb_preds = xgb.predict_proba(X_test)`: Dự đoán hiệu suất cho XGBoost. **Mục tiêu:** Lấy được nhóm dự án.
- `gnb_preds = gnb.predict_proba(X_test_scaled)`: Expected for Gaussian NB. **Mục đích:** Tương tự.
- `ensemble_preds = (0.5 * xgb_preds + ...)`: **Ensemble** (kết hợp) bằng trung bình có trọng số. **Mục đích:** Kết quả được mong đợi để cải thiện độ chính xác, XGBoost điểm cao số 1.
- `y_pred = quần_preds`: Gán cho y_pred. **Mục đích:** Sử dụng để submit.
- Đặt y_pred.

**Lý do quan trọng:** Ensemble cải thiện độ bền so với mô hình đơn lẻ.

---

## Cell 49: Prepare Submission Data

```python
#Finding the new products to be predicted by test users
# Store needed data before cleaning up memory
test_users = {}
test_data_for_products = df_pd[(df_pd['fecha_dato'] == '2016-05-28') & (df_pd['ncodpers'].isin(df_test_pd['ncodpers'].to_numpy()))].copy()

for idx, row in tqdm(test_data_for_products.iterrows()):
    cust_id = row['ncodpers']
    # Find indices where products are NOT purchased (value == 0)
    product_vector = row[target_cols].values
    test_users[cust_id] = np.where(product_vector == 0)[0]

# Store df_pd before cleanup if needed for later
test_df_backup = df_pd.copy()

del df_pd, df_test_pd
gc.collect()

# Predictions using pre-computed test data
test_user_ratings = {}
k = 0
for i in tqdm(test_cust_ids):
    if i in test_users:
        test_user_ratings[i] = y_pred[k][test_users[i]]
    else:
        # Fallback: all products available if not found
        test_user_ratings[i] = y_pred[k]
    k += 1

final_preds = []
test_ids = []
for i in tqdm(test_user_ratings.keys()):
    if i in test_users:
        indices = test_users[i]
        scores = test_user_ratings[i]
        # Get top 7 products
        if len(indices) > 0:
            top_seven_idx = indices[np.argsort(scores)[::-1][:7]]
            top_seven_products = [target_cols[idx] for idx in top_seven_idx]
        else:
            # If no products available, get top 7 from all products
            top_seven_products = [target_cols[idx] for idx in np.argsort(y_pred[test_cust_ids.tolist().index(i)])[::-1][:7]]
    else:
        # Fallback
        top_seven_products = [target_cols[idx] for idx in np.argsort(y_pred[test_cust_ids.tolist().index(i)])[::-1][:7]]
    
    final_preds.append(" ".join(top_seven_products))
    test_ids.append(i)

# Create submission file using polars for memory efficiency
submission_df = pl.DataFrame({
    'ncodpers': test_ids,
    'added_products': final_preds
})
submission_df = submission_df.sort('ncodpers')
submission_df.write_csv('/kaggle/working/submission.csv')

print("Ensemble submission file created successfully!")
```
**Mục đích:** Tạo file submit với 7 sản phẩm được mong đợi nhất.

**Giải thích từng dòng:**
- `test_users = {}`: Dict lưu sản phẩm chưa mua. **Lý do:** Chỉ giới thiệu sản phẩm mới.
- `test_data_for_products = df_pd[(df_pd['fecha_dato'] == '2016-05-28') & (df_pd['ncodpers'].isin(df_test_pd['ncodpers'].to_numpy()))].copy()`: Lọc dữ liệu kiểm tra. **Lý do:** Nhận dữ liệu tháng mới nhất cho các sản phẩm sở hữu.
- `for idx, row in tqdm(test_data_for_products.iterrows())`: Lặp lại dữ liệu kiểm tra. **Lý do:** Xây dựng lệnh test_users.
- `cust_id = row['ncodpers']`: Lấy ID khách hàng. **Lý do:** Khóa cho từ điển.

- `product_vector = row[target_cols].values`: Lấy các sản phẩm đã sở hữu. **Lý do:** 1=đã sở hữu, 0=chưa sở hữu.

- `test_users[cust_id] = np.where(product_vector == 0)[0]`: Chỉ mục không thuộc sở hữu. **Lý do:** Chỉ dự đoán các mục chưa sở hữu.

- `test_df_backup = df_pd.copy()`: Sao lưu dữ liệu. **Lý do:** An toàn, mặc dù không được sử dụng.

- `del df_pd, df_test_pd`: Giải phóng bộ nhớ. **Lý do:** Dữ liệu lớn, tiết kiệm RAM.

- `gc.collect()`: Thu gom rác. **Lý do:** Buộc dọn dẹp bộ nhớ.

- `test_user_ratings = {}`: Từ điển cho các dự đoán. **Lý do:** Ánh xạ khách hàng với xác suất.
- `k = 0`: Bộ đếm. **Lý do:** Chỉ mục cho y_pred.

- `for i in tqdm(test_cust_ids)`: Lặp qua khách hàng. **Lý do:** Xử lý từng khách hàng.

- `if i in test_users:`: Kiểm tra xem khách hàng có tồn tại hay không. **Lý do:** Xử lý dữ liệu thiếu.

- `test_user_ratings[i] = y_pred[k][test_users[i]]`: Lấy xác suất cho các sản phẩm chưa được sở hữu. **Lý do:** Lọc dự đoán.

- `else: test_user_ratings[i] = y_pred[k]`: Sử dụng tất cả sản phẩm làm phương án dự phòng. **Lý do:** Nếu không có dữ liệu nào được sở hữu.

- `k += 1`: Tăng bộ đếm. **Lý do:** Khách hàng tiếp theo.

- `final_preds = []`: Danh sách các kết quả đã gửi. **Lý do:** Thu thập chuỗi.
- `test_ids = []`: Danh sách ID. **Lý do:** So khớp với preds.
- `for i in tqdm(test_user_ratings.keys())`: Lặp qua các xếp hạng. **Lý do:** Xây dựng top 7.
- `if i in test_users:`: Kiểm tra lại. **Lý do:** Logic nhất quán.
- `indices = test_users[i]`: Lấy các chỉ mục chưa được sở hữu. **Lý do:** Sản phẩm khả dụng.

- `scores = test_user_ratings[i]`: Lấy xác suất. **Lý do:** Để sắp xếp.

- `if len(indices) > 0:`: Kiểm tra xem sản phẩm có khả dụng hay không. **Lý do:** Tránh giá trị rỗng.
- `top_seven_idx = indices[np.argsort(scores)[::-1][:7]]`: Sắp xếp giảm dần, 7 phần tử hàng đầu. **Lý do:** Các sản phẩm có xác suất cao nhất.
- `top_seven_products = [target_cols[idx] for idx in top_seven_idx]`: Ánh xạ tới tên. **Lý do:** Dễ đọc.
- `else: top_seven_products = [target_cols[idx] for idx in np.argsort(y_pred[test_cust_ids.tolist().index(i)])[::-1][:7]]`: Dự phòng, tất cả 7 phần tử hàng đầu. **Lý do:** Nếu không có phần tử nào chưa được sở hữu.
- `else: top_seven_products = [target_cols[idx] for idx in np.argsort(y_pred[test_cust_ids.tolist().index(i)])[::-1][:7]]`: Cùng phương án dự phòng. **Lý do:** Nhất quán.

- `final_preds.append(" ".join(top_seven_products))`: Phân tách bằng dấu cách. **Lý do:** Định dạng Kaggle.

- `test_ids.append(i)`: Thêm ID. **Lý do:** Dành cho DF.

- `submission_df = pl.DataFrame({...})`: Tạo DF. **Lý do:** Hiệu quả về Polar.

- `submission_df = submission_df.sort('ncodpers')`: Sắp xếp theo ID. **Lý do:** Định dạng bắt buộc.
- `submission_df.write_csv(...)`: Xuất file. **Lý do:** Gửi lên Kaggle.

- `print("Ensemble submission file created successfully!")`: Xác nhận. **Lý do:** Phản hồi của người dùng.

**Lý do quan trọng:** Định dạng theo quy tắc, chỉ đề xuất các sản phẩm mới để chấm điểm MAP@7.