# Phân tích cảm xúc đánh giá khóa học Coursera

Dự án thực hành học phần Nhập môn Học máy. Mô hình đọc văn bản đánh giá và dự đoán một trong ba nhãn **tiêu cực**, **trung lập**, **tích cực**. Bản demo Streamlit dùng Pipeline TF-IDF và bộ phân loại đã huấn luyện.

## Dữ liệu

Tải bộ [100K Coursera’s Course Reviews Dataset](https://www.kaggle.com/datasets/septa97/100k-courseras-course-reviews-dataset) trên Kaggle. Giải nén và đặt tệp **reviews_by_course.csv** vào thư mục **du_lieu/**. Tệp có ba cột **CourseId**, **Review** và **Label**. Xem thông tin nguồn và mã SHA-256 trong [NGUON_DU_LIEU.md](du_lieu/NGUON_DU_LIEU.md).

Điểm sao được dùng làm nhãn tham chiếu. Một hoặc hai sao là tiêu cực, ba sao là trung lập, bốn hoặc năm sao là tích cực. Những nhận xét vừa khen vừa chê vẫn có thể khó phân lớp dù đã có điểm sao.

Kho mã nguồn dùng dữ liệu tải riêng và sinh mô hình cùng kết quả trong lúc chạy. Git bỏ qua các tệp dữ liệu, mô hình và thư mục kết quả này.

## Chạy thử và mở ứng dụng

Dùng **Python 3.12** và mở terminal ở thư mục chứa README. Các lệnh dưới đây huấn luyện nhanh trên 1.500 đánh giá rồi lưu Pipeline ở **mo_hinh/best_model.joblib** để Streamlit nạp.

### Windows PowerShell

```powershell
py -3.12 -m venv .venv
$pythonDuAn = ".\.venv\Scripts\python.exe"
& $pythonDuAn -m pip install -r requirements.txt
& $pythonDuAn ma_nguon/run_experiments.py --seeds 1 --sample 1500 --no-rf --skip-ablation --out mo_hinh
& $pythonDuAn -m streamlit run ma_nguon/app.py
```

### Linux hoặc macOS

```bash
python3.12 -m venv .venv
python_du_an=.venv/bin/python
"$python_du_an" -m pip install -r requirements.txt
"$python_du_an" ma_nguon/run_experiments.py --seeds 1 --sample 1500 --no-rf --skip-ablation --out mo_hinh
"$python_du_an" -m streamlit run ma_nguon/app.py
```

Mở địa chỉ được Streamlit in ở terminal, thường là **http://localhost:8501**. Chọn câu mẫu hoặc nhập một đánh giá tiếng Anh rồi bấm **Dự đoán**. Biểu đồ thể hiện điểm của ba lớp. Với Linear SVM, đây là điểm tương đối chưa được hiệu chỉnh xác suất.

## Tái lập thực nghiệm trong báo cáo

Dùng Python trong môi trường **.venv** đã cài ở trên. Nếu đã kích hoạt môi trường, dùng các lệnh bên dưới với **python**. Trên PowerShell cũng có thể gọi **& $pythonDuAn** ở đầu mỗi lệnh.

```bash
python ma_nguon/run_experiments.py --seeds 3 --out ket_qua_chay_lai
python ma_nguon/phan_tich.py --out ket_qua_chay_lai
```

Lệnh huấn luyện chạy ba lần chia theo khóa học với seed **42, 43, 44**, ghi bảng điểm theo từng seed, bảng trung bình và dự đoán của seed đầu. Lệnh phân tích tạo hình thống kê, kiểm tra chênh lệch kết quả và ước lượng khoảng tin cậy bằng bootstrap theo khóa học. Random Forest 300 cây có thể mất nhiều thời gian hơn các mô hình tuyến tính.

Để dùng Pipeline của lần chạy đầy đủ cho ứng dụng, chép **ket_qua_chay_lai/best_model.joblib** vào **mo_hinh/best_model.joblib**, rồi mở lại Streamlit.

### Kết quả trên ba lần chia theo khóa học

| Mô hình | Macro-F1 | Accuracy |
| --- | ---: | ---: |
| Dự đoán lớp đa số | 0,3169 | 0,9062 |
| Complement Naive Bayes | 0,5359 | 0,8304 |
| Logistic Regression | 0,6071 | 0,8923 |
| **Linear SVM** | **0,6305** | **0,9141** |
| Random Forest | 0,3445 | 0,9069 |

Các số trên thuộc cấu hình đầy đủ trong báo cáo. Phép chạy nhanh trên 1.500 đánh giá cho một bộ số riêng. Macro-F1 lấy trung bình F1 của ba lớp, nên phù hợp với dữ liệu có khoảng 90,62% đánh giá tích cực sau tiền xử lý.

### Phép thử DistilBERT

Cài các thư viện bổ sung rồi tạo tập dự đoán kiểm thử của mô hình truyền thống từ đúng mẫu 1.500 đánh giá. Lệnh DistilBERT giữ cố định bộ mã hóa, chỉ huấn luyện đầu phân loại và đối chiếu dự đoán trên cùng tập kiểm thử.

```bash
python -m pip install -r requirements-transformer.txt
python ma_nguon/run_experiments.py --seeds 1 --sample 1500 --no-rf --skip-ablation --out ket_qua_tham_do
python ma_nguon/finetune_transformer.py --sample 1500 --seed 42 --freeze-encoder --epochs 1 --bs 16 --lr 0.0005 --max-len 64 --out ket_qua_distilbert_chay_lai --preds ket_qua_tham_do/test_preds_seed42.csv
```

Lần chạy đầu cần tải [checkpoint DistilBERT](https://huggingface.co/distilbert/distilbert-base-uncased). Với checkpoint đã lưu trên máy, dùng **--model** và đường dẫn đến thư mục đó. Phép thử trong báo cáo chấm trên 300 đánh giá của tập con.

## Đọc mã nguồn

| Tệp | Vai trò |
| --- | --- |
| [common.py](ma_nguon/common.py) | Ánh xạ sao, làm sạch văn bản, chia theo CourseId và tính độ đo |
| [run_experiments.py](ma_nguon/run_experiments.py) | Tìm siêu tham số, so sánh mô hình và lưu Pipeline |
| [phan_tich.py](ma_nguon/phan_tich.py) | Tạo hình thống kê, lấy mẫu lỗi và bootstrap theo khóa học |
| [finetune_transformer.py](ma_nguon/finetune_transformer.py) | Huấn luyện và đánh giá đầu phân loại DistilBERT |
| [app.py](ma_nguon/app.py) | Nạp Pipeline và hiển thị kết quả trên Streamlit |
| [kiem_tra.py](ma_nguon/kiem_tra.py) | Đối chiếu số liệu với dữ liệu, mô hình và kết quả đi kèm bản nộp tiểu luận |

Ba điểm khi đọc mã huấn luyện

- **Chia theo khóa học.** Tất cả đánh giá của một CourseId nằm cùng một phía của phép chia ngoài. Chọn siêu tham số bằng kiểm định chéo theo nhóm trong tập huấn luyện.
- **Học TF-IDF trong Pipeline.** Từ vựng và trọng số từ được fit từ dữ liệu huấn luyện của từng fold. Cấu hình chính giữ từ phủ định.
- **Phân biệt đo kết quả và chạy demo.** Số đo đến từ các tập kiểm thử đã tách. Sau khi đánh giá, Pipeline được fit lại trên toàn bộ dữ liệu đã xử lý để đưa vào ứng dụng.
