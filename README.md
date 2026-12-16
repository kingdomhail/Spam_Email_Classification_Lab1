# Practice 1: Classifying Spam Emails (Hệ Thống Phân Loại Email Rác)

## 1. Project Overview (Tổng quan dự án)
Dự án xây dựng một quy trình Học máy có giám sát (Supervised Learning) hoàn chỉnh nhằm tự động phát hiện và phân loại thư rác (`spam`) khỏi thư thông thường (`ham`). Hệ thống được thiết kế tuân thủ chặt chẽ quy trình khám phá dữ liệu 5 bước (5-step EDA), nguyên tắc chống rò rỉ dữ liệu (Data Leakage) và quy trình phát triển có kiểm chứng theo từng cột mốc trên Git.

## 2. Problem Statement (Phát biểu bài toán)
* **Loại bài toán:** Phân loại nhị phân (Binary Classification).
* **Đầu vào ($X$):** Chuỗi văn bản nội dung email/tin nhắn thô từ bộ dữ liệu Kaggle (`email.csv` gồm 5.573 bản ghi gốc).
* **Đầu ra ($Y$):** Nhãn phân loại nhị phân `1` (`spam` – thư rác) hoặc `0` (`ham` – thư thường) kèm xác suất độ tin cậy.
* **Thách thức dữ liệu:** Tập dữ liệu có sự mất cân bằng lớp rõ rệt (~87% thư thường và ~13% thư rác), tồn tại các bản ghi trùng lặp và chứa giá trị nhiễu ngoài miền nhãn hợp lệ ở cuối tệp.
* **Đối tượng sử dụng:** Người dùng email cá nhân, quản trị viên hệ thống thư điện tử và giảng viên đánh giá bài thực hành học phần Máy học.

### Nguồn dữ liệu & Lý do lựa chọn (Dataset Selection Rationale)
* **Nguồn dữ liệu:** Bộ dữ liệu *Email Spam Detection Dataset* của tác giả `abdmental01` trên nền tảng Kaggle (`https://www.kaggle.com/datasets/abdmental01/email-spam-dedection`), tệp `email.csv` (~480 KB, 5.573 bản ghi thô, 2 cột `Category` và `Message`).
* **Kết quả kiểm toán & làm sạch:** Loại bỏ 1 bản ghi nhiễu ngoài miền (`{"mode":"full"`) và 415 bản ghi trùng lặp $\rightarrow$ giữ lại **5.157 mẫu sạch hợp lệ**, chia phân tầng 80/20 thành **4.125 mẫu Train** và **1.032 mẫu Test** (tỷ lệ ~87,6% `ham` / ~12,4% `spam`).
* **Lý do lựa chọn (đối chiếu 4 tiêu chí chuẩn):**
  1. **Tính phù hợp (Relevance):** Dữ liệu cung cấp trực tiếp cặp đầu vào văn bản ($X$) và nhãn phân loại nhị phân đã gán sẵn ($Y \in \{\text{ham}, \text{spam}\}$), đáp ứng đúng yêu cầu bài toán *Supervised Binary Classification*.
  2. **Quy mô đủ lớn (Size):** Với 5.157 mẫu sạch thực tế, tập dữ liệu vượt xa ngưỡng tối thiểu để trích xuất đặc trưng từ vựng (TF-IDF) và chia tách 80% Train / 20% Test mà vẫn đảm bảo độ tin cậy thống kê.
  3. **Tính đa dạng (Diversity):** Bao quát nhiều kịch bản thư rác thực tế (quảng cáo trúng thưởng, lừa đảo tài chính, dịch vụ khuyến mãi) xen lẫn các đoạn hội thoại/email trao đổi công việc thường ngày.
  4. **Chất lượng & Giá trị thực nghiệm (Quality):** Đạt điểm khả dụng (*Usability Score*) cao trên Kaggle, dễ dàng nạp vào quy trình xử lý, đồng thời vẫn chứa các thách thức thực tế (mất cân bằng lớp ~87,6% `ham` / ~12,4% `spam`, bản ghi trùng lặp và 1 dòng nhiễu ngoài miền nhãn ở cuối tệp) giúp kiểm chứng hiệu quả của quy trình làm sạch schema và các chỉ số Precision/Recall/F1-score.


## 3. Main Features (Tính năng chính)
* **Kiểm toán Schema & Làm sạch dữ liệu:** Tự động kiểm tra cấu trúc, kiểu dữ liệu, giá trị khuyết thiếu, trùng lặp và lọc bỏ các bản ghi ngoài miền giá trị hợp lệ `{'ham', 'spam'}`.
* **Khám phá dữ liệu (EDA 5 bước):** Phân tích đơn biến (phân bố nhãn, phân phối độ dài văn bản, ngoại lai) và đa biến theo nhóm nhãn (độ dài, mật độ chữ số, top từ khóa đặc trưng) trên tập huấn luyện.
* **Tiền xử lý & Trích xuất đặc trưng:** Làm sạch văn bản (xóa thẻ HTML, dấu câu, từ dừng) và chuyển đổi thành ma trận đặc trưng số bằng trọng số TF-IDF.
* **Huấn luyện & Đánh giá đa mô hình:** So sánh hiệu năng giữa 3 thuật toán **Logistic Regression**, **Linear SVM**, và **Multinomial Naive Bayes** thông qua Ma trận nhầm lẫn và các chỉ số Precision, Recall, F1-score.
* **Kiểm thử tương tác (Inference Demo):** Cho phép nhập trực tiếp nội dung email mới trên Terminal để kiểm tra khả năng phân loại thực tế.

### Phát hiện chính từ Khám phá dữ liệu (EDA Insights trên Tập Train)
* **Mất cân bằng lớp rõ rệt:** Nhóm `ham` chiếm ~87,6% (3.613 mẫu) và `spam` chiếm ~12,4% (512 mẫu), do đó sử dụng **F1-score**, **Precision**, **Recall** và **Confusion Matrix** làm thước đo đánh giá chính thay vì chỉ dùng `Accuracy`.
* **Phân hóa độ dài văn bản:** Trung vị độ dài của thư rác (`spam`) là **~148 ký tự**, cao gấp gần 3 lần thư thường (`ham`, trung vị **~53 ký tự**).
* **Mật độ chữ số & Từ khóa đặc trưng:** Nhóm `spam` có trung vị **16 chữ số/email** (khoảng tứ phân vị 9–22) trong khi nhóm `ham` có trung vị bằng **0**, kèm các từ khóa đặc trưng (`stop`, `prize`, `just`, `new`, `urgent`, `cash`, `win`). Do đó, bước tiền xử lý văn bản giữ lại thông tin chữ số thay vì xóa bỏ.


## 4. System Architecture (Kiến trúc hệ thống & Luồng dữ liệu)
Hệ thống vận hành theo kiến trúc đường ống tuyến tính 6 trạm xử lý độc lập, tách biệt hoàn toàn nhánh huấn luyện và nhánh kiểm thử:

```text
Tệp dữ liệu gốc (data/email.csv)
       │
       ▼
[Trạm 1: Schema Audit & Cleaning] ──► Lọc miền {'ham', 'spam'} & loại bỏ trùng lặp
       │
       ▼
[Trạm 2: Stratified Split (80/20)] ──► Khóa kín tập Test (Chặn rò rỉ dữ liệu)
       │
       ├──► [Trạm 3: EDA 5 Bước trên Train] ──► Xuất biểu đồ (outputs/) & bảng giả thuyết
       │
       ▼
[Trạm 4: Text Cleaning & TF-IDF] ────► Học từ điển trên Train -> Biến đổi lên Test
       │
       ▼
[Trạm 5: Model Training & Validation] ► Logistic Regression | Linear SVM | Naive Bayes
       │
       ▼
[Trạm 6: Model Saving & CLI Demo] ───► Lưu mô hình tốt nhất (models/) & dự đoán email mới
```

## 5. Folder Structure (Cấu trúc thư mục)
```text Spam_Email_Classification_Lab1/
├── data/
│   └── email.csv                 # Bộ dữ liệu email gốc tải từ Kaggle
├── src/
│   ├── eda.py                    # Module 1: Kiểm tra schema, chia tập 80/20 và xuất biểu đồ EDA 5 bước
│   ├── train_evaluate.py         # Module 2: Tiền xử lý, TF-IDF, huấn luyện 3 mô hình và đánh giá
│   └── predict_demo.py           # Module 3: Giao diện dòng lệnh kiểm thử dự đoán trên email mới
├── outputs/
│   ├── eda_univariate.png        # Biểu đồ phân tích đơn biến (Bar chart, Histogram, Boxplot)
│   ├── eda_bivariate.png         # Biểu đồ phân tích quan hệ theo nhóm nhãn (Ham vs Spam)
│   └── confusion_matrices.png    # Ma trận nhầm lẫn của 3 thuật toán trên tập Test
├── models/
│   ├── tfidf_vectorizer.pkl      # Bộ trích xuất đặc trưng TF-IDF đã huấn luyện (bỏ qua khi push Git)
│   └── best_spam_model.pkl       # Mô hình đạt F1-score cao nhất (bỏ qua khi push Git)
├── .gitignore                    # Cấu hình bỏ qua tệp rác, môi trường ảo và tệp mô hình nặng
├── requirements.txt              # Danh sách các thư viện Python cần thiết
├── README.md                     # Tài liệu mô tả thiết kế và hướng dẫn vận hành dự án
└── AI_USAGE.md                   # Tài liệu khai báo minh bạch quá trình sử dụng AI
```

## 6. Installation / Run / Test (Cài đặt, Chạy & Kiểm thử)
Yêu cầu môi trường:
- Python 3.9 trở lên.
- Thư viện phụ thuộc: pandas, numpy, matplotlib, seaborn, scikit-learn, joblib.

### Cài đặt thư viện
Mở Terminal tại thư mục gốc của dự án và chạy lệnh:
```bash 
pip install -r requirements.txt
```

### Trình tự thực thi từng Module
1. Chạy kiểm tra Schema và xuất biểu đồ EDA 5 bước:
```bash 
python src/eda.py
 ```
2. Chạy tiền xử lý, huấn luyện 3 mô hình và xuất kết quả đánh giá:
```bash 
python src/train_evaluate.py
 ```
3. Chạy demo kiểm thử dự đoán trên email mới:
```bash 
python src/predict_demo.py
 ```

## 7. Example Input-Output (Ví dụ đầu vào - đầu ra)
- **Input 1 (Thư rác quảng cáo):** `"URGENT! Your mobile number has won $5,000 cash prize. Call 09061701461 to claim now!"`
  - **Output 1:** `SPAM (Thư rác) | Confidence: 100.00%`
- **Input 2 (Thư công việc thường):** `"Hi team, please find attached the meeting notes for tomorrow's Machine Learning lab."`
  - **Output 2:** `NOT SPAM (Thư thường) | Confidence: 99.58%`

## 8. Results (Kết quả thực nghiệm trên tập Test)
| Thuật toán | Accuracy | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: | :---: |
| **Logistic Regression** | 0.9622 | 0.9785 | 0.7109 | 0.8235 |
| **SVM (Linear Kernel)** | **0.9787** | 0.9649 | **0.8594** | **0.9091** |
| **Naive Bayes (MultinomialNB)** | 0.9729 | **1.0000** | 0.7813 | 0.8772 |

* **Nhận xét mô hình tốt nhất:** **SVM (Linear Kernel)** đạt hiệu năng tổng thể cao nhất trên tập Test (1.032 mẫu) với **F1-Score = 0.9091** (Accuracy = 97,87%), cân bằng tối ưu giữa khả năng phát hiện thư rác (`Recall = 85,94%`, chỉ bỏ lọt 18/128 thư rác) và độ chính xác dự đoán (`Precision = 96,49%`, chỉ lọc nhầm 4/904 thư thường) theo biểu đồ `outputs/confusion_matrices.png`.


## 9. Limitations (Hạn chế của hệ thống)
- Tập dữ liệu huấn luyện chủ yếu gồm các tin nhắn/email ngắn bằng tiếng Anh, chưa bao quát email tiếng Việt hoặc các định dạng thư điện tử có cấu trúc phức tạp (header, tên miền người gửi, tệp đính kèm).
- Phương pháp biểu diễn TF-IDF chỉ xét tần suất xuất hiện của từ độc lập, chưa nắm bắt được ngữ nghĩa sâu hoặc các chiêu thức lách từ khóa tinh vi.

## 10. Future Improvements (Hướng phát triển)
- Kết hợp thêm các đặc trưng cấu trúc email (số lượng ký tự đặc biệt !, $, tỷ lệ chữ in hoa, độ dài chuỗi) vào ma trận đặc trưng TF-IDF.
- Thực hiện tinh chỉnh siêu tham số (GridSearchCV) và thử nghiệm các mô hình ngôn ngữ tiền huấn luyện (như DistilBERT) để nâng cao khả năng nhận diện ngữ cảnh.