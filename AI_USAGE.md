# Khai Báo Sử Dụng AI (AI Usage Documentation)

## 1. Tools Used (Công cụ AI đã sử dụng)
* **Google Gemini:** Hỗ trợ hệ thống hóa kiến thức lý thuyết, rà soát quy trình thiết kế (`Define & Design`) và chuẩn hóa cấu trúc tài liệu dự án.
* **AI Coding Agent:** Visual Studio Code (GitHub Copilot).

## 2. Main Purposes (Mục đích sử dụng chính)
* Phân rã yêu cầu của bài thực hành *Practice 1: Classifying Spam Emails* thành các module độc lập theo đúng vòng lặp phát triển chuẩn (Core loop).
* Tham khảo cú pháp các thư viện xử lý dữ liệu và trực quan hóa (`pandas`, `matplotlib`, `seaborn`) cho quy trình EDA 5 bước.
* Hỗ trợ tạo khung mã nguồn tiền xử lý văn bản (`TF-IDF`) và huấn luyện đối chiếu 3 thuật toán phân loại (`Logistic Regression`, `SVM`, `Naive Bayes`).

## 3. Student Contributions (Đóng góp trực tiếp của sinh viên)
* Tự tìm kiếm, tải xuống và kiểm tra cấu trúc bộ dữ liệu thực tế `email.csv` từ Kaggle.
* Tự lập bản đặc tả bài toán (`Define`) và thiết kế kiến trúc luồng xử lý (`Design`) trước khi viết mã nguồn.
* Tự xác định các rủi ro kỹ thuật (như rò rỉ dữ liệu, mất cân bằng lớp, nhiễu miền dữ liệu) để đặt ra các ràng buộc chặt chẽ trong từng câu lệnh giao việc cho AI.
* Trực tiếp thực thi, kiểm tra kết quả từng module, phân tích các biểu đồ EDA và biên soạn nội dung slide thuyết trình.

## 4. Important AI-Generated Components (Các thành phần chính có sự hỗ trợ của AI)
* Khung mã nguồn kiểm tra schema và xuất lưới biểu đồ phân tích đơn biến, đa biến trong module khám phá dữ liệu (`eda.py`).
* Hàm tiền xử lý làm sạch văn bản bằng biểu thức chính quy (`clean_text`) và thiết lập bộ trích xuất đặc trưng `TfidfVectorizer`.
* Vòng lặp huấn luyện song song 3 thuật toán và xuất biểu đồ Ma trận nhầm lẫn (`train_evaluate.py`).
* Khung giao diện dòng lệnh phục vụ kiểm thử dự đoán trên email mới (`predict_demo.py`).
## 5. Prompt Purpose (Mục đích các lượt Prompt)
* **Lượt 1 (Define & Design):** Phân rã yêu cầu bài Lab 1 theo quy trình EDA 5 bước, thiết kế kiến trúc luồng dữ liệu 6 trạm và xây dựng bộ khung tài liệu nền (`README.md`, `AI_USAGE.md`).
* **Lượt 2 (Schema & EDA):** Yêu cầu AI Agent tạo module `src/eda.py` để kiểm toán schema, lọc bỏ bản ghi nhiễu ngoài miền `{'ham', 'spam'}`, chia phân tầng 80/20 và xuất lưới biểu đồ phân tích đơn biến, đa biến trên tập Train.
* **Lượt 3 (Preprocessing & Modeling):** Yêu cầu AI Agent tạo module `src/train_evaluate.py` để làm sạch văn bản, biến đổi TF-IDF chống rò rỉ dữ liệu và huấn luyện đối chiếu 3 thuật toán phân loại.
* **Lượt 4 (Inference Demo):** Yêu cầu AI Agent tạo module `src/predict_demo.py` phục vụ kiểm thử dự đoán tương tác trên các email mới.

### Phụ lục: Chi tiết nguyên văn các Prompt đã giao cho AI Agent

#### Lượt 2: Schema Audit, Data Splitting & 5-Step EDA (`src/eda.py`)
> **Prompt:** Hãy đóng vai trò Kỹ sư Khoa học Dữ liệu và viết mã nguồn hoàn chỉnh cho tệp `src/eda.py` trong dự án phân loại email rác (`Spam_Email_Classification_Lab1`) tuân thủ nghiêm ngặt các yêu cầu kỹ thuật sau:
> 1. **Đọc dữ liệu & Kiểm toán Schema (Bước 1):** Đọc tệp `data/email.csv` (2 cột `Category` và `Message`); in báo cáo kiểm toán cấu trúc ban đầu (`shape`, kiểu dữ liệu, giá trị `null`, bản ghi trùng lặp, tần suất giá trị cột `Category`); lọc giữ miền nhãn hợp lệ `{'ham', 'spam'}` (loại bỏ dòng nhiễu `{"mode":"full"`), xóa trùng lặp và ánh xạ nhãn `label` (`spam` = 1, `ham` = 0).
> 2. **Chia tách Dữ liệu Phân tầng (Bước 2):** Chia tập sạch thành Train (80%) và Test (20%) theo `Stratified Split` (`random_state=42`); in tỷ lệ lớp để kiểm chứng; khóa kín tập Test và chỉ thực hiện EDA trên tập Train.
> 3. **Phân tích Đơn biến trên tập Train (Bước 3):** Tạo đặc trưng tạm `char_len` và `digit_count`; vẽ lưới 3 biểu đồ (Bar chart phân bố lớp, Histogram + KDE độ dài ký tự, Boxplot ngoại lai) lưu tại `outputs/eda_univariate.png`.
> 4. **Phân tích Quan hệ Đa biến theo Nhóm nhãn (Bước 4):** Vẽ lưới 3 biểu đồ (Boxplot độ dài ký tự theo lớp, Boxplot số lượng chữ số theo lớp, Horizontal Bar Top 10 từ khóa tiếng Anh $\ge 3$ ký tự đã lọc stop words trong nhóm `spam`) lưu tại `outputs/eda_bivariate.png`.
> 5. **Yêu cầu chất lượng mã nguồn:** Tự động tạo thư mục `outputs/` nếu chưa có; không dùng `plt.show()`, lưu trực tiếp ra tệp ảnh và in thông báo hoàn tất ra console.


#### Lượt 3: Text Preprocessing, TF-IDF & Multi-Model Evaluation (`src/train_evaluate.py`)
> **Prompt:** Hãy đóng vai trò Kỹ sư Khoa học Dữ liệu và viết mã nguồn hoàn chỉnh cho tệp `src/train_evaluate.py` trong dự án phân loại email rác (`Spam_Email_Classification_Lab1`) tuân thủ nghiêm ngặt các yêu cầu kỹ thuật sau:
> 1. **Nạp dữ liệu & Tái lập chia tách chuẩn (Chống rò rỉ dữ liệu):** Đọc tệp `data/email.csv`, áp dụng lại quy tắc làm sạch giống hệt bước EDA: chỉ giữ lại các bản ghi có giá trị cột `Category` thuộc miền hợp lệ `{'ham', 'spam'}`, xóa bỏ các bản ghi trùng lặp (còn 5.157 mẫu sạch) và ánh xạ nhãn nhị phân `label` (`spam` = 1, `ham` = 0); chia dữ liệu thành Tập Huấn luyện (80% – 4.125 mẫu) và Tập Kiểm thử (20% – 1.032 mẫu) bằng phương pháp chia phân tầng (`Stratified Split`) theo cột `label` với `random_state=42`.
> 2. **Tiền xử lý văn bản & Trích xuất đặc trưng TF-IDF:** Xây dựng hàm làm sạch văn bản (`clean_text`) áp dụng cho cả hai tập: chuyển toàn bộ chữ về dạng chữ thường, loại bỏ thẻ HTML, đường dẫn URL và các ký tự dấu câu/khoảng trắng thừa, nhưng **bắt buộc giữ lại các chữ số** (vì kết quả EDA cho thấy mật độ chữ số là đặc trưng phân tách mạnh giữa thư rác và thư thường). Khởi tạo bộ trích xuất đặc trưng `TfidfVectorizer` (loại bỏ *stop words* tiếng Anh, sử dụng cụm từ 1–2 từ `ngram_range=(1, 2)`, giới hạn tối đa khoảng 3.000 đặc trưng tiêu biểu nhất `max_features=3000`). **Ràng buộc chống rò rỉ dữ liệu:** Chỉ thực hiện học từ điển và biến đổi (`fit_transform`) trên văn bản đã làm sạch của Tập Huấn luyện (80%), sau đó chỉ dùng bộ biến đổi đã học (`transform`) áp dụng lên Tập Kiểm thử (20%).
> 3. **Huấn luyện đối chiếu 3 thuật toán phân loại:** Huấn luyện lần lượt 3 mô hình trên ma trận đặc trưng TF-IDF của Tập Huấn luyện với `random_state=42` (nếu thuật toán hỗ trợ): (1) **Logistic Regression** (`max_iter=1000`); (2) **SVM (Linear Kernel)** (`SVC(kernel='linear', probability=True, random_state=42)`); (3) **Multinomial Naive Bayes** (`MultinomialNB`).
> 4. **Đánh giá hiệu năng & Trực quan hóa Ma trận nhầm lẫn:** Thực hiện dự đoán trên Tập Kiểm thử (20% – 1.032 mẫu) cho cả 3 mô hình; in ra màn hình console bảng tổng hợp so sánh đầy đủ 4 chỉ số (`Accuracy`, `Precision`, `Recall`, và `F1-score` cho lớp `spam`) làm tròn 4 chữ số thập phân, kèm báo cáo phân loại chi tiết (`classification_report`); vẽ lưới 3 biểu đồ heatmap **Ma trận nhầm lẫn (`Confusion Matrix`)** đặt cạnh nhau cho 3 thuật toán (nhãn trục thực tế và dự đoán là `Ham` và `Spam`), lưu thành tệp ảnh chất lượng cao tại `outputs/confusion_matrices.png`.
> 5. **Lựa chọn & Đóng gói mô hình tốt nhất:** Tự động chọn ra thuật toán đạt chỉ số **F1-score** cao nhất trên Tập Kiểm thử; lưu bộ trích xuất `TfidfVectorizer` đã huấn luyện vào `models/tfidf_vectorizer.pkl` và mô hình chiến thắng vào `models/best_spam_model.pkl` bằng thư viện `joblib`.
> 6. **Yêu cầu chất lượng mã nguồn:** Tự động tạo thư mục `outputs/` và `models/` nếu chưa tồn tại; không dùng `plt.show()` làm chặn luồng chạy, lưu trực tiếp tệp ảnh và in thông báo tên mô hình tốt nhất kèm điểm F1-score ra console.


#### Lượt 4: Interactive CLI Inference Demo (`src/predict_demo.py`)
> **Prompt:** Hãy đóng vai trò Kỹ sư Khoa học Dữ liệu và viết mã nguồn hoàn chỉnh cho tệp `src/predict_demo.py` trong dự án phân loại email rác (`Spam_Email_Classification_Lab1`) tuân thủ nghiêm ngặt các yêu cầu kỹ thuật sau:
> 1. **Nạp tài nguyên đã đóng gói:** Kiểm tra sự tồn tại và nạp bộ trích xuất đặc trưng `models/tfidf_vectorizer.pkl` cùng mô hình chiến thắng `models/best_spam_model.pkl` (Linear SVM) bằng thư viện `joblib`; nếu chưa tìm thấy tệp, in thông báo hướng dẫn người dùng chạy `python src/train_evaluate.py` trước khi thoát chương trình một cách an toàn.
> 2. **Đồng bộ hóa đường ống tiền xử lý:** Xây dựng lại hàm làm sạch văn bản (`clean_text`) với quy tắc giống hệt module huấn luyện: chuyển về chữ thường, loại bỏ thẻ HTML, đường dẫn URL và dấu câu/khoảng trắng thừa, nhưng **bắt buộc giữ lại các chữ số**; sau đó biến đổi chuỗi đã làm sạch bằng phương thức `.transform()` của `TfidfVectorizer` đã nạp.
> 3. **Hàm dự đoán & Tính độ tin cậy:** Xây dựng hàm nhận vào một chuỗi nội dung email thô, trả về nhãn phân loại (`SPAM (Thư rác)` nếu nhãn là 1, `NOT SPAM (Thư thường)` nếu nhãn là 0) kèm theo tỷ lệ phần trăm độ tin cậy (`predict_proba` nhân 100 và làm tròn 2 chữ số thập phân).
> 4. **Chạy thử nghiệm mẫu cố định & Vòng lặp tương tác CLI:**
>    * Khi khởi chạy chương trình, tự động chạy kiểm thử và in kết quả (nhãn dự đoán + độ tin cậy) cho 2 mẫu email ví dụ chuẩn từ tài liệu dự án: (1) `"URGENT! Your mobile number has won $5,000 cash prize. Call 09061701461 to claim now!"` và (2) `"Hi team, please find attached the meeting notes for tomorrow's Machine Learning lab."`.
>    * Sau đó mở vòng lặp tương tác trên Terminal cho phép người dùng nhập trực tiếp bất kỳ nội dung email nào từ bàn phím để kiểm tra phân loại ngay lập tức, bỏ qua chuỗi rỗng và thoát sạch sẽ khi người dùng nhập `exit` hoặc `quit`.


## 6. Student Modifications (Các chỉnh sửa & tùy biến của sinh viên)
* **Xử lý lỗi miền dữ liệu đặc thù:** Tự bổ sung bước lọc chỉ giữ lại các bản ghi thuộc miền nhãn hợp lệ `{'ham', 'spam'}` và loại bỏ dòng trùng lặp sau khi phát hiện bản ghi nhiễu (`{"mode":"full"`) ở cuối tệp `email.csv`.
* **Kiểm soát chống rò rỉ dữ liệu (Data Leakage):** Ràng buộc thứ tự thực thi bắt buộc chia tập dữ liệu (`train_test_split` kèm tham số `stratify`) trước khi thực hiện EDA chi tiết và trước khi gọi `fit_transform` trên `TfidfVectorizer`.
* **Tinh chỉnh trực quan hóa:** Điều chỉnh giới hạn trục tọa độ trên biểu đồ hộp (Boxplot) để quan sát rõ sự phân hóa khoảng tứ phân vị giữa hai nhóm `ham` và `spam` thay vì bị kéo giãn bởi các email ngoại lai quá dài.
* **Bảo toàn đặc trưng chữ số trong tiền xử lý:** Dựa trên bằng chứng EDA (trung vị 16 chữ số ở `spam` so với 0 ở `ham`), yêu cầu hàm `clean_text` giữ nguyên các chữ số thay vì xóa bỏ toàn bộ ký tự số, đồng thời cấu hình `SVC(kernel='linear', probability=True)` để phục vụ xuất xác suất dự đoán.

## 7. Validation Method (Phương pháp kiểm chứng)
* **Kiểm chứng dữ liệu (Data Audit):** Kiểm tra kích thước bảng (`shape`), giá trị khuyết thiếu (`isnull`) và đối chiếu tỷ lệ phân bố nhãn trước và sau khi chia tách để đảm bảo không phát sinh giá trị `NaN` và giữ nguyên tỷ lệ mất cân bằng lớp (~87,6% `ham` / ~12,4% `spam`).
* **Kiểm chứng mô hình (Model Validation):** Đánh giá hiệu năng trên tập Test độc lập (1.032 mẫu) thông qua Ma trận nhầm lẫn (`outputs/confusion_matrices.png`) cùng các chỉ số `Precision`, `Recall`, và `F1-score`; đối chiếu kết quả cho thấy **Linear SVM** đạt F1-score cao nhất (**0.9091**) nên được chọn đóng gói thành `models/best_spam_model.pkl`.
* **Kiểm thử thực tế (Inference Test):** Chạy kiểm thử qua CLI (`src/predict_demo.py`) trên các mẫu email chưa từng xuất hiện trong tập dữ liệu: mô hình nhận diện chính xác thư rác quảng cáo (`SPAM`, độ tin cậy `100.00%`) và thư trao đổi công việc (`NOT SPAM`, độ tin cậy `99.58%`), đồng thời xử lý an toàn trường hợp thiếu tệp mô hình hoặc chuỗi nhập rỗng.