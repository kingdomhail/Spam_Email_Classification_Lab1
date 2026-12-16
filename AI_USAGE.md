# Khai Báo Sử Dụng AI (AI Usage Documentation)

## 1. Tools Used (Công cụ AI đã sử dụng)
* **Google Gemini:** Hỗ trợ hệ thống hóa kiến thức lý thuyết, rà soát quy trình thiết kế (`Define & Design`) và chuẩn hóa cấu trúc tài liệu dự án.
* **AI Coding Agent (ví dụ: GitHub Copilot / Cursor / Windsurf):** *(Bạn điền tên công cụ Agent cụ thể mình sử dụng để sinh mã nguồn theo từng module).*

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
* **Lượt 1 (Define & Design):** Đối chiếu yêu cầu bài Lab 1 với quy trình EDA 5 bước của giảng viên và thiết kế kiến trúc phân rã module.
* **Lượt 2 (Schema & EDA):** Yêu cầu AI Agent tạo module kiểm tra cấu trúc dữ liệu, thực hiện chia phân tầng 80/20 và vẽ các biểu đồ phân tích trên tập Train.
* **Lượt 3 (Preprocessing & Modeling):** Yêu cầu AI Agent tạo module làm sạch văn bản, biến đổi TF-IDF chống rò rỉ dữ liệu và huấn luyện 3 thuật toán phân loại.
* **Lượt 4 (Inference Demo):** Yêu cầu AI Agent xây dựng kịch bản nhập liệu tương tác để kiểm thử mô hình trên các mẫu email thực tế.

## 6. Student Modifications (Các chỉnh sửa & tùy biến của sinh viên)
* **Xử lý lỗi miền dữ liệu đặc thù:** Tự bổ sung bước lọc chỉ giữ lại các bản ghi thuộc miền nhãn hợp lệ `{'ham', 'spam'}` và loại bỏ dòng trùng lặp sau khi phát hiện bản ghi nhiễu (`{"mode":"full"`) ở cuối tệp `email.csv`.
* **Kiểm soát chống rò rỉ dữ liệu (Data Leakage):** Ràng buộc thứ tự thực thi bắt buộc chia tập dữ liệu (`train_test_split` kèm tham số `stratify`) trước khi thực hiện EDA chi tiết và trước khi gọi `fit_transform` trên `TfidfVectorizer`.
* **Tinh chỉnh trực quan hóa:** Điều chỉnh giới hạn trục tọa độ trên biểu đồ hộp (Boxplot) để quan sát rõ sự phân hóa khoảng tứ phân vị giữa hai nhóm `ham` và `spam` thay vì bị kéo giãn bởi các email ngoại lai quá dài.

## 7. Validation Method (Phương pháp kiểm chứng)
* **Kiểm chứng dữ liệu (Data Audit):** Kiểm tra kích thước bảng (`shape`), giá trị khuyết thiếu (`isnull`) và đối chiếu tỷ lệ phân bố nhãn trước và sau khi chia tách để đảm bảo không phát sinh giá trị `NaN` và giữ nguyên tỷ lệ mất cân bằng lớp (~87% `ham` / ~13% `spam`).
* **Kiểm chứng mô hình (Model Validation):** Đánh giá hiệu năng trên tập Test độc lập thông qua Ma trận nhầm lẫn (`Confusion Matrix`) cùng các chỉ số `Precision`, `Recall`, và `F1-score` thay vì chỉ dựa vào `Accuracy`.
* **Kiểm thử thực tế (Inference Test):** Trực tiếp nhập thử nghiệm các email quảng cáo/lừa đảo và email trao đổi công việc tự soạn (chưa từng xuất hiện trong tập dữ liệu) để kiểm tra độ chính xác và độ tin cậy dự đoán của mô hình.