from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import SVC

# Khởi tạo các mô hình CHƯA gọi .fit()
vectorizer = TfidfVectorizer(
    stop_words="english", ngram_range=(1, 2), max_features=3000
)
svm_model = SVC(kernel="linear", probability=True, random_state=42)
lr_model = LogisticRegression(max_iter=1000, random_state=42)
nb_model = MultinomialNB()

# Xem toàn bộ siêu tham số cấu hình trước khi train
print("=== Siêu tham số TfidfVectorizer ===")
print(vectorizer.get_params())

print("\n=== Siêu tham số Linear SVM ===")
print(svm_model.get_params())

print("\n=== Siêu tham số Logistic Regression ===")
print(lr_model.get_params())

print("\n=== Siêu tham số Multinomial Naive Bayes ===")
print(nb_model.get_params())

# Kiểm chứng: Các thuộc tính học được (có dấu _ ở cuối) CHƯA tồn tại
print(
    "\nLinear SVM đã có coef_ chưa?:",
    hasattr(svm_model, "coef_"),
)  # Kết quả: False
print(
    "Linear SVM đã có intercept_ chưa?:",
    hasattr(svm_model, "intercept_"),
)  # Kết quả: False
print(
    "TfidfVectorizer đã có idf_ chưa?:",
    hasattr(vectorizer, "idf_"),
)  # Kết quả: False