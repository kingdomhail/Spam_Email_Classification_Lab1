import joblib
import numpy as np

# 1. Nạp bộ trích xuất đặc trưng và mô hình tốt nhất (Linear SVM)
vectorizer = joblib.load("models/tfidf_vectorizer.pkl")
model = joblib.load("models/best_spam_model.pkl")

# 2. Xem từ điển và số lượng đặc trưng
feature_names = vectorizer.get_feature_names_out()
print(f"Tổng số đặc trưng TF-IDF: {len(feature_names)}")

# 3. Xem thông số đặc trưng của Linear SVM
print(f"Hệ số chặn (intercept_ / b): {model.intercept_[0]:.4f}")
print(f"Số lượng Support Vectors (ham, spam): {model.n_support_}")
print(f"Kích thước ma trận trọng số coef_: {model.coef_.shape}")

# Lưu ý: với SVC(kernel='linear'), coef_ là ma trận thưa (sparse matrix)
weights = model.coef_.toarray().ravel()

# 4. Top 10 từ kéo dự đoán về phía SPAM (trọng số dương lớn nhất)
top_spam_idx = np.argsort(weights)[-10:][::-1]
print("\n=== Top 10 từ/cụm từ dấu hiệu SPAM mạnh nhất ===")
for idx in top_spam_idx:
  print(f"{feature_names[idx]:20s}: +{weights[idx]:.4f}")

# 5. Top 10 từ kéo dự đoán về phía HAM (trọng số âm lớn nhất)
top_ham_idx = np.argsort(weights)[:10]
print("\n=== Top 10 từ/cụm từ dấu hiệu HAM mạnh nhất ===")
for idx in top_ham_idx:
  print(f"{feature_names[idx]:20s}: {weights[idx]:.4f}")