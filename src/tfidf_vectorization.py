import pandas as pd
import joblib

from sklearn.feature_extraction.text import TfidfVectorizer

# Load product features
products = pd.read_csv(
    "data/processed/product_features.csv"
)

print("Products loaded:", products.shape)

# Handle missing values
products["Features"] = (
    products["Features"].fillna("")
)

# Create TF-IDF model
tfidf = TfidfVectorizer(
    stop_words="english",
    max_features=10000,
    ngram_range=(1, 2)
)

# Convert text into numerical vectors
tfidf_matrix = tfidf.fit_transform(
    products["Features"]
)

print("\n========== TF-IDF COMPLETE ==========")

print("Matrix shape:", tfidf_matrix.shape)

print("Total products:", tfidf_matrix.shape[0])

print("Total features:", tfidf_matrix.shape[1])

# Save TF-IDF model and matrix
joblib.dump(
    tfidf,
    "data/processed/tfidf_vectorizer.pkl"
)

joblib.dump(
    tfidf_matrix,
    "data/processed/tfidf_matrix.pkl"
)

# Save product ordering for later mapping
products.to_csv(
    "data/processed/product_features.csv",
    index=False
)

print("\nTF-IDF model saved successfully!")