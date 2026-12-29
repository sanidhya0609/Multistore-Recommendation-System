import pandas as pd
import joblib

from sklearn.metrics.pairwise import cosine_similarity

# Load product data
products = pd.read_csv(
    "data/processed/product_features.csv"
)

# Load TF-IDF matrix
tfidf_matrix = joblib.load(
    "data/processed/tfidf_matrix.pkl"
)

# Calculate cosine similarity
similarity_matrix = cosine_similarity(
    tfidf_matrix
)

print("\n========== COSINE SIMILARITY COMPLETE ==========")

print("Similarity matrix shape:", similarity_matrix.shape)

print("Total products:", len(products))

# Save similarity matrix
joblib.dump(
    similarity_matrix,
    "data/processed/similarity_matrix.pkl"
)

print("\nSimilarity matrix saved successfully!")