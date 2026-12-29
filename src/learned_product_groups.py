import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

training_file = "data/processed/products_with_groups.csv" 
input_file = "data/processed/product_features.csv"
output_file = "data/processed/products_predicted.csv"


def make_text(df):
    columns = ["Store", "Title", "Type", "Tags", "Product Category"]
    return df.reindex(columns=columns).fillna("").astype(str).agg(" ".join, axis=1)


training = pd.read_csv(training_file)
training = training[training["Product Group"] != "Other"]

model = make_pipeline(
    TfidfVectorizer(ngram_range=(1, 2)),
    LogisticRegression(max_iter=1000, C=10),
)
model.fit(make_text(training), training["Product Group"])

products = pd.read_csv(input_file)
text = make_text(products)
products["Product Group"] = model.predict(text)
products["Confidence"] = model.predict_proba(text).max(axis=1).round(2)

products.to_csv(output_file, index=False)
print(products.groupby("Store")["Product Group"].value_counts().to_string())
print("\nSaved:", output_file)