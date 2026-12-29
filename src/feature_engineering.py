
import pandas as pd
import re
import html

# Load unique products
products = pd.read_csv(
    "data/processed/products.csv",
    low_memory=False
)

print("Original products:", products.shape)


# Clean HTML and text
def clean_text(text):

    if pd.isna(text):
        return ""

    text = html.unescape(str(text))

    # Remove HTML tags
    text = re.sub(r"<[^>]+>", " ", text)

    # Remove extra spaces
    text = re.sub(r"\s+", " ", text)

    return text.strip().lower()


# Select useful text columns
text_columns = [
    "Title",
    "Body (HTML)",
    "Vendor",
    "Product Category",
    "Type",
    "Tags"
]

# Clean selected columns
for column in text_columns:

    products[column] = products[column].apply(clean_text)


# Combine product information
products["Features"] = (
    products["Title"] + " " +
    products["Body (HTML)"] + " " +
    products["Vendor"] + " " +
    products["Product Category"] + " " +
    products["Type"] + " " +
    products["Tags"]
)

# Save processed features
products.to_csv(
    "data/processed/product_features.csv",
    index=False
)


print("\n========== FEATURE ENGINEERING COMPLETE ==========")

print("Total products:", len(products))

print("\nSample product features:")

print(
    products[["Title", "Features"]]
    .head(5)
    .to_string(index=False)
)

print("\nSaved: data/processed/product_features.csv")