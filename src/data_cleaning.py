
import pandas as pd

# Load merged dataset
all_products = pd.read_csv(
    "data/processed/all_products.csv",
    low_memory=False
)

print("Original shape:", all_products.shape)

# Remove completely empty columns
all_products = all_products.dropna(
    axis=1,
    how="all"
)

# Remove rows without Handle
all_products = all_products.dropna(
    subset=["Handle"]
)

# Fill missing product information

product_columns = [
    "Title",
    "Body (HTML)",
    "Vendor",
    "Product Category",
    "Type",
    "Tags",
    "Published"
]

for column in product_columns:

    all_products[column] = (
        all_products.groupby(
            ["Store", "Handle"]
        )[column]
        .transform("first")
    )

# Remove rows without Title
all_products = all_products.dropna(
    subset=["Title"]
)

# Reset index
all_products = all_products.reset_index(drop=True)

# Save cleaned dataset
all_products.to_csv(
    "data/processed/cleaned_products.csv",
    index=False
)

print("\nCLEANING COMPLETE")
print("Final shape:", all_products.shape)
print("Missing Titles:", all_products["Title"].isna().sum())
print("Saved: data/processed/cleaned_products.csv")

print("\nPRODUCT ANALYSIS")

product_counts = (
    all_products.groupby(["Store", "Handle"])
    .size()
)

print("Total rows:", len(all_products))
print("Unique products:", len(product_counts))

print(
    "Products with multiple rows:",
    (product_counts > 1).sum()
)

print("\nTop 10 products with most rows:")

print(
    product_counts.sort_values(
        ascending=False
    ).head(10)
)

print("\nVARIANT INSPECTION")

sample = all_products[
    (all_products["Store"] == "Motorcycle Performance") &
    (all_products["Handle"] ==
     "puig-gen-4-0-short-fixed-adjustable-levers")
]

columns_to_check = [
    "Title",
    "Option1 Name",
    "Option1 Value",
    "Option2 Name",
    "Option2 Value",
    "Option3 Name",
    "Option3 Value",
    "Variant SKU",
    "Variant Price"
]

print("\nFirst 20 variant records:")

print(
    sample[columns_to_check]
    .head(10)
    .to_string(index=False)
)

print("\nUnique values in each column:")

for column in columns_to_check:

    print(
        column,
        "=>",
        sample[column].nunique()
    )

print("\nCREATING PRODUCTS DATASET")

# Product-level columns
product_columns = [
    "Store",
    "Handle",
    "Title",
    "Body (HTML)",
    "Vendor",
    "Product Category",
    "Type",
    "Tags",
    "Published",
    "Image Src"
]

# One row per product
products = (
    all_products[product_columns]
    .drop_duplicates(subset=["Store", "Handle"])
    .reset_index(drop=True)
)

# Every product first available image
products["Image Src"] = (
    all_products.groupby(["Store", "Handle"], sort=False)["Image Src"]
    .first()
    .values
)

# Save products
products.to_csv(
    "data/processed/products.csv",
    index=False
)

print("\nCREATING VARIANTS DATASET")

# Variant-level columns
variant_columns = [
    "Store",
    "Handle",
    "Option1 Name",
    "Option1 Value",
    "Option2 Name",
    "Option2 Value",
    "Option3 Name",
    "Option3 Value",
    "Variant SKU",
    "Variant Price"
]

# Keep only real variant rows where price is available
variants = all_products.dropna(subset=["Variant Price"])[variant_columns].copy()

# Save variants
variants.to_csv(
    "data/processed/variants.csv",
    index=False
)


print("\nDATASETS CREATED")

print("Products:", products.shape)
print("Variants:", variants.shape)

print("Products saved: data/processed/products.csv")
print("Variants saved: data/processed/variants.csv")

print("\nPRODUCT COLUMNS")

print(products.columns.tolist())

print("\nPRODUCT SAMPLE")

print(
    products[
        ["Store", "Title", "Vendor", "Product Category", "Type", "Tags"]
    ].head(10).to_string(index=False)
)