
import pandas as pd
from pathlib import Path

# Project paths
RAW_PATH = Path("data/raw")
PROCESSED_PATH = Path("data/processed")

# Create processed folder if it doesn't exist
PROCESSED_PATH.mkdir(parents=True, exist_ok=True)

# Store CSV files
files = {
    "Store": "store.csv",
    "Sweet Pants": "sweet_pants.csv",
    "Hand Bangles": "hand_bangles.csv",
    "Motorcycle Performance": "motorcycle_performance.csv"
}

dataframes = []

# Load datasets
for store_name, filename in files.items():

    file_path = RAW_PATH / filename

    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    try:
        df = pd.read_csv(file_path, low_memory=False)

    except UnicodeDecodeError:
        df = pd.read_csv(
            file_path,
            encoding="latin1",
            low_memory=False
        )

    df["Store"] = store_name

    dataframes.append(df)

    print(f"{store_name}: {len(df)} rows loaded")

# Merge datasets
all_products = pd.concat(
    dataframes,
    ignore_index=True,
    sort=False
)

# Save dataset
output_path = PROCESSED_PATH / "all_products.csv"

all_products.to_csv(
    output_path,
    index=False
)

print("\nMERGE COMPLETE")
print("Total rows:", len(all_products))
print("Total columns:", len(all_products.columns))
print("Saved at:", output_path)

print("\nDATA ANALYSIS")

print("\n1. Dataset Shape:")
print(all_products.shape)

print("\n2. All Column Names:")
print(all_products.columns.tolist())

print("\n3. Missing Values:")
print(all_products.isnull().sum().to_string())

print("\n4. Data Types:")
print(all_products.dtypes.to_string())

print("\n5. Duplicate Rows:")
print(all_products.duplicated().sum())

print("\nMISSING VALUES BY STORE")

for store_name, df in all_products.groupby("Store"):

    print(f"\nStore: {store_name}")

    missing = df.isnull().sum()

    missing = missing[missing > 0]

    print(missing.sort_values(ascending=False).to_string())