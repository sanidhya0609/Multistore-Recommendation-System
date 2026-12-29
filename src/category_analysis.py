
import pandas as pd

files = {
    "Store": "data/raw/store.csv",
    "Sweet Pants": "data/raw/sweet_pants.csv",
    "Hand Bangles": "data/raw/hand_bangles.csv",
    "Motorcycle Performance": "data/raw/motorcycle_performance.csv"
}

for store_name, file_path in files.items():

    df = pd.read_csv(file_path, low_memory=False)
    
    print("STORE:", store_name)

    columns_to_check = [
        "Title",
        "Product Category",
        "Type",
        "Tags",
        "Vendor",
        "Body (HTML)"
    ]

    for column in columns_to_check:

        if column not in df.columns:
            print(f"\n{column}: COLUMN NOT FOUND")
            continue

        values = df[column].dropna().astype(str)

        print(f"\n{column}")
        print("Non-empty rows:", len(values))
        print("Unique values:", values.nunique())

        print("Sample values:")
        for value in values.drop_duplicates().head(5):
            print("-", value[:250])