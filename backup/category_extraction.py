import pandas as pd
import re    # To find pattern in text

# LOAD CLEANED PRODUCT DATA

input_file = "data/processed/product_features.csv"

products = pd.read_csv(input_file)

print("Products loaded:", len(products))


# CATEGORY EXTRACTION FUNCTION

def extract_product_group(row):

    store = str(row.get("Store", "")).lower()

    title = str(row.get("Title", "")).lower()
    product_type = str(row.get("Type", "")).lower()
    tags = str(row.get("Tags", "")).lower()
    category = str(row.get("Product Category", "")).lower()

    text = " ".join([title, product_type, tags])

# STORE CATEGORY

    if "apparel & accessories > clothing > dresses" in category:
        return "Clothing - Dresses"

    if "apparel & accessories > clothing > skirts" in category:
        return "Clothing - Skirts"

    if "apparel & accessories > clothing > activewear" in category:
        return "Clothing - Activewear"

    if "apparel & accessories > clothing > swimwear" in category:
        return "Clothing - Swimwear"

    if "apparel & accessories > clothing > clothing tops" in category:
        return "Clothing - Tops"

    if "apparel & accessories > clothing > pants" in category:
        return "Clothing - Pants"

    if "luggage & bags" in category:
        return "Accessories - Bags"
    
    # HAND BANGLES

    if "hand bangles" in store:

        if re.search(r"\bbangles?\b", text):
            return "Jewellery - Bangles"

        if re.search(r"\bpendants?\b|\bmangalsutra\b|\bkanthi\b", text):
            return "Jewellery - Pendant"

        if re.search(r"\brings?\b", text):
            return "Jewellery - Rings"

        if re.search(r"\bchains?\b", text):
            return "Jewellery - Chains"

        if re.search(r"\btika\b|\btikka\b|\btiki\b", text):
            return "Jewellery - Tika"
        
        if re.search(r"\bearrings?\b", text):
            return "Jewellery - Earrings"
        
        return "Jewellery - Other"

   
    # MOTORCYCLE PERFORMANCE

    if "motorcycle performance" in store:

        if re.search(r"\bexhaust\b|\bsilencer\b|\bdecat\b|\bheader pipe\b", text):
            return "Motorcycle - Exhaust"

        if re.search(r"\bbrake\b|\blever\b", text):
            return "Motorcycle - Brakes and Levers"

        if re.search(r"\bfilter\b", text):
            return "Motorcycle - Filters"

        if re.search(r"\bshelter\b|\bgarage\b|\bcover\b", text):
            return "Motorcycle - Covers and Shelter"

        if re.search(r"\bscreen\b|\bfairing\b", text):
            return "Motorcycle - Body and Screens"

        if re.search(r"\btyre\b|\btire\b|\bwheel\b", text):
            return "Motorcycle - Wheels and Tyres"

        return "Motorcycle - Other"

    # SWEET PANTS  

    if "sweet pants" in store:

        if re.search(r"\bcap\b|\bcasquette\b", text):
            return "Clothing - Caps"

        if re.search(r"\bhood\b|\bhoodie\b|\bsweat\b|\bsweatshirt\b", text):
            return "Clothing - Sweatshirts"

        if re.search(r"\bpants?\b|\bpantalon\b|\btrousers?\b", text):
            return "Clothing - Pants"

        if re.search(r"\bshorts?\b", text):
            return "Clothing - Shorts"

        if re.search(r"\btee\b|\bt-shirt\b|\btshirt\b", text):
            return "Clothing - T-Shirts"

        if re.search(r"\bshirt\b|\bchemise\b", text):
            return "Clothing - Shirts"

        if re.search(r"\bjacket\b|\bcoat\b|\bblouson\b", text):
            return "Clothing - Jackets"

        return "Clothing - Other"
    
    return "Other"    

# CREATE PRODUCT GROUP COLUM

products["Product Group"] = products.apply(
    extract_product_group,
    axis=1
)

# CATEGORY ANALYSIS

print("\nCATEGORY EXTRACTION COMPLETE")

for store_name, group in products.groupby("Store"):

    print(f"\nStore: {store_name}")
    print("Total Products:", len(group))

    print("\nProduct Groups:")

    print(
        group["Product Group"]
        .value_counts()
        .to_string()
    )

# SAVE NEW DATABASE

output_file = "data/processed/products_with_groups.csv"

products.to_csv(output_file, index=False)

print("\nSaved successfully:", output_file)

print("\nFinal Shape:", products.shape)
