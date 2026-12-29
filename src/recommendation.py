
import pandas as pd
import numpy as np
import joblib

# LOAD PRODUCT DATA AND SIMILARITY MATRI

products = pd.read_csv(
    "data/processed/products_with_groups.csv"
)

similarity_matrix = joblib.load(
    "data/processed/similarity_matrix.pkl"
)

columns_to_clean = [
    "Title",
    "Handle",
    "Store",
    "Product Group"
]

for column in columns_to_clean:
    products[column] = (
        products[column].fillna("").astype(str).str.strip()
    )

if len(products) != similarity_matrix.shape[0]:
    raise ValueError(
        "Product data and similarity matrix do not match."
    )

print("Products loaded:", len(products))
print("Similarity matrix:", similarity_matrix.shape)

# CATEGORY COMPATIBILITY MAPPIN

CATEGORY_COMPATIBILITY = {

    "Clothing - Dresses": [
        "Clothing - Dresses",
        "Clothing - Skirts",
        "Clothing - Tops",
        "Clothing - Activewear"
    ],

    "Clothing - Skirts": [
        "Clothing - Skirts",
        "Clothing - Dresses",
        "Clothing - Tops",
        "Clothing - Pants"
    ],

    "Clothing - Tops": [
        "Clothing - Tops",
        "Clothing - Dresses",
        "Clothing - Skirts",
        "Clothing - T-Shirts",
        "Clothing - Shirts"
    ],

    "Clothing - Pants": [
        "Clothing - Pants",
        "Clothing - Shorts",
        "Clothing - T-Shirts",
        "Clothing - Shirts",
        "Clothing - Sweatshirts"
    ],

    "Clothing - Activewear": [
        "Clothing - Activewear",
        "Clothing - Pants",
        "Clothing - Shorts",
        "Clothing - T-Shirts"
    ],

    "Clothing - Sweatshirts": [
        "Clothing - Sweatshirts",
        "Clothing - T-Shirts",
        "Clothing - Jackets",
        "Clothing - Pants"
    ],

    "Clothing - T-Shirts": [
        "Clothing - T-Shirts",
        "Clothing - Shirts",
        "Clothing - Sweatshirts",
        "Clothing - Pants",
        "Clothing - Shorts"
    ],

    "Clothing - Shirts": [
        "Clothing - Shirts",
        "Clothing - T-Shirts",
        "Clothing - Tops",
        "Clothing - Pants"
    ],

    "Clothing - Shorts": [
        "Clothing - Shorts",
        "Clothing - Pants",
        "Clothing - T-Shirts"
    ],

    "Clothing - Jackets": [
        "Clothing - Jackets",
        "Clothing - Sweatshirts",
        "Clothing - Pants"
    ],

    "Clothing - Caps": ["Clothing - Caps"],
    "Clothing - Other": ["Clothing - Other"],

    "Jewellery - Rings": ["Jewellery - Rings"],
    "Jewellery - Earrings": ["Jewellery - Earrings"],
    "Jewellery - Pendant": ["Jewellery - Pendant"],
    "Jewellery - Bangles": ["Jewellery - Bangles"],
    "Jewellery - Chains": ["Jewellery - Chains"],
    "Jewellery - Tika": ["Jewellery - Tika"],
    "Jewellery - Other": ["Jewellery - Other"],

    "Motorcycle - Exhaust": ["Motorcycle - Exhaust"],
    "Motorcycle - Filters": ["Motorcycle - Filters"],
    "Motorcycle - Body and Screens": [
        "Motorcycle - Body and Screens"
    ],
    "Motorcycle - Covers and Shelter": [
        "Motorcycle - Covers and Shelter"
    ],
    "Motorcycle - Brakes and Levers": [
        "Motorcycle - Brakes and Levers"
    ],
    "Motorcycle - Wheels and Tyres": [
        "Motorcycle - Wheels and Tyres"
    ],
    "Motorcycle - Other": ["Motorcycle - Other"],

    "Other": ["Other"],
    "Accessories - Bags": ["Accessories - Bags"]
}

# DIVERSITY SELECTION FUNCTIO

def select_diverse_products(
    candidate_indices,
    scores,
    top_n
):

    # Group candidates by Product Group
    group_candidates = {}

    for index in candidate_indices:

        group_name = products.iloc[index]["Product Group"]

        if group_name not in group_candidates:
            group_candidates[group_name] = []

        group_candidates[group_name].append(index)

    # Every group is already in descending similarity order
    # because candidate_indices came from sorted similarity scores.

    # Start with the group having the highest scoring product
    ordered_groups = sorted(
        group_candidates.keys(),
        key=lambda group: scores[group_candidates[group][0]],
        reverse=True
    )

    selected_indices = []

    # Round-robin selection across groups
    while len(selected_indices) < top_n:

        added_product = False

        for group_name in ordered_groups:

            if len(selected_indices) >= top_n:
                break

            if group_candidates[group_name]:

                selected_indices.append(
                    group_candidates[group_name].pop(0)
                )

                added_product = True

        if not added_product:
            break

    return selected_indices

# RECOMMENDATION FUNCTION

def recommend_products(
    product_title,
    top_n=5,
    store=None,
    handle=None,
    same_store=False
):

    # Find selected product
    matching = products[
        products["Title"].str.contains(
            product_title,
            case=False,
            na=False,
            regex=False
        )
    ]

    if store is not None:
        matching = matching[
            matching["Store"].str.lower() == store.lower()
        ]

    if handle is not None:
        matching = matching[
            matching["Handle"].str.lower() == handle.lower()
        ]

    if matching.empty:
        print("\nProduct not found!")
        return None

    if len(matching) > 1:
        print("\nMultiple products found.")
        print("Specify exact store or handle.")

        print(
            matching[
                ["Store", "Handle", "Title"]
            ].to_string(index=False)
        )

        return None

    # Selected product details
    product_index = matching.index[0]
    selected_product = products.loc[product_index]

    selected_store = selected_product["Store"]
    selected_title = " ".join(
        selected_product["Title"].lower().split()
    )
    selected_group = selected_product["Product Group"]

    print("\n========== SELECTED PRODUCT ==========")
    print("Store:", selected_store)
    print("Handle:", selected_product["Handle"])
    print("Title:", selected_product["Title"])
    print("Product Group:", selected_group)

    # Compatible groups
    compatible_groups = CATEGORY_COMPATIBILITY.get(
        selected_group,
        [selected_group]
    )

    print("\nCompatible Product Groups:")
    print(compatible_groups)

    # Similarity scores
    scores = similarity_matrix[product_index]

    similar_indices = np.argsort(scores)[::-1]

    filtered_indices = []

    for i in similar_indices:

        if i == product_index:
            continue

        candidate = products.iloc[i]

        candidate_title = " ".join(
            candidate["Title"].lower().split()
        )

        # Exclude same-title listings
        if candidate_title == selected_title:
            continue

        # Category filtering
        if candidate["Product Group"] not in compatible_groups:
            continue

        # Same-store filtering
        if same_store and candidate["Store"] != selected_store:
            continue

        filtered_indices.append(i)

    if not filtered_indices:
        print("\nNo compatible recommendations found!")
        return None

    # CANDIDATE ANALYSIS BY STORE

    candidate_results = products.iloc[filtered_indices][
        ["Store", "Handle", "Title", "Product Group"]
    ].copy()

    candidate_results["Similarity Score"] = [
        round(float(scores[i]), 4)
        for i in filtered_indices
    ]

    print("\n========== TOP 3 PRODUCTS FROM EACH STORE ==========")

    for store_name, group in candidate_results.groupby("Store"):

        print(f"\nStore: {store_name}")

        print(
            group.nlargest(3, "Similarity Score")[
                [
                    "Handle",
                    "Title",
                    "Product Group",
                    "Similarity Score"
                ]
            ].to_string(index=False)
        )

    # DIVERSITY SELECTION

    top_indices = select_diverse_products(
        candidate_indices=filtered_indices,
        scores=scores,
        top_n=top_n
    )

    recommendations = products.iloc[top_indices][
        [
            "Store",
            "Handle",
            "Title",
            "Vendor",
            "Product Group"
        ]
    ].copy()

    recommendations["Similarity Score"] = [
        round(float(scores[i]), 4)
        for i in top_indices
    ]

    # RECOMMENDATION ANALYSIS

    print("\n========== CROSS-STORE ANALYSIS ==========")

    print("\nAvailable products by Store:")
    print(products["Store"].value_counts().to_string())

    print("\nRecommendations by Store:")
    print(recommendations["Store"].value_counts().to_string())

    print("\nRecommendations by Product Group:")
    print(
        recommendations["Product Group"]
        .value_counts()
        .to_string()
    )

    return recommendations.reset_index(drop=True)

# TEST RECOMMENDATIO

result = recommend_products(
    product_title="Emersyn Black Pleated Midi Dress",
    top_n=20,
    store="Store",
    handle="emersyn-black-pleated-midi-dress",
    same_store=False
)

# DISPLAY RECOMMENDATION

print("\n========== DIVERSE RECOMMENDATIONS ==========")

if result is not None:
    print(result.to_string(index=False))
