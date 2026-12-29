import re

import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

COLOURS = ["black", "white", "red", "blue", "green", "gold", "silver",
           "orange", "purple", "pink", "yellow", "grey", "brown", "titanium"]


@st.cache_data
def load_products():
    df = pd.read_csv("data/processed/cleaned_products.csv", low_memory=False)
    df["Variant Price"] = pd.to_numeric(df["Variant Price"], errors="coerce")

    # colour = option value whose option name contains "colour" or "color"
    df["Colour"] = ""
    for n in (1, 2, 3):
        name, value = f"Option{n} Name", f"Option{n} Value"
        if name not in df.columns:
            continue
        names = df.groupby(["Store", "Handle"])[name].transform("first")
        is_colour = names.astype(str).str.contains("colou?r", case=False)
        df.loc[is_colour, "Colour"] += " " + df.loc[is_colour, value].fillna("").astype(str)

    options = [c for c in ["Option1 Value", "Option2 Value", "Option3 Value"] if c in df.columns]
    df["Options"] = df[options].fillna("").astype(str).agg(" ".join, axis=1)

    products = df.groupby(["Store", "Handle"], as_index=False).agg(
        Title=("Title", "first"),
        Vendor=("Vendor", "first"),
        Type=("Type", "first"),
        Tags=("Tags", "first"),
        Body=("Body (HTML)", "first"),
        Image=("Image Src", "first"),
        Price=("Variant Price", "min"),
        Colour=("Colour", " ".join),
        Options=("Options", " ".join),
    )

    cols = ["Title", "Title", "Vendor", "Type", "Tags", "Body"]
    text = products[cols].fillna("").astype(str).agg(" ".join, axis=1)
    products["Text"] = text.str.replace(r"<[^>]+>", " ", regex=True).str.lower()
    products["Search"] = products["Text"] + " " + products["Options"].str.lower()
    return products


@st.cache_resource
def build_matrix(text):
    return TfidfVectorizer(stop_words="english", max_features=10000).fit_transform(text)


def has_word(column, word):
    return column.str.contains(rf"\b{re.escape(word)}s?\b", case=False, regex=True, na=False)


def show(items, key):
    if items.empty:
        st.info("No products found. Try fewer words or remove a filter.")
        return
    columns = st.columns(4)
    for position, (i, item) in enumerate(items.iterrows()):
        with columns[position % 4]:
            if pd.notna(item["Image"]):
                st.image(item["Image"], use_container_width=True)
            st.write(item["Title"])
            price = f"{item['Price']:,.2f}" if pd.notna(item["Price"]) else "not listed"
            st.caption(f"{item['Vendor']}, price {price}")
            st.button("View product", key=f"{key}-{i}",
                      on_click=st.session_state.update, kwargs={"selected": i})


st.set_page_config(page_title="Product search", layout="wide")
st.title("Product search")

products = load_products()
matrix = build_matrix(products["Text"])

# filters
store = st.sidebar.selectbox("Store", ["All"] + sorted(products["Store"].unique()))
pool = products if store == "All" else products[products["Store"] == store]
brands = st.sidebar.multiselect("Brand", sorted(pool["Vendor"].dropna().unique()))
colour = st.sidebar.selectbox("Colour", ["Any"] + COLOURS)
top_price = st.sidebar.number_input("Maximum price (0 means no limit)", min_value=0.0)

query = st.text_input("Search by product, brand or colour", placeholder="red lever")

# selected product and similar products
selected = st.session_state.get("selected")
if selected is not None:
    item = products.loc[selected]
    st.button("Close product", on_click=st.session_state.pop, args=("selected",))
    left, right = st.columns([1, 2])
    if pd.notna(item["Image"]):
        left.image(item["Image"], use_container_width=True)
    right.subheader(item["Title"])
    right.write(f"Brand: {item['Vendor']}")
    if pd.notna(item["Price"]):
        right.write(f"Price from {item['Price']:,.2f}")

    st.subheader("Similar products")
    scores = pd.Series(linear_kernel(matrix[selected], matrix).ravel()).drop(selected)
    top = scores[scores > 0.1].nlargest(4)
    show(products.loc[top.index], "similar")
    st.divider()

# search, filter, rank
result = pool.copy()
if brands:
    result = result[result["Vendor"].isin(brands)]
if colour != "Any":
    result = result[has_word(result["Colour"], colour) | has_word(result["Title"], colour)]
if top_price > 0:
    result = result[result["Price"] <= top_price]

result["Rank"] = 0
for word in query.lower().split():
    result = result[has_word(result["Search"], word)].copy()
    result["Rank"] += has_word(result["Title"], word).astype(int)

st.subheader(f"Results ({len(result)})")
show(result.sort_values("Rank", ascending=False, kind="stable").head(20), "result")