import streamlit as st
import pickle
import numpy as np
import pandas as pd

# ── Load pkl files ───────────────────────────────────────────
# These were generated and downloaded from Google Colab
# amazon_products.pkl   → cleaned dataframe with all product info
# amazon_similarity.pkl → precomputed cosine similarity matrix

df                = pickle.load(open('amazon_products.pkl',   'rb'))
similarity_matrix = pickle.load(open('amazon_similarity.pkl', 'rb'))

# ── Category list for dropdown ───────────────────────────────
categories = ["All"] + sorted([c for c in df['sub_category'].unique() if c])


# ── Core Recommendation Function ────────────────────────────
def recommend(query, category_filter, max_price, min_rating, sort_by, top_n):
    """
    How it works:
      Step 1 → Search for query in product names and sub-categories
      Step 2 → Use similarity matrix to find similar products
      Step 3 → Apply hybrid score (50% similarity + 50% popularity)
      Step 4 → Apply user filters (price, rating, category)
      Step 5 → Sort and return top N results
    """

    if not query.strip():
        return pd.DataFrame()

    # Step 1: Find matching products by name first
    matches = df[df['product_name'].str.contains(query, case=False, na=False)]

    # If no name match, try sub-category
    if matches.empty:
        matches = df[df['sub_category'].str.contains(query, case=False, na=False)]

    # If still nothing found
    if matches.empty:
        return pd.DataFrame()

    # Step 2: Use first matched product as reference
    # Get its similarity scores against ALL other products
    idx    = matches.index[0]
    scores = list(enumerate(similarity_matrix[idx]))
    scores = sorted(scores, key=lambda x: x[1], reverse=True)

    # Step 3: Build result dataframe from top similar products
    # Skip index 0 (that's the product itself)
    # Only keep products with similarity > 0.05
    similar_indices   = [i for i, s in scores[1:150] if s > 0.05]
    similarity_scores = [s for i, s in scores[1:150] if s > 0.05]

    if not similar_indices:
        return pd.DataFrame()

    result                     = df.iloc[similar_indices].copy()
    result['similarity_score'] = similarity_scores

    # Step 4: Hybrid score
    # FIXED: 50% text similarity + 50% popularity
    # Why 50/50? Dataset is small so products in same category
    # have very similar text → popularity breaks the tie fairly
    result['final_score'] = (
        0.5 * result['similarity_score'] +
        0.5 * result['pop_norm']
    )

    # Step 5: Apply filters
    if category_filter != "All":
        result = result[result['sub_category'] == category_filter]
    if max_price > 0:
        result = result[result['price'] <= max_price]
    if min_rating > 0:
        result = result[result['rating'] >= min_rating]

    if result.empty:
        return pd.DataFrame()

    # Step 6: Sort
    sort_map = {
        'Relevance'        : (['final_score'],                 [False]),
        'Rating (High)'    : (['rating',       'final_score'], [False, False]),
        'Price (Low→High)' : (['price',        'final_score'], [True,  False]),
        'Price (High→Low)' : (['price',        'final_score'], [False, False]),
        'Discount %'       : (['discount_pct', 'final_score'], [False, False]),
    }
    cols, asc = sort_map.get(sort_by, (['final_score'], [False]))
    return result.sort_values(cols, ascending=asc).head(top_n)


# ── Streamlit Page Config ────────────────────────────────────
st.set_page_config(
    page_title="Amazon Product Recommender",
    page_icon="🛒",
    layout="wide"
)


# ── Header ───────────────────────────────────────────────────
st.title("🛒 Amazon Product Recommender")
st.caption("Content-based filtering · TF-IDF + Cosine Similarity · Popularity boosting")
st.divider()


# ── Search Bar ───────────────────────────────────────────────
col1, col2 = st.columns([4, 1])
with col1:
    query = st.text_input(
        "🔍 Search Product",
        placeholder="e.g. boAt earphones, Samsung TV, Redmi phone, mixer grinder..."
    )
with col2:
    st.write("")
    st.write("")
    search = st.button("🔍 Search", use_container_width=True)


# ── Filters ──────────────────────────────────────────────────
st.markdown("#### Filters")
c1, c2, c3, c4, c5 = st.columns(5)

with c1:
    category_filter = st.selectbox(
        "📂 Category",
        categories
    )
with c2:
    sort_by = st.selectbox(
        "↕️ Sort By",
        ["Relevance", "Rating (High)", "Price (Low→High)", "Price (High→Low)", "Discount %"]
    )
with c3:
    max_price = st.slider(
        "💰 Max Price (₹)",
        min_value=0,
        max_value=80000,
        value=0,
        step=500,
        help="Set to 0 for no price limit"
    )
with c4:
    min_rating = st.slider(
        "⭐ Min Rating",
        min_value=0.0,
        max_value=5.0,
        value=0.0,
        step=0.5,
        help="Set to 0 for no rating filter"
    )
with c5:
    top_n = st.slider(
        "📋 No. of Results",
        min_value=1,
        max_value=10,
        value=5,
        step=1
    )

st.divider()


# ── Results ──────────────────────────────────────────────────
if search or query:
    results = recommend(query, category_filter, max_price, min_rating, sort_by, top_n)

    if not query.strip():
        st.warning("⚠️ Please enter a product name to search.")

    elif results.empty:
        st.error("❌ No products found. Try a different search term or relax your filters.")
        st.info("💡 Tip: Try brand names like boAt, Samsung, MI, Redmi, OnePlus")

    else:
        st.success(f"✅ Showing {len(results)} result(s) for **'{query}'**")
        st.write("")

        for rank, (_, row) in enumerate(results.iterrows(), 1):
            with st.container():

                # Product name + price
                left, right = st.columns([3, 1])
                with left:
                    medal = "🥇" if rank == 1 else f"#{rank}"
                    st.markdown(f"### {medal} {row['product_name']}")
                    st.caption(f"📂 {row['main_category']}  →  {row['sub_category']}  →  {row['leaf_category']}")
                with right:
                    st.metric(
                        label="Discounted Price",
                        value=f"₹{int(row['price']):,}",
                        delta=f"-{int(row['discount_pct'])}% off" if pd.notna(row['discount_pct']) else None
                    )

                # Stats row
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("⭐ Rating",       f"{row['rating']} / 5.0")
                m2.metric("💬 Reviews",      f"{int(row['rating_count']):,}")
                m3.metric("💰 Actual Price",  f"₹{int(row['actual_price']):,}" if pd.notna(row['actual_price']) else "N/A")
                m4.metric("📊 Match Score",   f"{row['final_score']:.2f}")

                st.divider()


# ── Footer ───────────────────────────────────────────────────
st.markdown(
    """
    <div style='text-align:center; color:gray; font-size:13px;'>
    Built with Streamlit · TF-IDF + Cosine Similarity · Amazon India Dataset
    </div>
    """,
    unsafe_allow_html=True
)