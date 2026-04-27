"""
Retail Customer Intelligence Dashboard
Final Group Project — 84.51 / Kroger Dataset
Azure Cloud Data Science | Streamlit Web App

Requirements covered:
  1. ML Write-Up + CLV Prediction (Linear Regression, Random Forest, Gradient Boosting)
  2. Web Server Setup — Login / Register page
  3. Datastore — Azure Blob Storage (scdestorage) with SQLite fallback
  4. Sample Data Pull — HSHD_NUM #10, correct sort order
  5. Interactive search by HSHD_NUM + Data Upload
  6. Analytics Dashboard
  7. Basket Analysis (co-purchase + Random Forest)
  8. Churn Prediction (Random Forest / Gradient Boosting)
"""

import hashlib
import os
import sqlite3
from collections import Counter
from itertools import combinations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import seaborn as sns
import streamlit as st
from sklearn.ensemble import (GradientBoostingRegressor,
                               GradientBoostingClassifier,
                               RandomForestClassifier,
                               RandomForestRegressor)
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (accuracy_score, confusion_matrix,
                              mean_squared_error, r2_score)
from sklearn.model_selection import train_test_split

st.set_page_config(page_title="Retail Intelligence Dashboard",
                   page_icon="🛒", layout="wide",
                   initial_sidebar_state="expanded")

st.markdown("""
<style>
h1, h2, h3 { color: #00c6ff; }
div[data-testid="stMetric"] {
    background: linear-gradient(135deg, #1f4037, #99f2c8);
    padding: 15px; border-radius: 12px;
    color: black; font-weight: bold;
}
</style>
""", unsafe_allow_html=True)


# ── AUTH (Requirement 2) ──────────────────────────────────────────────────────
def _hash(pw):
    return hashlib.sha256(pw.encode()).hexdigest()

USERS = {
    "admin":   _hash("admin123"),
    "analyst": _hash("data123"),
    "guest":   _hash("guest"),
}

def login_ui():
    st.markdown("## 🔐 Login")
    with st.form("login_form"):
        email    = st.text_input("Email")
        username = st.text_input("Username")
        password = st.text_input("Password", type="password")
        col1, col2 = st.columns(2)
        login_btn = col1.form_submit_button("Login", use_container_width=True)
        guest_btn = col2.form_submit_button("Continue as Guest", use_container_width=True)
    if email and "@" not in email:
        st.warning("Enter a valid email address.")
    if guest_btn:
        st.session_state["auth"] = True
        st.session_state["user"] = "guest"
        st.rerun()
    if login_btn:
        if username in USERS and USERS[username] == _hash(password):
            st.session_state["auth"] = True
            st.session_state["user"] = username
            st.success(f"Welcome, {username}!")
            st.rerun()
        else:
            st.error("Invalid username or password.")

if "auth" not in st.session_state:
    st.session_state["auth"] = False
if not st.session_state["auth"]:
    login_ui()
    st.stop()


# ── DATA LOADING (Requirement 3 — Azure Blob Storage) ────────────────────────
_SAS  = "sv=2025-11-05&ss=bfqt&srt=co&sp=rwdlacupiytfx&se=2028-01-02T01:31:58Z&st=2026-04-27T16:16:58Z&spr=https&sig=SPu8wUTsKzVr4X7dx8hAOjkzVctjOmtlgL0pbxsf6cQ%3D"
_BASE = "https://scdestorage.blob.core.windows.net/retaildata"

BLOB_URLS = {
    "households":   f"{_BASE}/400_households.csv?{_SAS}",
    "products":     f"{_BASE}/400_products.csv?{_SAS}",
    "transactions": f"{_BASE}/400_transactions.csv?{_SAS}",
}

TABLE_COLS = {
    "households":   ["HSHD_NUM", "L", "AGE_RANGE", "INCOME_RANGE", "HOMEOWNER",
                     "HSHD_COMPOSITION", "HH_SIZE", "CHILDREN"],
    "products":     ["PRODUCT_NUM", "DEPARTMENT", "COMMODITY", "BRAND_TYPE",
                     "NATURAL_ORGANIC_FLAG"],
    "transactions": ["HSHD_NUM", "BASKET_NUM", "DATE", "PURCHASE_", "PRODUCT_NUM",
                     "SPEND", "UNITS", "STORE_R", "WEEK_NUM", "YEAR"],
}

SQLITE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "retail.db")
DATA_DIR    = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


def _init_sqlite(conn):
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS households (
            HSHD_NUM INTEGER PRIMARY KEY, AGE_RANGE TEXT,
            INCOME_RANGE TEXT, CHILDREN TEXT);
        CREATE TABLE IF NOT EXISTS products (
            PRODUCT_NUM INTEGER PRIMARY KEY, DEPARTMENT TEXT,
            COMMODITY TEXT, BRAND_TYPE TEXT);
        CREATE TABLE IF NOT EXISTS transactions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            HSHD_NUM INTEGER, BASKET_NUM INTEGER, DATE TEXT,
            PRODUCT_NUM INTEGER, SPEND REAL, UNITS INTEGER);
    """)
    conn.commit()


def _seed_sqlite(conn):
    for fname, tbl in [("400_households.csv", "households"),
                        ("400_products.csv",   "products"),
                        ("400_transactions.csv","transactions")]:
        path = os.path.join(DATA_DIR, fname)
        if os.path.exists(path):
            tmp = pd.read_csv(path)
            tmp.columns = [c.strip().upper() for c in tmp.columns]
            keep = [c for c in TABLE_COLS[tbl] if c in tmp.columns]
            tmp[keep].to_sql(tbl, conn, if_exists="replace", index=False)
    conn.commit()


def _fix_date_col(tx):
    tx.columns = [c.strip().upper() for c in tx.columns]
    if "DATE" not in tx.columns:
        for col in tx.columns:
            if "PURCHASE" in col or "DATE" in col:
                tx = tx.rename(columns={col: "DATE"})
                break
        else:
            tx["DATE"] = None
    return tx


@st.cache_data(ttl=600, show_spinner="Loading from Azure Blob Storage...")
def load_data():
    try:
        frames = {}
        for tbl, url in BLOB_URLS.items():
            # Limit transactions to 100K rows to stay within Azure B1 memory
            nrows = 100000 if tbl == "transactions" else None
            raw = pd.read_csv(url, nrows=nrows)
            raw.columns = [c.strip().upper() for c in raw.columns]
            keep = [c for c in TABLE_COLS[tbl] if c in raw.columns]
            frames[tbl] = raw[keep] if keep else raw
        households   = frames["households"]
        transactions = _fix_date_col(frames["transactions"])
        products     = frames["products"]
        st.sidebar.success("☁️ Azure Blob Storage connected")
    except Exception:
        st.sidebar.warning("⚠️ Blob unavailable — using local SQLite")
        conn = sqlite3.connect(SQLITE_PATH, check_same_thread=False)
        _init_sqlite(conn)
        if conn.execute("SELECT COUNT(*) FROM transactions").fetchone()[0] == 0:
            _seed_sqlite(conn)
        households   = pd.read_sql("SELECT * FROM households",   conn)
        transactions = pd.read_sql("SELECT * FROM transactions", conn)
        products     = pd.read_sql("SELECT * FROM products",     conn)
        conn.close()
        transactions = _fix_date_col(transactions)
        for f in (households, products):
            f.columns = [c.strip().upper() for c in f.columns]

    transactions["DATE"] = pd.to_datetime(transactions["DATE"],
                                          errors="coerce", format="mixed")
    joined = (transactions
              .merge(products,   on="PRODUCT_NUM", how="left")
              .merge(households, on="HSHD_NUM",    how="left"))
    return households, transactions, products, joined

households, transactions, products, df = load_data()


# ── SIDEBAR ───────────────────────────────────────────────────────────────────
st.sidebar.header("🔍 Search Customer")
hshd = st.sidebar.number_input("Enter Household Number", min_value=1, step=1, value=10)
st.sidebar.markdown("---")
st.sidebar.write(f"👤 Logged in as: **{st.session_state.get('user','')}**")
if st.sidebar.button("🚪 Logout"):
    st.session_state.clear()
    st.rerun()


# ── TITLE & KPIs ──────────────────────────────────────────────────────────────
st.title("🛒 Retail Customer Intelligence Dashboard")
st.caption("84.51 / Kroger Dataset  |  Azure Cloud Data Science Final Project")

st.subheader("📊 Key Metrics")
c1, c2, c3, c4 = st.columns(4)
c1.metric("💰 Total Spend",   f"${df['SPEND'].sum():,.2f}")
c2.metric("📉 Avg Spend/Txn", f"${df['SPEND'].mean():.2f}")
c3.metric("🏆 Top Category",
          df.groupby("COMMODITY")["SPEND"].sum().idxmax()
          if "COMMODITY" in df.columns and not df.empty else "N/A")
c4.metric("🏠 Households",    df["HSHD_NUM"].nunique())


# ── DATA PULL (Requirements 3 & 4) ───────────────────────────────────────────
st.subheader("📋 Customer Data Pull")
filtered = df[df["HSHD_NUM"] == hshd]
if not filtered.empty:
    st.dataframe(filtered, use_container_width=True)
else:
    st.info("No records found for that Household Number.")

st.subheader("📄 Sample Data Pull — Household #10")
sort_cols = [c for c in ["HSHD_NUM","BASKET_NUM","DATE","PRODUCT_NUM",
                          "DEPARTMENT","COMMODITY"] if c in df.columns]
sample_df = df[df["HSHD_NUM"] == 10].copy().sort_values(sort_cols)
if "DATE" in sample_df.columns:
    sample_df["DATE"] = sample_df["DATE"].dt.strftime("%Y-%m-%d")
st.dataframe(sample_df.head(100), use_container_width=True)


# ── DATA UPLOAD (Requirement 5) ───────────────────────────────────────────────
with st.expander("📤 Upload / Refresh Dataset", expanded=False):
    st.info("Upload new CSVs to Azure Blob Storage (scdestorage → retaildata) "
            "and refresh the page to update live data.")
    table_choice = st.selectbox("Or load a local CSV into SQLite fallback:",
                                ["transactions", "households", "products"])
    up_file = st.file_uploader("Upload CSV", type=["csv"])
    if up_file and st.button("Load into SQLite"):
        up_df = pd.read_csv(up_file)
        up_df.columns = [c.strip().upper() for c in up_df.columns]
        conn = sqlite3.connect(SQLITE_PATH, check_same_thread=False)
        _init_sqlite(conn)
        conn.execute(f"DELETE FROM {table_choice}")
        up_df.to_sql(table_choice, conn, if_exists="append", index=False)
        conn.commit(); conn.close()
        st.success(f"{len(up_df):,} rows loaded into {table_choice}!")
        st.cache_data.clear()
        st.rerun()


# ── DASHBOARD (Requirement 6) ─────────────────────────────────────────────────
st.subheader("📈 Business Insights")
col1, col2 = st.columns(2)
with col1:
    trend = transactions.groupby("DATE")["SPEND"].sum().reset_index()
    st.plotly_chart(px.line(trend, x="DATE", y="SPEND",
                            title="Spend Over Time",
                            labels={"SPEND": "Total Spend ($)"}),
                    use_container_width=True)
with col2:
    if "COMMODITY" in df.columns:
        top_comm = (df.groupby("COMMODITY")["SPEND"].sum()
                    .reset_index().sort_values("SPEND", ascending=False))
        st.plotly_chart(px.bar(top_comm, x="COMMODITY", y="SPEND",
                               color="COMMODITY", title="Spend by Commodity",
                               labels={"SPEND": "Total Spend ($)"}),
                        use_container_width=True)

st.subheader("👥 Demographics Insights")
col3, col4 = st.columns(2)
with col3:
    if "INCOME_RANGE" in df.columns:
        inc = df.groupby("INCOME_RANGE")["SPEND"].sum().reset_index()
        st.plotly_chart(px.bar(inc, x="INCOME_RANGE", y="SPEND",
                               color="INCOME_RANGE",
                               title="Spend by Income Range"),
                        use_container_width=True)
with col4:
    if "CHILDREN" in df.columns:
        ch = df.groupby("CHILDREN")["SPEND"].sum().reset_index()
        st.plotly_chart(px.pie(ch, names="CHILDREN", values="SPEND",
                               title="Spend: With vs Without Children"),
                        use_container_width=True)

st.subheader("📊 Advanced KPIs")
visits = transactions["BASKET_NUM"].nunique()
k1, k2, k3 = st.columns(3)
k1.metric("🛒 Total Visits",  f"{visits:,}")
k2.metric("📦 Units/Visit",   f"{transactions['UNITS'].sum()/max(visits,1):.2f}")
k3.metric("💵 Spend/Visit",   f"${transactions['SPEND'].sum()/max(visits,1):.2f}")

col5, col6 = st.columns(2)
with col5:
    if "COMMODITY" in df.columns:
        pie_df = df.groupby("COMMODITY")["SPEND"].sum().reset_index()
        st.plotly_chart(px.pie(pie_df, names="COMMODITY", values="SPEND",
                               title="Revenue Share by Commodity"),
                        use_container_width=True)
with col6:
    if "BRAND_TYPE" in df.columns:
        brand = df.groupby("BRAND_TYPE")["SPEND"].sum().reset_index()
        st.plotly_chart(px.pie(brand, names="BRAND_TYPE", values="SPEND",
                               title="National vs Private Brand"),
                        use_container_width=True)

if "AGE_RANGE" in df.columns:
    age = df.groupby("AGE_RANGE")["SPEND"].sum().reset_index()
    st.plotly_chart(px.bar(age, x="AGE_RANGE", y="SPEND", color="AGE_RANGE",
                           title="Spend by Age Range"),
                    use_container_width=True)


# ── BASKET ANALYSIS (Requirement 7) ──────────────────────────────────────────
st.subheader("🛒 Basket Analysis")

if "COMMODITY" in df.columns:
    basket      = df.groupby(["BASKET_NUM","COMMODITY"])["UNITS"].sum().unstack(fill_value=0)
    basket_bool = (basket > 0).astype(int)
    st.bar_chart(basket_bool.sum().sort_values(ascending=False).head(10))

    co_matrix = basket_bool.T.dot(basket_bool)
    st.subheader("🔗 Co-Purchase Matrix (Top 10×10)")
    st.dataframe(co_matrix.iloc[:10, :10], use_container_width=True)

    pair_counts = Counter()
    for _, row in basket_bool.iterrows():
        bought = [c for c in basket_bool.columns if row[c] == 1]
        for pair in combinations(sorted(bought), 2):
            pair_counts[pair] += 1

    if pair_counts:
        pairs_df = pd.DataFrame(
            [{"Product A": p[0], "Product B": p[1], "Co-Purchase Count": c}
             for p, c in pair_counts.most_common(15)])
        top_pairs = pairs_df.head(10).copy()
        top_pairs["Pair"] = top_pairs["Product A"] + " + " + top_pairs["Product B"]
        fig_pairs = px.bar(top_pairs, x="Co-Purchase Count", y="Pair",
                           orientation="h",
                           title="Top 10 Co-Purchased Product Pairs")
        fig_pairs.update_layout(yaxis={"categoryorder": "total ascending"})
        st.plotly_chart(fig_pairs, use_container_width=True)
        st.info(f"Top cross-sell: '{pairs_df.iloc[0]['Product A']}' + "
                f"'{pairs_df.iloc[0]['Product B']}' bought together "
                f"{pairs_df.iloc[0]['Co-Purchase Count']} times.")

if "DEPARTMENT" in df.columns and "COMMODITY" in df.columns:
    basket_feats = df.groupby("BASKET_NUM").agg(
        num_items=("PRODUCT_NUM","nunique"),
        num_depts=("DEPARTMENT", "nunique"),
        num_comms=("COMMODITY",  "nunique")).reset_index()
    basket_spend = (df.groupby("BASKET_NUM")["SPEND"].sum()
                    .reset_index().rename(columns={"SPEND":"total_spend"}))
    basket_ml = basket_feats.merge(basket_spend, on="BASKET_NUM")
    if len(basket_ml) >= 5:
        Xb = basket_ml[["num_items","num_depts","num_comms"]].fillna(0)
        yb = basket_ml["total_spend"]
        Xb_tr, Xb_te, yb_tr, yb_te = train_test_split(Xb, yb,
                                                        test_size=0.3, random_state=42)
        rf_b = RandomForestRegressor(n_estimators=100, random_state=42)
        rf_b.fit(Xb_tr, yb_tr)
        fi_df = pd.DataFrame({"Feature": Xb.columns,
                               "Importance": rf_b.feature_importances_})
        st.markdown(f"**Random Forest R² (basket spend):** `{rf_b.score(Xb_te, yb_te):.4f}`")
        st.plotly_chart(px.bar(fi_df, x="Feature", y="Importance",
                               title="RF Feature Importance — Basket Spend"),
                        use_container_width=True)


# ── CHURN PREDICTION (Requirement 8) ─────────────────────────────────────────
st.subheader("🤖 Churn Prediction")
st.markdown("Households with spend below the 25th percentile are labelled **at-risk**.")

df_ml = (transactions.groupby("HSHD_NUM")
         .agg(total_spend=("SPEND","sum"),
              num_txns=   ("BASKET_NUM","count"),
              total_units=("UNITS","sum")).reset_index())
df_ml["risk"] = (df_ml["total_spend"] < df_ml["total_spend"].quantile(0.25)).astype(int)

X_c = df_ml[["total_spend","num_txns","total_units"]]
y_c = df_ml["risk"]

if len(X_c) >= 6:
    X_tr, X_te, y_tr, y_te = train_test_split(X_c, y_c,
                                               test_size=0.3, random_state=42)
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_tr, y_tr)
    y_pred = clf.predict(X_te)
    st.metric("🎯 Churn Model Accuracy", f"{accuracy_score(y_te, y_pred):.2%}")

    fig_cm, ax = plt.subplots()
    sns.heatmap(confusion_matrix(y_te, y_pred), annot=True, fmt="d",
                cmap="Blues", ax=ax)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.set_title("Confusion Matrix — Churn Prediction")
    st.pyplot(fig_cm); plt.close(fig_cm)

    df_ml["churn_prob"] = clf.predict_proba(X_c)[:, 1]
    at_risk = (df_ml[df_ml["risk"]==1]
               [["HSHD_NUM","total_spend","num_txns","churn_prob"]]
               .sort_values("churn_prob", ascending=False))
    st.subheader(f"🚨 At-Risk Households ({len(at_risk)})")
    st.dataframe(at_risk, use_container_width=True)

    col_r1, col_r2 = st.columns(2)
    with col_r1:
        st.plotly_chart(px.scatter(df_ml, x="num_txns", y="total_spend",
                                   color=df_ml["risk"].map({0:"Active",1:"Churned"}),
                                   size="total_units", hover_data=["HSHD_NUM"],
                                   title="Spend vs Frequency",
                                   color_discrete_map={"Active":"#2ecc71","Churned":"#e74c3c"}),
                        use_container_width=True)
    with col_r2:
        st.plotly_chart(px.histogram(df_ml, x="churn_prob",
                                     color=df_ml["risk"].map({0:"Active",1:"Churned"}),
                                     nbins=10, barmode="overlay",
                                     title="Churn Probability Distribution",
                                     color_discrete_map={"Active":"#2ecc71","Churned":"#e74c3c"}),
                        use_container_width=True)

    st.markdown("""
| Segment | Signal | Recommended Action |
|---|---|---|
| Low spend, high recency | Recently bought but small baskets | Upsell bundles |
| High spend, now lapsing | Loyal customer drifting | VIP rewards + email |
| Low frequency | Rarely visits | Re-engagement coupon |
| Households with children | Family shoppers | Family pack promotions |
    """)


# ── CLV PREDICTION (Requirement 1) ───────────────────────────────────────────
st.subheader("💰 Customer Lifetime Value (CLV) Prediction")

with st.expander("📖 ML Models Write-Up", expanded=False):
    st.markdown("""
**Linear Regression** assumes a direct linear relationship between input features
and total spend. Interpretable and fast — each coefficient shows its feature's exact
contribution. Best used as a baseline model.

**Random Forest** is an ensemble of decision trees trained on bootstrapped samples.
Averaging across trees reduces variance and overfitting. Handles non-linear interactions
and provides built-in feature importance scores — ideal for mixed retail data.

**Gradient Boosting** trains trees sequentially, each correcting the previous tree's
errors. Highest accuracy on tabular data. **Selected as the recommended model for CLV.**
    """)

clv_df = (transactions.groupby("HSHD_NUM")
          .agg(total_spend=("SPEND","sum"),
               num_txns=   ("BASKET_NUM","count"),
               total_units=("UNITS","sum")).reset_index())
clv_df["avg_spend"] = clv_df["total_spend"] / clv_df["num_txns"].clip(lower=1)

X_clv = clv_df[["num_txns","total_units","avg_spend"]]
y_clv = clv_df["total_spend"]

model_label = st.selectbox("Select CLV Model",
                            ["Gradient Boosting","Random Forest","Linear Regression"])

if st.button("🚀 Train & Predict CLV"):
    if len(X_clv) < 5:
        st.warning("Load more data to train a CLV model.")
    else:
        X_tr, X_te, y_tr, y_te = train_test_split(X_clv, y_clv,
                                                    test_size=0.2, random_state=42)
        if model_label == "Linear Regression":
            model = LinearRegression()
        elif model_label == "Random Forest":
            model = RandomForestRegressor(n_estimators=200, random_state=42)
        else:
            model = GradientBoostingRegressor(n_estimators=200, learning_rate=0.08,
                                              max_depth=3, random_state=42)
        model.fit(X_tr, y_tr)
        y_pred_clv = model.predict(X_te)
        r2   = r2_score(y_te, y_pred_clv)
        rmse = np.sqrt(mean_squared_error(y_te, y_pred_clv))

        mc1, mc2 = st.columns(2)
        mc1.metric("R² Score", f"{r2:.4f}")
        mc2.metric("RMSE",     f"${rmse:.2f}")

        results_df = pd.DataFrame({"Actual CLV ($)":    y_te.values,
                                   "Predicted CLV ($)": y_pred_clv}).round(2)
        st.dataframe(results_df.head(10), use_container_width=True)

        fig_clv, ax = plt.subplots(figsize=(6, 4))
        ax.scatter(y_te, y_pred_clv, alpha=0.7, color="#00c6ff")
        mn, mx = float(y_te.min()), float(y_te.max())
        ax.plot([mn, mx], [mn, mx], "r--", label="Perfect prediction")
        ax.set_xlabel("Actual CLV ($)"); ax.set_ylabel("Predicted CLV ($)")
        ax.set_title(f"Actual vs Predicted — {model_label}"); ax.legend()
        st.pyplot(fig_clv); plt.close(fig_clv)

        clv_df["predicted_clv"] = model.predict(X_clv)
        top_clv = (clv_df[["HSHD_NUM","total_spend","predicted_clv"]]
                   .sort_values("predicted_clv", ascending=False))
        st.subheader("🏆 Top High-Value Customers")
        st.dataframe(top_clv.head(10), use_container_width=True)
        st.plotly_chart(px.bar(top_clv.head(10), x="HSHD_NUM", y="predicted_clv",
                               title="Top 10 Customers by Predicted CLV",
                               labels={"predicted_clv": "Predicted CLV ($)"}),
                        use_container_width=True)


# ── DOWNLOAD ──────────────────────────────────────────────────────────────────
st.subheader("📥 Download Data")
st.download_button("Download Full Dataset", df.to_csv(index=False),
                   "retail_data.csv", "text/csv")

st.markdown("---")
st.markdown("Final Project Dashboard | 84.51 / Kroger | Azure Cloud Data Science")