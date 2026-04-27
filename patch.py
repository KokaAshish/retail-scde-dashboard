import re

filepath = r"C:\Users\ashish\OneDrive\Documents\retail_project\app.py"

with open(filepath, "r", encoding="utf-8") as f:
    content = f.read()

SAS = "sv=2025-11-05&ss=bfqt&srt=co&sp=rwdlacupiytfx&se=2028-01-02T01:31:58Z&st=2026-04-27T16:16:58Z&spr=https&sig=SPu8wUTsKzVr4X7dx8hAOjkzVctjOmtlgL0pbxsf6cQ%3D"
BASE = "https://scdestorage.blob.core.windows.net/retaildata"

blob_code = f"""
_SAS  = "{SAS}"
_BASE = "{BASE}"
BLOB_URLS = {{
    "households":   f"{{_BASE}}/400_households.csv?{{_SAS}}",
    "products":     f"{{_BASE}}/400_products.csv?{{_SAS}}",
    "transactions": f"{{_BASE}}/400_transactions.csv?{{_SAS}}",
}}
TABLE_COLS = {{
    "households":   ["HSHD_NUM","AGE_RANGE","INCOME_RANGE","CHILDREN"],
    "products":     ["PRODUCT_NUM","DEPARTMENT","COMMODITY","BRAND_TYPE"],
    "transactions": ["HSHD_NUM","BASKET_NUM","DATE","PRODUCT_NUM","SPEND","UNITS"],
}}

@st.cache_data(ttl=600, show_spinner="Loading data from Azure Blob Storage...")
def load_data():
    try:
        frames = {{}}
        for tbl, url in BLOB_URLS.items():
            df = pd.read_csv(url)
            df.columns = [c.strip().upper() for c in df.columns]
            keep = [c for c in TABLE_COLS[tbl] if c in df.columns]
            frames[tbl] = df[keep]
        households   = frames["households"]
        transactions = frames["transactions"]
        products     = frames["products"]
        st.sidebar.success("Connected to Azure Blob Storage")
    except Exception as e:
        st.sidebar.warning("Blob unavailable - using local data")
        import sqlite3, os as _os
        db = _os.path.join(_os.path.dirname(__file__), "retail.db")
        conn = sqlite3.connect(db, check_same_thread=False)
        households   = pd.read_sql("SELECT * FROM households",   conn)
        transactions = pd.read_sql("SELECT * FROM transactions", conn)
        products     = pd.read_sql("SELECT * FROM products",     conn)
        conn.close()
    transactions["DATE"] = pd.to_datetime(transactions["DATE"], errors="coerce")
    joined = transactions.merge(products, on="PRODUCT_NUM", how="left").merge(households, on="HSHD_NUM", how="left")
    return households, transactions, products, joined
"""

with open(filepath, "w", encoding="utf-8") as f:
    f.write(blob_code)

print("app.py updated!")
