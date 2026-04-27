import os

path = r"C:\Users\ashish\OneDrive\Documents\retail_project\app.py"
with open(path, "r", encoding="utf-8") as f:
    lines = f.readlines()

sas = "sv=2025-11-05&ss=bfqt&srt=co&sp=rwdlacupiytfx&se=2028-01-02T01:31:58Z&st=2026-04-27T16:16:58Z&spr=https&sig=SPu8wUTsKzVr4X7dx8hAOjkzVctjOmtlgL0pbxsf6cQ%3D"
base = "https://scdestorage.blob.core.windows.net/retaildata"

new_load = [
    "\n",
    "BLOB_URLS = {\n",
    '    "households":   "' + base + '/400_households.csv?'   + sas + '",\n',
    '    "products":     "' + base + '/400_products.csv?'     + sas + '",\n',
    '    "transactions": "' + base + '/400_transactions.csv?' + sas + '",\n',
    "}\n",
    "TABLE_COLS = {\n",
    '    "households":   ["HSHD_NUM","AGE_RANGE","INCOME_RANGE","CHILDREN"],\n',
    '    "products":     ["PRODUCT_NUM","DEPARTMENT","COMMODITY","BRAND_TYPE"],\n',
    '    "transactions": ["HSHD_NUM","BASKET_NUM","DATE","PRODUCT_NUM","SPEND","UNITS"],\n',
    "}\n",
    "\n",
    "@st.cache_data(ttl=600, show_spinner='Loading from Azure Blob Storage...')\n",
    "def load_data():\n",
    "    try:\n",
    "        frames = {}\n",
    "        for tbl, url in BLOB_URLS.items():\n",
    "            df = pd.read_csv(url)\n",
    "            df.columns = [c.strip().upper() for c in df.columns]\n",
    "            keep = [c for c in TABLE_COLS[tbl] if c in df.columns]\n",
    "            frames[tbl] = df[keep]\n",
    '        households, transactions, products = frames["households"], frames["transactions"], frames["products"]\n',
    "        st.sidebar.success('Connected to Azure Blob Storage')\n",
    "    except Exception:\n",
    "        st.sidebar.warning('Blob unavailable - using local SQLite')\n",
    "        import sqlite3 as _sq\n",
    '        _db = os.path.join(os.path.dirname(os.path.abspath(__file__)), "retail.db")\n',
    "        _cn = _sq.connect(_db, check_same_thread=False)\n",
    '        households   = pd.read_sql("SELECT * FROM households",   _cn)\n',
    '        transactions = pd.read_sql("SELECT * FROM transactions", _cn)\n',
    '        products     = pd.read_sql("SELECT * FROM products",     _cn)\n',
    "        _cn.close()\n",
    "        for _f in (households, transactions, products):\n",
    "            _f.columns = [c.strip().upper() for c in _f.columns]\n",
    '    transactions["DATE"] = pd.to_datetime(transactions["DATE"], errors="coerce")\n',
    '    joined = transactions.merge(products, on="PRODUCT_NUM", how="left").merge(households, on="HSHD_NUM", how="left")\n',
    "    return households, transactions, products, joined\n",
    "\n",
]

out = []
skip = False
for line in lines:
    if "AZURE_CONN_STR" in line or "def get_engine" in line:
        out.extend(new_load)
        skip = True
    if skip and "households, transactions, products, df = load_data()" in line:
        skip = False
    if not skip:
        out.append(line)

with open(path, "w", encoding="utf-8") as f:
    f.writelines(out)
print("Done! app.py updated.")
