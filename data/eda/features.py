import pandas as pd, numpy as np
MIX = ["ABIS_BOOK", "GIFT_CARD", "NUTRITIONAL_SUPPLEMENT", "PET_FOOD", "PHYSICAL_VIDEO_GAME_SOFTWARE", "MEDICATION", "BATTERY", "SPEAKERS"]
COLS = ["log_orders", "log_aov", "log_recency"] + ["mix_" + m for m in MIX]

def load():
    df = pd.read_csv("data/ecommerce_data.csv", parse_dates=["Date"], usecols=["Date", "PricePerUnit", "Quantity", "ProductCategory", "ProductISBN", "ProductName", "CustomerID"])
    df["Revenue"] = df.PricePerUnit * df.Quantity
    return df.drop_duplicates()  # shortcut: treats exact dup rows as double-logging; confirm with client

def features(df, asof, customers=None):
    """One row per customer using only purchases <= asof. Customers with no history get zero-activity values, so every customer scores."""
    d = df[df.Date <= asof]
    g = d.groupby("CustomerID")
    f = pd.DataFrame({"orders": g.Date.nunique(), "spend": g.Revenue.sum(), "last": g.Date.max()})
    mix = d.assign(c=d.ProductCategory.where(d.ProductCategory.isin(MIX))).pivot_table(index="CustomerID", columns="c", values="Revenue", aggfunc="sum").reindex(columns=MIX).fillna(0)
    f = f.join(mix.div(f.spend.clip(lower=1), axis=0).clip(0, 1).add_prefix("mix_"))
    if customers is not None: f = f.reindex(customers)
    f["orders"] = f.orders.fillna(0); f["spend"] = f.spend.fillna(0)
    f["recency"] = (pd.Timestamp(asof) - f["last"]).dt.days.fillna(3650)  # shortcut: no history = 10y stale
    f = f.fillna(0)
    f["log_orders"] = np.log1p(f.orders)
    f["log_aov"] = np.log1p(f.spend / f.orders.clip(lower=1))
    f["log_recency"] = np.log1p(f.recency)
    return f
