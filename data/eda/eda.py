"""EDA for ecommerce_data.csv. Run: uv run --no-project --with pandas,matplotlib,pyarrow python -I eda/eda.py"""
import pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = "eda/out/"
df = pd.read_csv("data/ecommerce_data.csv", parse_dates=["Date"])
df["Revenue"] = df.PricePerUnit * df.Quantity
log = open(OUT + "findings.txt", "w")
def say(*a):
    print(*a); print(*a, file=log)
def fig(name):
    plt.tight_layout(); plt.savefig(OUT + name, dpi=130); plt.close()

# ---- Data quality ----
say("== DATA QUALITY ==")
say("rows", len(df), "| customers", df.CustomerID.nunique())
say("exact duplicate rows:", df.duplicated().sum(), f"({df.duplicated().mean():.2%})")
say("missing % by column:\n", (df.isna().mean() * 100).round(2).to_string())
say("rows with ProductName AND ProductCategory both missing:", (df.ProductName.isna() & df.ProductCategory.isna()).sum())
say("rows after 2022-12-31 (dictionary says purchases end by then):", (df.Date > "2022-12-31").sum())
say("rows 2023+ by month:\n", df[df.Date > "2022-12-31"].groupby(df.Date.dt.to_period("M")).size().to_string())
say("ISBNs with >1 distinct names:", (df.groupby("ProductISBN").ProductName.nunique() > 1).sum())
say("categories:", df.ProductCategory.nunique(), "| appearing <10 times:", (df.ProductCategory.value_counts() < 10).sum())
say("Quantity quantiles:\n", df.Quantity.quantile([.5, .9, .99, .999, 1]).to_string())
say("Price quantiles:\n", df.PricePerUnit.quantile([.01, .5, .99, .999, 1]).to_string())
say("line revenue quantiles:\n", df.Revenue.quantile([.5, .99, .999, 1]).to_string())
say("price<=$0.5:", (df.PricePerUnit <= .5).sum(), "| line revenue>$1000:", (df.Revenue > 1000).sum())
say("gift-card rows:", (df.ProductCategory == "GIFT_CARD").sum(), "revenue share %.2f%%" % (100 * df[df.ProductCategory == "GIFT_CARD"].Revenue.sum() / df.Revenue.sum()))
say("same customer, multiple states:", (df.groupby("CustomerID").DeliveryState.nunique() > 1).sum(), "customers")

# ---- Time ----
say("\n== TIME ==")
d = df[df.Date <= "2022-12-31"]
yr = d.groupby(d.Date.dt.year).agg(rows=("Revenue", "size"), revenue=("Revenue", "sum"), active=("CustomerID", "nunique"))
yr["rev_per_active"] = yr.revenue / yr.active
say(yr.round(0).to_string())
first = df.groupby("CustomerID").Date.min()
say("new customers by first-purchase year:\n", first.dt.year.value_counts().sort_index().to_string())
m = d.groupby(d.Date.dt.to_period("M")).agg(revenue=("Revenue", "sum"), customers=("CustomerID", "nunique"))
fig_, ax = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
m.revenue.plot(ax=ax[0], title="Monthly revenue ($)"); m.customers.plot(ax=ax[1], title="Monthly active customers")
for a in ax: a.axvline(pd.Period("2020-12"), color="r", ls="--")
fig("monthly.png")

# ---- Customer-level summary (train = 2018-2020) ----
agg = dict(orders=("Date", "nunique"), lines=("Date", "size"), units=("Quantity", "sum"),
           spend=("Revenue", "sum"), first=("Date", "min"), last=("Date", "max"),
           categories=("ProductCategory", "nunique"))
cust = d.groupby("CustomerID").agg(**agg)
cust["tenure_days"] = (cust["last"] - cust["first"]).dt.days
cust["avg_line"] = cust.spend / cust.lines
cust.to_csv(OUT + "customer_summary_all.csv")
tr = df[df.Date <= "2020-12-31"].groupby("CustomerID").agg(**agg)
tr["tenure_days"] = (tr["last"] - tr["first"]).dt.days
tr["avg_line"] = tr.spend / tr.lines
tr["recency_days"] = (pd.Timestamp("2020-12-31") - tr["last"]).dt.days
tr.to_csv(OUT + "customer_summary_train.csv")
say("\n== CUSTOMERS ==")
say("train customers (purchased 2018-2020):", len(tr), "| customers whose first purchase is 2021-22:", (first > "2020-12-31").sum())
say("train customer describe:\n", tr[["orders", "lines", "spend", "recency_days", "categories"]].describe(percentiles=[.1, .5, .9, .99]).round(1).to_string())
s = tr.spend.sort_values(ascending=False)
say("top 10%% of customers = %.1f%% of train revenue; top 1%% = %.1f%%" % (100 * s.head(len(s) // 10).sum() / s.sum(), 100 * s.head(len(s) // 100).sum() / s.sum()))
say("one-order customers: %.1f%%" % (100 * (tr.orders == 1).mean()))
say("train customers also active in 2021-22: %.1f%%" % (100 * tr.index.isin(d[d.Date > "2020-12-31"].CustomerID).mean()))
say("corr (log) orders/spend/recency:\n", np.log1p(tr[["orders", "spend", "recency_days"]]).corr().round(2).to_string())

fig_, ax = plt.subplots(2, 3, figsize=(13, 7))
for a, (c, t) in zip(ax.flat, [("orders", "Orders"), ("spend", "Spend ($)"), ("recency_days", "Recency (days)"),
                              ("categories", "Distinct categories"), ("avg_line", "Avg $ per line"), ("tenure_days", "Tenure (days)")]):
    a.hist(np.log10(tr[c] + 1), bins=50); a.set_title(f"log10({t}+1), train customers")
fig("customer_dists.png")

# Pareto
plt.figure(figsize=(6, 4)); cs = s.cumsum() / s.sum()
plt.plot(np.arange(len(cs)) / len(cs), cs.values); plt.plot([0, 1], [0, 1], "k:")
plt.xlabel("share of customers"); plt.ylabel("share of revenue"); plt.title("Revenue concentration (train)"); fig("pareto.png")

# ---- Products / geography ----
say("\n== PRODUCTS ==")
cat = d.groupby("ProductCategory").agg(lines=("Revenue", "size"), revenue=("Revenue", "sum"), customers=("CustomerID", "nunique"))
cat["rev_share_%"] = 100 * cat.revenue / cat.revenue.sum()
say("top 15 categories by revenue:\n", cat.sort_values("revenue", ascending=False).head(15).round(1).to_string())
say("top 15 categories cover %.1f%% of revenue" % cat.sort_values("revenue", ascending=False).head(15)["rev_share_%"].sum())
top = d.groupby("ProductISBN").agg(name=("ProductName", "first"), lines=("Revenue", "size"), customers=("CustomerID", "nunique")).sort_values("customers", ascending=False)
say("top 10 products by # customers (the 'site-wide bestseller' baseline):\n", top.head(10).assign(name=lambda x: x.name.str[:60]).to_string())
say("best seller reaches %.1f%% of customers" % (100 * top.customers.iloc[0] / d.CustomerID.nunique()))
c15 = cat.sort_values("revenue", ascending=False).head(12).index
cat.sort_values("revenue").tail(15).revenue.plot.barh(figsize=(8, 5), title="Revenue by category, top 15"); fig("categories.png")
st = d.groupby("DeliveryState").agg(customers=("CustomerID", "nunique"), revenue=("Revenue", "sum")).sort_values("customers", ascending=False)
say("top 10 states by customers:\n", st.head(10).to_string())
st.head(20).customers.plot.bar(figsize=(9, 4), title="Customers by delivery state (top 20)"); fig("states.png")

# category mix differs across customers? (does personalization have headroom)
mix = d[d.CustomerID.isin(tr.index)].pivot_table(index="CustomerID", columns="ProductCategory", values="Revenue", aggfunc="sum", fill_value=0)[c15]
mix = mix.div(mix.sum(1), axis=0).dropna()
say("\ntop-12 category spend share across customers (mean / std / max):\n", pd.DataFrame({"mean": mix.mean(), "std": mix.std(), "max": mix.max()}).round(3).to_string())
