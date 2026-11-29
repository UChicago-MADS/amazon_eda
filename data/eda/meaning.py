"""Are the segments business-meaningful? Segments assigned at 2020-12-31 (frozen model); outcomes measured in 2021-22 holdout.
Run: uv run --no-project --with pandas,scikit-learn,scipy,matplotlib python -I eda/meaning.py"""
import sys, json; sys.path.insert(0, "eda")
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy import stats
from features import load, features
from segment import score
O = "eda/out/"
M = json.load(open(O + "model.json")); M["mean"], M["std"], M["centroids"] = map(np.array, (M["mean"], M["std"], M["centroids"]))
ORDER = ["Lapsing Light", "Occasional Big-Ticket", "Regular Mid-Basket", "Loyal High-Ticket", "Power Shoppers"]
df = load(); df = df[df.Date <= "2022-12-31"]
tr, te = df[df.Date <= "2020-12-31"], df[df.Date > "2020-12-31"]
ids = tr.CustomerID.unique()
f = features(df, "2020-12-31", ids); seg = score(f, M)
tr = tr.assign(seg=tr.CustomerID.map(seg)); te = te[te.CustomerID.isin(ids)].assign(seg=lambda d: d.CustomerID.map(seg))
n = seg.value_counts()

# ---- 1. behavior (train window) ----
g = tr.groupby("seg"); o = g.agg(spend=("Revenue", "sum"), lines=("Revenue", "size"), units=("Quantity", "sum"), cats=("ProductCategory", "nunique"))
orders = tr.groupby(["seg", "CustomerID"]).Date.nunique().groupby("seg").agg(["median", "mean"])
beh = pd.DataFrame({"customers": n, "share_of_customers_%": 100 * n / n.sum(), "median_orders_3yr": orders["median"],
                    "avg_order_value": o.spend / tr.groupby("seg").apply(lambda d: d.groupby(["CustomerID", "Date"]).ngroups, include_groups=False),
                    "lines_per_order": o.lines / tr.groupby("seg").apply(lambda d: d.groupby(["CustomerID", "Date"]).ngroups, include_groups=False),
                    "median_categories": tr.groupby(["seg", "CustomerID"]).ProductCategory.nunique().groupby("seg").median(),
                    "share_of_train_revenue_%": 100 * o.spend / o.spend.sum()}).reindex(ORDER)
# ---- 2. forward value (2021-22) ----
fw = te.groupby("CustomerID").Revenue.sum().reindex(ids).fillna(0).rename("fwd").to_frame().join(seg.rename("seg"))
fw["act22"] = fw.index.isin(te[te.Date >= "2022-07-01"].CustomerID)
val = fw.groupby("seg").agg(fwd_mean=("fwd", "mean"), fwd_median=("fwd", "median"), active_H2_2022_pct=("act22", "mean")).reindex(ORDER)
val["active_H2_2022_pct"] *= 100; val["share_of_fwd_revenue_%"] = 100 * fw.groupby("seg").fwd.sum() / fw.fwd.sum()
val["fwd_mean_per_year"] = val.fwd_mean / 2
kw = stats.kruskal(*[fw.fwd[fw.seg == s] for s in ORDER])
y = np.log1p(fw.fwd); eta2 = 1 - sum(((y[fw.seg == s] - y[fw.seg == s].mean()) ** 2).sum() for s in ORDER) / ((y - y.mean()) ** 2).sum()
# baseline: how well does the segment beat a single global mean?  (eta2 = share of variance in log fwd spend explained)
res = {"kruskal_H": kw.statistic, "kruskal_p": kw.pvalue, "eta2_log_fwd_spend": eta2}
# retention of spend: fwd 2yr / train 3yr per segment (are values persistent?)
val["fwd_vs_train_spend_ratio"] = (fw.groupby("seg").fwd.sum() / tr.groupby("seg").Revenue.sum()).reindex(ORDER)
# ---- 3. product mix: penetration lift for top categories ----
top = tr.groupby("ProductCategory").Revenue.sum().nlargest(12).index
buy = tr[tr.ProductCategory.isin(top)].groupby(["CustomerID", "ProductCategory"]).size().unstack(fill_value=0).reindex(ids, fill_value=0) > 0
pen = buy.groupby(seg).mean().reindex(ORDER) * 100; lift = pen / (buy.mean() * 100)
sp = tr.assign(c=tr.ProductCategory.where(tr.ProductCategory.isin(top), "Other / missing")).groupby(["seg", "c"]).Revenue.sum().unstack(fill_value=0)
spend_mix = (sp.div(sp.sum(axis=1), axis=0) * 100).reindex(ORDER)
# ---- 4. recommendation headroom: segment top-N vs site-wide top-N, scored on 2021-22 ----
def hit(topn_by_seg, topn_global, N):
    out = {}
    bought = te.groupby("CustomerID").ProductISBN.agg(set)
    for s in ORDER:
        cs = list(seg.index[seg == s]); b = bought.reindex(cs)
        seg_items = set(topn_by_seg[s][:N]); glob = set(topn_global[:N])
        out[s] = (100 * np.mean([isinstance(x, set) and len(x & seg_items) > 0 for x in b]), 100 * np.mean([isinstance(x, set) and len(x & glob) > 0 for x in b]))
    return pd.DataFrame(out, index=[f"segment top-{N}", f"site-wide top-{N}"]).T
buyers = tr.drop_duplicates(["CustomerID", "ProductISBN"]).dropna(subset=["ProductISBN"])
glob_top = buyers.ProductISBN.value_counts().index.tolist()
seg_top = {s: buyers[buyers.seg == s].ProductISBN.value_counts().index.tolist() for s in ORDER}
hr = pd.concat([hit(seg_top, glob_top, N) for N in (1, 5, 10)], axis=1).round(1)
for N in (1, 5, 10): hr[f"lift_top{N}"] = (hr[f"segment top-{N}"] / hr[f"site-wide top-{N}"]).round(2)
names = tr.dropna(subset=["ProductName"]).drop_duplicates("ProductISBN").set_index("ProductISBN").ProductName.str[:55]
tops = pd.DataFrame({s: [names.get(i, i) for i in seg_top[s][:3]] for s in ORDER}).T; tops.columns = ["#1", "#2", "#3"]
tops.insert(0, "site-wide #1", names.get(glob_top[0], glob_top[0]))
# ---- save ----
for nme, d in dict(behavior=beh, value=val, penetration_lift=lift, penetration=pen, spend_mix=spend_mix, hitrate=hr, top_items=tops).items(): d.to_csv(O + f"meaning_{nme}.csv")
json.dump(res, open(O + "meaning_stats.json", "w"), default=float)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
for nme, d in dict(behavior=beh, value=val, hitrate=hr, tops=tops).items(): print("\n##", nme); print(d.round(2).to_string())
print(res)

fig, ax = plt.subplots(figsize=(11, 4.8)); im = ax.imshow(lift.values, cmap="RdBu_r", norm=matplotlib.colors.TwoSlopeNorm(1, vmin=.2, vmax=2.5))
ax.set_xticks(range(len(lift.columns)), lift.columns, rotation=40, ha="right"); ax.set_yticks(range(5), ORDER)
for i in range(5):
    for j in range(lift.shape[1]): ax.text(j, i, f"{pen.values[i,j]:.0f}%", ha="center", va="center", fontsize=8)
plt.colorbar(im, label="lift vs all customers (1 = average)"); plt.title("Share of segment that bought each category (colour = lift)"); plt.tight_layout(); plt.savefig(O + "meaning_mix.png", dpi=130); plt.close()
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8)); val.fwd_mean_per_year.plot.bar(ax=ax[0], title="Avg spend per year in 2021-22 ($), by Dec-2020 segment"); ax[0].tick_params(axis="x", rotation=30)
hr[["segment top-5", "site-wide top-5"]].plot.bar(ax=ax[1], title="% of customers buying any top-5 item in 2021-22"); ax[1].tick_params(axis="x", rotation=30)
plt.tight_layout(); plt.savefig(O + "meaning_value.png", dpi=130)
