"""Score customers at 2020-12-31 and 2022-12-31 with the FROZEN 2018-20 model; build transition matrix.
Run: uv run --no-project --with pandas,scikit-learn,matplotlib python -I eda/transition.py"""
import sys, json; sys.path.insert(0, "eda")
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from features import load, features
from segment import score
O = "eda/out/"
M = json.load(open(O + "model.json")); M["mean"], M["std"], M["centroids"] = map(np.array, (M["mean"], M["std"], M["centroids"]))
ORDER = ["Lapsing Light", "Occasional Big-Ticket", "Regular Mid-Basket", "Loyal High-Ticket", "Power Shoppers"]  # low -> high activity
NEW = "New (no purchases by 2020)"
df = load()
ids = df[df.Date <= "2022-12-31"].CustomerID.unique()
f20, f22 = features(df, "2020-12-31", ids), features(df, "2022-12-31", ids)  # lifetime history up to each date
s20 = score(f20, M).where(f20.orders > 0, NEW); s22 = score(f22, M)
ct = pd.crosstab(s20, s22).reindex(index=ORDER + [NEW], columns=ORDER).fillna(0).astype(int)
pct = ct.div(ct.sum(1), axis=0) * 100
ct.to_csv(O + "transition_counts.csv"); pct.round(1).to_csv(O + "transition_pct.csv")
print(ct.to_string(), "\n", pct.round(1).to_string())

# stability stats (existing customers only)
ex = s20 != NEW; r = s20[ex].map(ORDER.index); c = s22[ex].map(ORDER.index)
stats = {"customers_existing": int(ex.sum()), "new_customers": int((~ex).sum()),
         "same_segment_pct": 100 * (r == c).mean(), "moved_up_pct": 100 * (c > r).mean(), "moved_down_pct": 100 * (c < r).mean(),
         "moved_more_than_one_pct": 100 * ((c - r).abs() > 1).mean(), "stayed_or_adjacent_pct": 100 * ((c - r).abs() <= 1).mean()}
sh = pd.DataFrame({"Dec 2020 (train)": s20[ex].value_counts(normalize=True) * 100, "Dec 2022 (all customers)": s22.value_counts(normalize=True) * 100}).reindex(ORDER).round(1)
sh.to_csv(O + "segment_share_2020_2022.csv")
print(json.dumps(stats, indent=1, default=float)); print(sh)
json.dump(stats, open(O + "transition_stats.json", "w"), default=float)

# segment profile at 2022 (do segments still look like themselves?)
p22 = f22.assign(segment=s22).groupby("segment").agg(customers=("orders", "size"), median_orders=("orders", "median"), median_spend=("spend", "median"), median_recency_days=("recency", "median")).reindex(ORDER)
p22.to_csv(O + "profile_2022.csv"); print(p22)
print("new customers' 2022 segments:\n", s22[~ex].value_counts().to_string())

fig, ax = plt.subplots(figsize=(8, 5)); im = ax.imshow(pct.values, cmap="Blues", vmin=0, vmax=100)
ax.set_xticks(range(5), ORDER, rotation=30, ha="right"); ax.set_yticks(range(6), list(pct.index)); ax.set_xlabel("Segment at Dec 31, 2022"); ax.set_ylabel("Segment at Dec 31, 2020")
for i in range(6):
    for j in range(5): ax.text(j, i, f"{pct.values[i,j]:.0f}%\n(n={ct.values[i,j]})", ha="center", va="center", fontsize=8, color="white" if pct.values[i, j] > 55 else "black")
plt.title("Transition matrix (row %)"); plt.tight_layout(); plt.savefig(O + "transition.png", dpi=130)
