"""Does location (and usage x location) help? Same test half, same metric as compare.py.
Run: uv run --no-project --with pandas,faiss-cpu,pyarrow,numpy,scipy python -I recs/region.py"""
import sys, json; sys.path.insert(0, "recs"); sys.path.insert(0, "eda")
import numpy as np, pandas as pd
from recommend import split, cat, K
from neighbors import NeighborRecommender, taste_vectors
from features import load
O = "recs/out/"; MIN_GROUP = 30; N_NEIGH = 500  # N tuned earlier on the tuning half
REG = {r: s.split() for r, s in {"Northeast": "CT ME MA NH RI VT NJ NY PA", "Midwest": "IL IN MI OH WI IA KS MN MO NE ND SD",
       "South": "DE FL GA MD NC SC VA DC WV AL KY MS TN AR LA OK TX", "West": "AZ CO ID MT NV NM UT WY AK CA HI OR WA"}.items()}
st2reg = {s: r for r, v in REG.items() for s in v}
hist, test, cut = split(with_dates=True); ids = sorted(hist); rng = np.random.default_rng(0); sh = [ids[i] for i in rng.permutation(len(ids))]; B = sh[len(sh) // 2:]
rows_of = {c: n for n, c in enumerate(ids)}; n_items = len(cat)

# home state = most common delivery state in the customer's history (<= cutoff only)
raw = pd.read_csv("data/ecommerce_data.csv", usecols=["Date", "CustomerID", "DeliveryState"], parse_dates=["Date"]).dropna()
raw = raw[raw.CustomerID.isin(cut)]; raw = raw[raw.Date <= raw.CustomerID.map(cut)]
state = raw.groupby("CustomerID").DeliveryState.agg(lambda x: x.value_counts().index[0]).reindex(ids)
region = state.map(st2reg).fillna("Other / unknown")
print("customers with no state:", state.isna().sum(), "| regions:\n", region.value_counts().to_string())

# segment (same rule as compare.py: earlier of cutoff and 2020-12-31)
M = json.load(open("eda/out/model.json")); mu, sd, C = map(np.array, (M["mean"], M["std"], M["centroids"]))
segcut = {c: min(v, pd.Timestamp("2020-12-31")) for c, v in cut.items()}
d = load(); d = d[d.CustomerID.isin(cut)]; d = d[d.Date <= d.CustomerID.map(segcut)]
g = d.groupby("CustomerID"); f = pd.DataFrame({"o": g.Date.nunique(), "s": g.Revenue.sum(), "last": g.Date.max()}).reindex(ids)
X = np.c_[np.log1p(f.o), np.log1p(f.s / f.o.clip(lower=1)), np.log1p((pd.Series(segcut).reindex(ids) - f["last"]).dt.days)]
seg = pd.Series(np.array(M["names"])[((((X - mu) / sd)[:, None] - C[None]) ** 2).sum(-1).argmin(1)], index=ids)

def rank_of(c_ids): cn = np.bincount(np.concatenate([hist[c] for c in c_ids]), minlength=n_items); return np.argsort(-cn)[:3000]
glob = rank_of(ids)
def grouped(keys, fallback):
    """popularity list per group; groups smaller than MIN_GROUP use the fallback list for that customer"""
    out = {}
    for k, idx in pd.Series(ids).groupby(keys.values):
        out[k] = rank_of(list(idx)) if len(idx) >= MIN_GROUP else None
    return lambda c: out.get(keys[c]) if out.get(keys[c]) is not None else fallback(c)
def top(c, rank): own = set(hist[c]); return [i for i in rank if i not in own][:K]
reg_pop = grouped(region, lambda c: glob); state_pop = grouped(state.fillna("??"), reg_pop)
segreg = seg + " | " + region; segreg_pop = grouped(segreg, lambda c: grouped(seg, lambda c: glob)(c))

V = taste_vectors(hist, ids, recent=20, decay=0.9)
def cf_within(keys):
    nrs = {k: NeighborRecommender(hist, list(keys.index[keys == k]), V[[rows_of[c] for c in keys.index[keys == k]]], n_items) for k in keys.unique() if (keys == k).sum() >= MIN_GROUP}
    allnr = NeighborRecommender(hist, ids, V, n_items); out = {}
    for k in keys.unique():
        w = [c for c in B if keys[c] == k]
        if not w: continue
        nr = nrs.get(k)
        if nr: out.update(zip(w, nr.recommend([nr.ids.index(c) for c in w], n_neighbors=min(N_NEIGH, len(nr.ids) - 1))))
        else: out.update(zip(w, allnr.recommend([rows_of[c] for c in w], n_neighbors=N_NEIGH)))  # small group -> use everyone
    return [out[c] for c in B]
allnr = NeighborRecommender(hist, ids, V, n_items)
recs = {"Site-wide most popular": [top(c, glob) for c in B],
        "Popular within region (4 US regions)": [top(c, reg_pop(c)) for c in B],
        "Popular within state": [top(c, state_pop(c)) for c in B],
        "Popular within segment x region": [top(c, segreg_pop(c)) for c in B],
        "Neighbour CF, all customers": list(allnr.recommend([rows_of[c] for c in B], n_neighbors=N_NEIGH)),
        "Neighbour CF, same region only": cf_within(region)}
H = {n: np.array([len(set(r) & test[c]) > 0 for r, c in zip(rs, B)]) for n, rs in recs.items()}
base = H["Site-wide most popular"]; bs = np.random.default_rng(1).integers(0, len(B), (2000, len(B))); rows = []
for n, h in H.items():
    dif = (h[bs].mean(1) - base[bs].mean(1)) * 100
    rows.append({"method": n, "hit_rate@10_%": 100 * h.mean(), "diff_vs_site-wide_pts": 100 * (h.mean() - base.mean()), "95%_CI_low": np.percentile(dif, 2.5), "95%_CI_high": np.percentile(dif, 97.5)})
res = pd.DataFrame(rows).set_index("method").round(2); print(res.to_string()); res.to_csv(O + "region_eval.csv")
sz = pd.DataFrame({"customers (all eval)": region.value_counts(), "customers (test half)": region.reindex(B).value_counts()}).fillna(0).astype(int); sz.to_csv(O + "region_sizes.csv"); print(sz)
# does each region actually have different top items?  overlap of region top-10 with global top-10
ov = {r: len(set(rank_of(list(region.index[region == r]))[:10]) & set(glob[:10])) for r in region.unique()}; print("overlap of region top-10 with site-wide top-10:", ov)
json.dump(ov, open(O + "region_overlap.json", "w"))
