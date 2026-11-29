"""One identical test half, all methods, plus the two segment options. Segments use ONLY each customer's history up to their own cutoff.
Run: uv run --no-project --with pandas,faiss-cpu,pyarrow,numpy,scipy python -I recs/compare.py"""
import sys, json; sys.path.insert(0, "recs"); sys.path.insert(0, "eda")
import numpy as np, pandas as pd
from recommend import split, recommend, cat, emb, K
from neighbors import NeighborRecommender, taste_vectors
from features import load
O = "recs/out/"; ORDER = ["Lapsing Light", "Occasional Big-Ticket", "Regular Mid-Basket", "Loyal High-Ticket", "Power Shoppers"]
hist, test, cut = split(with_dates=True); ids = sorted(hist); rng = np.random.default_rng(0); sh = [ids[i] for i in rng.permutation(len(ids))]
A, B = sh[: len(sh) // 2], sh[len(sh) // 2:]

# ---- segment per customer at their own cutoff (frozen 2018-20 RFM model, nearest centroid) ----
M = json.load(open("eda/out/model.json")); mu, sd, C = map(np.array, (M["mean"], M["std"], M["centroids"]))
segcut = {c: min(v, pd.Timestamp("2020-12-31")) for c, v in cut.items()}  # = the Dec-2020 segments from the deck; earlier cutoff if the customer's history ends sooner (no leakage)
d = load(); d = d[d.CustomerID.isin(cut)]; d = d[d.Date <= d.CustomerID.map(segcut)]
g = d.groupby("CustomerID"); f = pd.DataFrame({"o": g.Date.nunique(), "s": g.Revenue.sum(), "last": g.Date.max()}).reindex(ids)
X = np.c_[np.log1p(f.o), np.log1p(f.s / f.o.clip(lower=1)), np.log1p((pd.Series(segcut).reindex(ids) - f["last"]).dt.days)]
seg = pd.Series(np.array(M["names"])[((((X - mu) / sd)[:, None] - C[None]) ** 2).sum(-1).argmin(1)], index=ids)
print("segment sizes in eval set:\n", seg.value_counts().reindex(ORDER).to_string())

rows_of = {c: n for n, c in enumerate(ids)}; n_items = len(cat)
cnt = np.bincount(np.concatenate([hist[c] for c in ids]), minlength=n_items); pop_logw = np.log1p(cnt) / np.log1p(cnt.max())
def popular_from(c_ids):
    cn = np.bincount(np.concatenate([hist[c] for c in c_ids]), minlength=n_items); return np.argsort(-cn)[:3000]
def pop_recs(c, rank):
    own = set(hist[c]); return [i for i in rank if i not in own][:K]
glob_rank = popular_from(ids); seg_rank = {s: popular_from(seg.index[seg == s]) for s in ORDER if (seg == s).any()}

def hits(recs, who):  # per-customer hit / recall arrays
    return (np.array([len(set(r) & test[c]) > 0 for r, c in zip(recs, who)]), np.array([len(set(r) & test[c]) / len(test[c]) for r, c in zip(recs, who)]))

V = taste_vectors(hist, ids, recent=20, decay=0.9)
glob_nr = NeighborRecommender(hist, ids, V, n_items)
seg_nr = {s: NeighborRecommender(hist, list(seg.index[seg == s]), V[[rows_of[c] for c in seg.index[seg == s]]], n_items) for s in ORDER}
def glob_cf(who, N): return glob_nr.recommend([rows_of[c] for c in who], n_neighbors=min(N, len(ids) - 1))
def seg_cf(who, N):
    out = {}
    for s in ORDER:
        w = [c for c in who if seg[c] == s]
        if w: nr = seg_nr[s]; r = nr.recommend([nr.ids.index(c) for c in w], n_neighbors=min(N, len(nr.ids) - 1)); out.update(zip(w, r))
    return [out[c] for c in who]
methods = {
 "Random catalog item": lambda who, p: [rng.choice(n_items, K, replace=False) for _ in who],
 "Site-wide most popular": lambda who, p: [pop_recs(c, glob_rank) for c in who],
 "Item-embedding profile (own history)": lambda who, p: [recommend(hist[c]) for c in who],
 "Item-embedding + popularity blend": lambda who, p: [recommend(hist[c], pop_logw, p) for c in who],
 "Neighbour CF, all customers": lambda who, p: glob_cf(who, p),
 "Popular within own segment": lambda who, p: [pop_recs(c, seg_rank[seg[c]]) for c in who],
 "Neighbour CF, same segment only": lambda who, p: seg_cf(who, p),
}
grids = {"Item-embedding + popularity blend": [.5, 1, 2], "Neighbour CF, all customers": [20, 100, 500, 1500], "Neighbour CF, same segment only": [20, 100, 500, 1500]}
H, R, chosen = {}, {}, {}
for name, fn in methods.items():
    p = None
    if name in grids:  # tune on A (hit rate), report on B
        sc = {q: hits(fn(A, q), A)[0].mean() for q in grids[name]}; p = max(sc, key=sc.get); print(name, "tuning on A:", {k: round(100 * v, 1) for k, v in sc.items()})
    H[name], R[name] = hits(fn(B, p), B); chosen[name] = p
base = H["Site-wide most popular"]; bs = np.random.default_rng(1).integers(0, len(B), (2000, len(B)))
rows = []
for n in methods:
    dif = (H[n][bs].mean(1) - base[bs].mean(1)) * 100
    rows.append({"method": n, "tuned_param": chosen[n], "hit_rate@10_%": 100 * H[n].mean(), "recall@10_%": 100 * R[n].mean(), "diff_vs_site-wide_pts": 100 * (H[n].mean() - base.mean()), "95%_CI_low": np.percentile(dif, 2.5), "95%_CI_high": np.percentile(dif, 97.5)})
res = pd.DataFrame(rows).set_index("method").round(2); print(res.to_string()); res.to_csv(O + "final_eval.csv")
bseg = seg.reindex(B).values
by = pd.DataFrame({n: [100 * H[n][bseg == s].mean() for s in ORDER] for n in ["Site-wide most popular", "Popular within own segment", "Neighbour CF, all customers", "Neighbour CF, same segment only"]}, index=ORDER).round(1)
by.insert(0, "customers_in_test_half", [int((bseg == s).sum()) for s in ORDER]); print(by.to_string()); by.to_csv(O + "final_eval_by_segment.csv")
json.dump({"customers_total": len(ids), "test_half": len(B), "tune_half": len(A)}, open(O + "final_meta.json", "w"))
