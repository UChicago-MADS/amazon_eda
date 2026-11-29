"""Per-customer split + FAISS content recommender + evaluation.
Run: uv run --no-project --with pandas,faiss-cpu,pyarrow,numpy python -I recs/recommend.py"""
import json, numpy as np, pandas as pd, faiss
O = "recs/out/"; RECENT, DECAY, K, HOLD, MIN_ITEMS = 20, 0.9, 10, 0.2, 10
index = faiss.read_index(O + "items.faiss"); emb = np.load(O + "item_emb.npy"); cat = pd.read_parquet(O + "catalog.parquet")
pos = {isbn: i for i, isbn in enumerate(cat.ProductISBN)}

def profile(item_idx):
    """Recency-weighted mean embedding of the customer's most recent items (item_idx ordered oldest -> newest)."""
    r = item_idx[-RECENT:]; w = DECAY ** np.arange(len(r))[::-1]
    v = (emb[r] * w[:, None]).sum(0); return v / np.linalg.norm(v)

def recommend(history_idx, pop_logw=None, alpha=0.0, k=K, depth=1000):
    """Top-k catalog items for one customer: FAISS nearest neighbours of the profile, minus items already bought, optionally nudged by popularity."""
    s, i = index.search(profile(history_idx)[None].astype("float32"), depth + len(history_idx))
    s, i = s[0], i[0]; own = set(history_idx); keep = [j for j, x in enumerate(i) if x not in own]
    s, i = s[keep], i[keep]
    if alpha: s = s + alpha * pop_logw[i]
    return i[np.argsort(-s)[:k]]

def split(with_dates=False):
    """Per-customer split. Returns (hist, test): hist[c] = array of item idx (oldest->newest), test[c] = set of held-out idx."""
    d = pd.read_csv("data/ecommerce_data.csv", usecols=["Date", "ProductISBN", "CustomerID"], parse_dates=["Date"]).dropna()
    d = d[(d.Date <= "2022-12-31") & d.ProductISBN.isin(pos)]
    first = d.groupby(["CustomerID", "ProductISBN"]).Date.min().reset_index().sort_values(["CustomerID", "Date"])  # one row per customer-item, ordered by first purchase
    first["idx"] = first.ProductISBN.map(pos)
    items = first.groupby("CustomerID").idx.agg(list); items = items[items.map(len) >= MIN_ITEMS]
    # --- split BY CUSTOMER: each customer's last 20% of newly-purchased items are held out; the rest is history ---
    hist, test = {}, {}
    for c, it in items.items():
        h = max(1, round(HOLD * len(it))); hist[c], test[c] = np.array(it[:-h]), set(it[-h:])
    if not with_dates: return hist, test
    dts = first.groupby("CustomerID").Date.agg(list)  # cutoff = first-purchase date of the newest history item
    return hist, test, {c: dts[c][len(hist[c]) - 1] for c in hist}

if __name__ == "__main__":
    hist, test = split(); items = pd.Series(hist)
    print("customers evaluated:", len(items), "| mean history items", np.mean([len(v) for v in hist.values()]).round(1), "| mean held-out", np.mean([len(v) for v in test.values()]).round(1))
    cnt = np.bincount(np.concatenate(list(hist.values())), minlength=len(cat))  # popularity from history portions only (no peeking at held-out)
    pop_logw = np.log1p(cnt) / np.log1p(cnt.max()); pop_rank = np.argsort(-cnt)[:2000]

    def popular(h, k=K):
        own = set(h); return [i for i in pop_rank if i not in own][:k]
    def score(recs_by_c, ids):
        hit = [len(set(recs_by_c[c]) & test[c]) > 0 for c in ids]; rec = [len(set(recs_by_c[c]) & test[c]) / len(test[c]) for c in ids]
        return 100 * np.mean(hit), 100 * np.mean(rec)
    ids = list(items.index); rng = np.random.default_rng(0); rng.shuffle(ids); A, B = ids[: len(ids) // 2], ids[len(ids) // 2:]  # A tunes alpha, B reports
    best = max([0, .1, .2, .5, 1, 2], key=lambda a: score({c: recommend(hist[c], pop_logw, a) for c in A}, A)[0])
    print("alpha chosen on half A:", best)
    rows = {}
    for name, fn in {"Site-wide most popular": lambda c: popular(hist[c]), "FAISS content (name embeddings)": lambda c: recommend(hist[c]),
                     f"FAISS content + popularity (alpha={best})": lambda c: recommend(hist[c], pop_logw, best),
                     "Random catalog item": lambda c: rng.choice(len(cat), K, replace=False)}.items():
        h, r = score({c: fn(c) for c in B}, B); rows[name] = {"hit_rate@10_%": h, "recall@10_%": r}
    res = pd.DataFrame(rows).T.round(2); print(res); res.to_csv(O + "eval.csv")
    json.dump({"customers_eval": len(items), "customers_report_half": len(B), "alpha": best}, open(O + "eval_meta.json", "w"))
    # --- examples ---
    ex = []
    for c in B[:3]:
        h = hist[c]; ex.append({"customer": c, "recent_purchases": [cat.ProductName[i][:70] for i in h[-5:]], "recommended": [cat.ProductName[i][:70] for i in recommend(h, pop_logw, best, 5)],
                                "actually_bought_next": [cat.ProductName[i][:70] for i in list(test[c])[:5]]})
    json.dump(ex, open(O + "examples.json", "w"), indent=1)
    for e in ex: print(json.dumps(e, indent=1))
