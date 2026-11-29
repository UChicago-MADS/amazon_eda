"""Cross-customer recommender: FAISS index over CUSTOMER taste vectors (mean of their item-name embeddings).
Recommend what a customer's nearest neighbours bought (history only) that they haven't.
Run: uv run --no-project --with pandas,faiss-cpu,pyarrow,numpy,scipy python -I recs/neighbors.py"""
import sys; sys.path.insert(0, "recs")
import json, itertools, numpy as np, pandas as pd, faiss, scipy.sparse as sp
from recommend import emb, cat, split, K
O = "recs/out/"

def taste_vectors(hist, ids, recent=None, decay=1.0):
    """Normalized (optionally recency-weighted) mean embedding per customer. recent=None -> whole history."""
    V = np.zeros((len(ids), emb.shape[1]), "float32")
    for n, c in enumerate(ids):
        r = hist[c][-recent:] if recent else hist[c]; w = decay ** np.arange(len(r))[::-1]
        v = (emb[r] * w[:, None]).sum(0); V[n] = v / np.linalg.norm(v)
    return V

class NeighborRecommender:
    def __init__(self, hist, ids, V, n_items):
        self.ids = list(ids); self.V = V; self.n_items = n_items
        self.cindex = faiss.IndexFlatIP(V.shape[1]); self.cindex.add(V)  # customer index: exact cosine search over taste vectors
        r = np.concatenate([[n] * len(hist[c]) for n, c in enumerate(self.ids)]); c_ = np.concatenate([hist[c] for c in self.ids])
        self.M = sp.csr_matrix((np.ones(len(r), "float32"), (r, c_)), shape=(len(ids), n_items))  # customer x item "has bought"
        self.pop = np.asarray(self.M.sum(0)).ravel()

    def scores(self, rows, n_neighbors=50, sim_power=1.0, beta=0.0):
        """Similarity-weighted votes of each customer's neighbours for every item; items they own are masked. beta>0 discounts blockbuster items."""
        s, nb = self.cindex.search(self.V[rows], n_neighbors + 1)
        W = np.zeros_like(s); keep = nb != np.array(rows)[:, None]  # drop self
        W = np.where(keep, np.clip(s, 0, None) ** sim_power, 0)
        Wm = sp.csr_matrix((W.ravel(), (np.repeat(np.arange(len(rows)), W.shape[1]), nb.ravel())), shape=(len(rows), len(self.ids)))
        S = (Wm @ self.M).toarray()
        if beta: S = S / np.maximum(self.pop, 1) ** beta
        S[self.M[rows].toarray() > 0] = -1  # never re-recommend owned items
        return S, nb

    def recommend(self, rows, k=K, **kw):
        S, _ = self.scores(rows, **kw); top = np.argpartition(-S, k, axis=1)[:, :k]
        return np.take_along_axis(top, np.argsort(-np.take_along_axis(S, top, 1), 1), 1)

if __name__ == "__main__":
    hist, test = split(); ids = list(hist); rng = np.random.default_rng(0); order = rng.permutation(len(ids))  # same seed/shuffle logic as recommend.py halves
    sh = [ids[i] for i in order]; A, B = sh[: len(sh) // 2], sh[len(sh) // 2:]
    def evaluate(rec, who, rows_of):
        recs = rec([rows_of[c] for c in who]); hit = [len(set(r) & test[c]) > 0 for r, c in zip(recs, who)]
        return 100 * np.mean(hit), 100 * np.mean([len(set(r) & test[c]) / len(test[c]) for r, c in zip(recs, who)])
    rows_of = {c: n for n, c in enumerate(ids)}
    out = {}
    for pname, kw in {"whole-history taste vector": dict(recent=None), "recent-20 taste vector": dict(recent=20, decay=0.9)}.items():
        nr = NeighborRecommender(hist, ids, taste_vectors(hist, ids, **kw), len(cat))
        grid = list(itertools.product([20, 100, 500], [0, 0.5, 1.0]))
        sc = {g: evaluate(lambda r, g=g: nr.recommend(r, n_neighbors=g[0], beta=g[1]), A, rows_of)[0] for g in grid}
        g = max(sc, key=sc.get); h, rc = evaluate(lambda r: nr.recommend(r, n_neighbors=g[0], beta=g[1]), B, rows_of)
        out[f"Neighbour CF, {pname} (N={g[0]}, beta={g[1]})"] = {"hit_rate@10_%": h, "recall@10_%": rc}; print(pname, "grid on A:", {k: round(v, 2) for k, v in sc.items()})
        if pname.startswith("recent"): best_nr, best_g = nr, g
    res = pd.DataFrame(out).T.round(2); print(res); res.to_csv(O + "eval_neighbors.csv")
    # example: who are my neighbours and what do they buy?
    c = B[0]; r = rows_of[c]; S, nb = best_nr.scores([r], n_neighbors=best_g[0], beta=best_g[1]); rec = best_nr.recommend([r], n_neighbors=best_g[0], beta=best_g[1])[0]
    print("example customer", c, "| neighbours:", [ids[j] for j in nb[0][1:6]])
    print(" recent:", [cat.ProductName[i][:60] for i in hist[c][-4:]]); print(" recs:  ", [cat.ProductName[i][:60] for i in rec[:5]]); print(" next:  ", [cat.ProductName[i][:60] for i in list(test[c])[:4]])
