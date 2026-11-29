"""Fit RFM k-means on 2018-2020 only; save model; assign train customers. Run: uv run --no-project --with pandas,scikit-learn python -I eda/segment.py"""
import sys, json; sys.path.insert(0, "eda")
import numpy as np, pandas as pd
from features import *
from sklearn.cluster import KMeans
RFM = COLS[:3]; K = 5; ASOF = "2020-12-31"
# names assigned after inspecting centroids (cluster ids are stable with random_state=0)
NAME = {0: "Regular Mid-Basket", 1: "Loyal High-Ticket", 2: "Occasional Big-Ticket", 3: "Lapsing Light", 4: "Power Shoppers"}

def score(f, model):
    """Nearest-centroid on standardized RFM. Total function: any feature row (even all-zero / no history) gets exactly one segment."""
    X = (f[RFM].values - model["mean"]) / model["std"]
    d = ((X[:, None, :] - np.array(model["centroids"])[None]) ** 2).sum(-1)
    return pd.Series(np.array(model["names"])[d.argmin(1)], index=f.index, name="segment")

if __name__ == "__main__":
    df = load(); ids = df[df.Date <= ASOF].CustomerID.unique()
    f = features(df, ASOF, ids)
    mu, sd = f[RFM].mean().values, f[RFM].std(ddof=0).values
    km = KMeans(K, n_init=50, random_state=0).fit((f[RFM].values - mu) / sd)
    M = {"mean": mu, "std": sd, "centroids": km.cluster_centers_, "names": [NAME[i] for i in range(K)], "asof": ASOF}
    json.dump({k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in M.items()}, open("eda/out/model.json", "w"))
    f["segment"] = score(f, M)
    assert (f.segment.values == np.array([NAME[i] for i in km.labels_])).all()
    f.to_csv("eda/out/train_segments.csv")
    g = f.groupby("segment").agg(customers=("orders", "size"), orders=("orders", "median"), spend=("spend", "median"), recency_d=("recency", "median"))
    g["share"] = g.customers / len(f); print(g.round(3).sort_values("orders").to_string())
    assert g.share.between(.02, .40).all(), "segment size rule violated"
    # totality: a customer with zero history still gets exactly one segment
    print("no-history customer ->", score(features(df, ASOF, ["NEW_CUSTOMER"]), M).iloc[0])
