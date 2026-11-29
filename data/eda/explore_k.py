import sys; sys.path.insert(0, "eda")
import numpy as np, pandas as pd
from features import *
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, adjusted_rand_score
df = load(); f = features(df, "2020-12-31", df[df.Date <= "2020-12-31"].CustomerID.unique())
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
rows = []
for name, cols in {"RFM": COLS[:3], "RFM+mix": COLS}.items():
    X = StandardScaler().fit_transform(f[cols])
    for k in range(3, 9):
        km = KMeans(k, n_init=20, random_state=0).fit(X)
        sz = np.bincount(km.labels_) / len(X)
        ari = np.mean([adjusted_rand_score(km.labels_, KMeans(k, n_init=5, random_state=s).fit(X).labels_) for s in range(1, 6)])
        rows.append(dict(features=name, k=k, silhouette=silhouette_score(X, km.labels_, sample_size=3000, random_state=0), seed_ARI=ari, smallest_pct=100*sz.min(), largest_pct=100*sz.max()))
        print(f"{name:8} k={k} sil={silhouette_score(X, km.labels_, sample_size=3000, random_state=0):.3f} seedARI={ari:.2f} sizes={np.round(np.sort(sz),3)}")
R = pd.DataFrame(rows); R.to_csv("eda/out/k_attempts.csv", index=False)
fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
for n, g in R.groupby("features", sort=False):
    ax[0].plot(g.k, g.silhouette, marker="o", label=n); ax[1].plot(g.k, g.seed_ARI, marker="o", label=n); ax[2].plot(g.k, g.smallest_pct, marker="o", label=n)
ax[0].set_title("Silhouette (higher = better separated)"); ax[1].set_title("Stability across random seeds (ARI)"); ax[2].set_title("Smallest segment, % of customers")
ax[2].axhline(2, color="r", ls="--"); ax[2].set_yscale("log"); ax[2].text(3, 2.2, "2% minimum", color="r")
for a in ax: a.set_xlabel("k"); a.legend()
plt.tight_layout(); plt.savefig("eda/out/k_attempts.png", dpi=130)
