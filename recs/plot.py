import pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
O = "recs/out/"; r = pd.read_csv(O + "final_eval.csv", index_col=0); b = pd.read_csv(O + "final_eval_by_segment.csv", index_col=0)
fig, ax = plt.subplots(1, 2, figsize=(14, 4.8), gridspec_kw={"width_ratios": [1, 1.2]})
r["hit_rate@10_%"].iloc[::-1].plot.barh(ax=ax[0], color="#3b7dd8"); ax[0].set_title("Hit rate @10 (% of customers), test half"); ax[0].set_ylabel("")
for i, v in enumerate(r["hit_rate@10_%"].iloc[::-1]): ax[0].text(v + .2, i, f"{v:.1f}%", va="center", fontsize=9)
b.drop(columns="customers_in_test_half").plot.bar(ax=ax[1], width=.8); ax[1].set_title("Hit rate @10 by segment"); ax[1].tick_params(axis="x", rotation=25); ax[1].legend(fontsize=8)
plt.tight_layout(); plt.savefig(O + "final_eval.png", dpi=130)
