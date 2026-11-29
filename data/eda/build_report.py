"""Builds eda/eda_report.html (self-contained). Run after eda.py: python3 eda/build_report.py"""
import base64, html, json, pandas as pd
O = "eda/out/"
img = lambda f, cap: f'<figure><img src="data:image/png;base64,{base64.b64encode(open(O+f,"rb").read()).decode()}"><figcaption>{cap}</figcaption></figure>'
raw = html.escape(open(O + "findings.txt").read())
tiles = [("1.86M", "purchase lines"), ("5,047", "customers"), ("4,902", "in 2018–20 train set"), ("98.9%", "of train customers still active 2021–22"),
         ("52%", "of revenue from top 10% of customers"), ("0.93", "corr(log orders, log spend)")]
T = "".join(f'<div class="tile"><b>{a}</b><span>{b}</span></div>' for a, b in tiles)
ka = pd.read_csv(O + "k_attempts.csv").round(3).rename(columns={"smallest_pct": "smallest %", "largest_pct": "largest %"})
ka_html = ka.to_html(index=False, float_format=lambda x: f"{x:.2f}".rstrip("0").rstrip("."))
sg = pd.read_csv(O + "train_segments.csv")
sg = sg.groupby("segment").agg(customers=("orders", "size"), median_orders=("orders", "median"), median_spend=("spend", "median"), median_recency_days=("recency", "median"))
sg["% of customers"] = (100 * sg.customers / sg.customers.sum()).round(1)
sg_html = sg.sort_values("median_orders").round(0).to_html()
ts = json.load(open(O + "transition_stats.json"))
tc = pd.read_csv(O + "transition_counts.csv", index_col=0); tp = pd.read_csv(O + "transition_pct.csv", index_col=0)
tc_html = tc.to_html(); tp_html = tp.to_html(float_format=lambda x: f"{x:.1f}%")
sh_html = pd.read_csv(O + "segment_share_2020_2022.csv", index_col=0).to_html(float_format=lambda x: f"{x:.1f}%")
p22_html = pd.read_csv(O + "profile_2022.csv", index_col=0).round(0).astype(int).to_html()
ms = json.load(open(O + "meaning_stats.json"))
rd = lambda n, **k: pd.read_csv(O + f"meaning_{n}.csv", index_col=0)
fm = lambda x: f"{x:,.1f}".rstrip("0").rstrip(".")
beh_html = rd("behavior").to_html(float_format=fm)
val_html = rd("value").to_html(float_format=fm)
hr_html = rd("hitrate").to_html(float_format=fm)
top_html = rd("top_items").to_html()
mix_html = rd("spend_mix").to_html(float_format=lambda x: f"{x:.1f}")
RO = "recs/out/"
def rimg(f, cap): return f'<figure><img src="data:image/png;base64,{base64.b64encode(open(RO+f,"rb").read()).decode()}"><figcaption>{cap}</figcaption></figure>'
fe = pd.read_csv(RO + "final_eval.csv", index_col=0); fe.index.name = "method"
fe_html = fe.rename(columns={"diff_vs_site-wide_pts": "diff vs site-wide (pts)", "95%_CI_low": "95% CI low", "95%_CI_high": "95% CI high", "tuned_param": "tuned param (alpha or # neighbours)"}).to_html(float_format=lambda x: f"{x:.2f}", na_rep="")
fs_html = pd.read_csv(RO + "final_eval_by_segment.csv", index_col=0).to_html(float_format=lambda x: f"{x:.1f}")
ex = json.load(open(RO + "examples.json"))[0]
ex_html = "<table><tr><th>Recent purchases</th><th>Item-embedding recs</th><th>Actually bought next</th></tr><tr>" + "".join("<td><ul>" + "".join(f"<li>{html.escape(x)}</li>" for x in ex[k]) + "</ul></td>" for k in ("recent_purchases", "recommended", "actually_bought_next")) + "</tr></table>"
rg_html = pd.read_csv(RO + "region_eval.csv", index_col=0).rename(columns={"diff_vs_site-wide_pts": "diff vs site-wide (pts)", "95%_CI_low": "95% CI low", "95%_CI_high": "95% CI high"}).to_html(float_format=lambda x: f"{x:.2f}")
page = f"""<!doctype html><meta charset=utf-8><title>E-commerce EDA</title>
<style>
body{{font:16px/1.5 system-ui,sans-serif;max-width:980px;margin:2rem auto;padding:0 1rem;color:#222}}
h1,h2{{margin-top:2rem}} .tiles{{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}}
.tile{{background:#f3f6fa;border-radius:8px;padding:14px}} .tile b{{display:block;font-size:1.8rem}} .tile span{{color:#555;font-size:.9rem}}
figure{{margin:1rem 0}} img{{max-width:100%}} figcaption{{color:#555;font-size:.9rem}}
.warn{{background:#fff6e5;border-left:4px solid #e8a317;padding:.5rem 1rem}} pre{{background:#f6f6f6;padding:1rem;overflow:auto;font-size:12px}}
</style>
<h1>E-commerce purchase data: EDA</h1>
<p>1,860,818 purchase lines, 5,047 customers, Jan 2018 – 2022 (plus stray 2023–24 rows). Train window = 2018–2020; test = 2021–2022.</p>
<div class=tiles>{T}</div>

<h2>1. Growth is real, but new-customer inflow is tiny</h2>
{img("monthly.png","Monthly revenue and active customers. Red line = end of train window (Dec 2020). The last-month drop in Dec 2022 looks like truncation, so treat it with care.")}
<ul><li>Revenue: $7.8M (2018) → $13.4M (2021) → $13.0M (2022); revenue per active customer $1.8k → $2.7k.</li>
<li>Almost all 4,301 "new in 2018" customers are an artifact of the data window starting 2018. Real new customers: 388 (2019), 213 (2020), 109 (2021), 35 (2022).</li>
<li>98.9% of train customers purchase again in 2021–22, so churn is almost absent. Expect segmentation to separate activity level, not churn.</li></ul>

<h2>2. Customers are high-frequency and heavily skewed</h2>
{img("customer_dists.png","Train-customer distributions on log scale.")}
<ul><li>Median customer: 55 orders, $2.7k spend; only 1.6% bought once.</li>
<li>Skew means log-transform or rank features before k-means.</li>
<li>Orders and spend are 0.93 correlated (log), so using both in clustering double counts. Add average order value or product-mix features.</li></ul>
{img("pareto.png","Revenue concentration: top 10% of customers = 52% of train revenue, top 1% = 28%.")}

<h2>3. Product mix is diffuse, which leaves room for personalization</h2>
{img("categories.png","Top 15 categories by revenue cover only ~24% of revenue.")}
<ul><li>The current "best seller" (Gift Card Balance Reload) reaches only 23% of customers; gift cards are 1.6% of revenue. This is the baseline segment recommendations must beat.</li>
<li>Per-customer category shares vary widely (std often larger than the mean), meaning customers differ in what they buy.</li></ul>

<h2>4. Geography</h2>
{img("states.png","Customers by delivery state, top 20. CA, FL, TX, NY, PA lead.")}
<p>2,751 customers ship to more than one state, so state is not a stable customer attribute.</p>

<h2>5. Data quality concerns</h2>
<div class=warn><ul>
<li><b>Out-of-range dates:</b> 40,409 rows after 2022-12-31 (mostly Jan–Mar 2023); exclude from train/test.</li>
<li><b>Duplicates:</b> 11,626 exact duplicate rows (0.6%): confirm with client whether real.</li>
<li><b>Missing:</b> ProductName / ProductCategory / DeliveryState ≈ 4.8% each; ~89k rows missing both name and category. ProductISBN 0.05%.</li>
<li><b>Product keys unreliable:</b> 1,871 categories (237 with &lt;10 rows); 27,560 ISBNs map to multiple names.</li>
<li><b>Outliers:</b> max quantity 339, max price $6,399; ~4,900 lines over $1,000; 5,640 lines at ≤$0.50.</li>
<li><b>Possible truncation</b> of Dec 2022 activity.</li></ul></div>

<h2>6. Implications for segmentation</h2>
<ul><li>Recency has little discriminating power (almost nobody churns). Lean on frequency, monetary value, and product mix.</li>
<li>Scoring rule must handle new/unseen customers with partial history (assign a "new" segment or default to lowest-activity bucket).</li>
<li>Use log or rank scaling, drop collinear features, group categories into ~10–15 families with an "Unknown" bucket.</li></ul>

<h2>7. Clustering attempts</h2>
<p>k-means (k = 3–8, 20 starts each) on standardized features as of 2020-12-31, train customers only. Two feature sets were tried: <b>RFM</b> (log orders, log average order value, log recency) and <b>RFM + mix</b> (RFM plus spend share in 8 top categories).</p>
{img("k_attempts.png","Silhouette, seed-to-seed stability, and smallest-segment size by k. Dashed line is the 2% minimum.")}
{ka_html}
<ul><li><b>RFM + mix fails the size rules at every k:</b> k=3 has a 0.2% segment; k=4 passes the 2% minimum (2.3%) but has a 60% segment (cap is 40%); k≥5 has segments of 1–2 customers. Stability is also lower (ARI 0.58–0.95).</li>
<li><b>RFM k=6–8</b> also yields a 0.4% segment and stability drops to 0.70–0.83.</li>
<li><b>RFM k=5 chosen:</b> ARI 0.97, silhouette 0.26, all segments 9–31%. k=3 breaks the 40% cap (largest segment 50.5%); k=4 is valid (14–36%) but merges high-ticket and mid-basket shoppers, so k=5 gives finer promotion targeting at little cost in stability. Product mix is used to describe segments, not build them.</li></ul>
<h3>Chosen segments (train, 4,902 customers)</h3>
{sg_html}

<h2>8. Stability: 2021–22 scoring and transition matrix</h2>
<p>The frozen 2018–20 model (no refit) scores every customer twice using lifetime history up to each date: Dec 31, 2020 and Dec 31, 2022. The brief says "Dec 21, 2022", which I read as Dec 31. New customers are the {ts["new_customers"]} who first purchased in 2021–22 (they have no 2020 segment, so they get their own row). One customer whose only purchases are dated 2024 is excluded.</p>
{img("transition.png","Transition matrix, row percentages with counts. Rows: segment at Dec 2020. Columns: segment at Dec 2022.")}
<h3>Counts</h3>{tc_html}<h3>Row %</h3>{tp_html}
<div class=tiles>
<div class=tile><b>{ts["same_segment_pct"]:.0f}%</b><span>stayed in same segment</span></div>
<div class=tile><b>{ts["stayed_or_adjacent_pct"]:.0f}%</b><span>stayed or moved one level</span></div>
<div class=tile><b>{ts["moved_up_pct"]:.0f}% / {ts["moved_down_pct"]:.0f}%</b><span>moved up / down</span></div></div>
<h3>Segment share over time (existing customers 2020; all customers 2022)</h3>{sh_html}
<h3>Segment profile at Dec 2022 (same model, 2022 history)</h3>{p22_html}
<ul>
<li><b>Segment sizes are stable:</b> every segment stays within 2–40% of customers in 2022 (smallest 4.9%, largest 32.3%), and no share moves more than ~4 points. Four of five are within about 2 points.</li>
<li><b>Individual customers move, mostly one step:</b> 59% stay put and 76% stay or move one level. Power Shoppers (70%) and Loyal High-Ticket (64%) are the stickiest; Lapsing Light (38%) is the least sticky.</li>
<li><b>Upward drift is partly mechanical:</b> features are lifetime totals, so frequency can only rise over two more years (25% moved up vs 15% down). Customers who go quiet drop mainly through recency, not frequency.</li>
<li><b>New customers</b> land mostly in the lower-activity segments (Lapsing Light, Occasional Big-Ticket, Regular Mid-Basket), 11% in Loyal High-Ticket and 6% in Power Shoppers, which is what you would expect with short history. They enter through the same single scoring rule.</li>
<li><b>Caveats:</b> this is one two-year window, and Dec 2022 may be truncated (see data quality). {ts["moved_more_than_one_pct"]:.0f}% of customers moved more than one level, which is not small. The biggest jumps are Regular Mid-Basket to Power Shoppers (26%) and Occasional Big-Ticket to Loyal High-Ticket (28%), the natural upsell candidates.</li></ul>

<h2>9. Are the segments conceptually meaningful?</h2>
<p>Segments are assigned as of Dec 31, 2020 (frozen model). Behavior is measured on 2018–20; <b>outcomes are measured on the 2021–22 holdout</b>, which the model never saw.</p>
<h3>Purchase behavior (2018–20)</h3>{beh_html}
<ul><li>Frequency and basket value clearly separate the groups: median orders range 6 to 150; average order value ranges $25 to $179.</li>
<li><b>Loyal High-Ticket</b> (19% of customers) places far fewer orders than Power Shoppers but each is ~4x larger ($179 vs $48). Together these two segments generate about 88% of revenue.</li></ul>

<h3>Forward value: what each segment spent in 2021–22</h3>
{img("meaning_value.png","Left: average annual spend in 2021–22 by Dec-2020 segment. Right: share of customers buying any top-5 item, segment list vs site-wide list.")}
{val_html}
<ul><li>Spend is strongly ordered by segment: the average customer spends ~$390/yr in Lapsing Light vs ~$5,000/yr in Loyal High-Ticket and ~$4,000/yr in Power Shoppers.</li>
<li>Segment alone explains about {ms["eta2_log_fwd_spend"]*100:.0f}% of the variance in log forward spend (Kruskal-Wallis H = {ms["kruskal_H"]:,.0f}, p &lt; 0.001).</li>
<li>Loyal High-Ticket's mean ($10.0k) is far above its median ($4.0k), so a few very large customers drive that mean. Use medians when quoting typical value.</li>
<li><b>Naming caution:</b> "Lapsing Light" customers are not actually leaving. 74% were active in H2 2022, and they spent 3.7x more in 2021–22 (2 years) than in 2018–20 (3 years). They are a light-engagement group, so consider renaming it (e.g., "Light / Low-Engagement") before showing the CMO.</li></ul>

<h3>Product mix</h3>
{img("meaning_mix.png","Share of each segment that bought each top-12 category in 2018–20. Colour is lift vs all customers.")}
<ul><li><b>Mix differences are mostly about breadth, not taste:</b> the share of customers buying almost every category rises steadily from Lapsing Light to Power Shoppers (e.g., books 38% → 93%, batteries 7% → 64%).</li>
<li><b>Loyal High-Ticket has the most distinctive mix by spend:</b> 36% of its spend is in the top-12 categories (vs 10–15% for the others), concentrated in electronics and household (batteries, devices, speakers, toilet paper, medication each 3–4%).</li>
<li>Spend share for the other four segments is 85–90% "other / missing" (long tail), so category-level mix is hard to read for them.</li></ul>
<h4>Spend share by category, % (2018–20)</h4>{mix_html}

<h3>Do segment-specific recommendations beat the site-wide bestseller?</h3>
<p>Test: for each Dec-2020 segment, take its most-bought items in 2018–20 and measure what share of its customers bought any of them in 2021–22, versus the site-wide top items.</p>
{hr_html}{top_html}
<div class=warn><b>Honest read:</b> at the individual-item level, segment top lists barely beat the site-wide list (lift 0.94–1.18; no significance test run). The most-bought items are the same gift cards, Fire TV sticks and batteries in every segment. The data support segmenting by <b>value, intensity and basket size</b> (who to spend promotion budget on, which offers, and how aggressively), but do not yet support segment-specific <b>item</b> recommendations. That would need finer methods (category affinity or collaborative filtering within segment).</div>

<h2>10. Recommendation engine: FAISS over item-name embeddings</h2>
<h3>How it is built</h3>
<ol>
<li><b>Catalog:</b> 88,799 items bought by at least 3 customers (of 876k items, most bought once). Each item's most common name is embedded with <code>all-MiniLM-L6-v2</code> (384 dimensions, cosine similarity) and stored in an exact FAISS index.</li>
<li><b>Split by customer:</b> every customer's newly bought items are ordered by first-purchase date. The last 20% are held out and the rest is that customer's history. 4,562 customers with at least 10 catalog items are evaluated (avg ~100 history items, ~25 held out). Half of the customers tune settings and the other half (2,281) report the results.</li>
<li><b>Own-history recommender:</b> average the embeddings of the customer's 20 most recent items (newer weighted more), ask FAISS for the nearest items, and remove what they already own.</li>
<li><b>Cross-customer recommender:</b> a second FAISS index holds one <i>taste vector</i> per customer (the average of their item embeddings). For a customer we find the N most similar customers, add up the items those neighbours bought (weighted by similarity, history only), and drop items the customer already owns.</li></ol>
<h3>What we changed to improve performance</h3>
<table><tr><th>Step</th><th>Hit rate @10</th><th>What happened</th></tr>
<tr><td>1. Own-history item embeddings only</td><td>4.1%</td><td>Recommendations look sensible (similar groceries to groceries) but customers' next new purchases are mostly <i>different</i> items. About 10x random, a third of site-wide popular.</td></tr>
<tr><td>2. Blend in item popularity; widen the blend-weight search and deepen FAISS retrieval (300 → 1000 candidates)</td><td>5.7% → 6.3%</td><td>The first blend weight (0.2) sat at the edge of the search grid. Widening it to 1 and retrieving more candidates helped a little, but still far below popularity.</td></tr>
<tr><td>3. Switch from one customer's own items to <b>similar customers' items</b> (customer-taste FAISS index)</td><td>6.3% → 15.3%</td><td>The big gain. Using what other similar customers bought more than doubled the hit rate, taking it level with popularity.</td></tr>
<tr><td>4. Tune neighbours: 20 / 100 / 500 / 1,500</td><td>8.7% / 14.0% / 16.2% / 15.9% (tuning half)</td><td>More neighbours = better, which tells us the neighbours are converging on popular items.</td></tr>
<tr><td>5. Tried discounting blockbuster items (divide votes by item popularity)</td><td>1–12% vs 16% with no discount (tuning half; mild discount at 500 neighbours reached 10–12%)</td><td>Worse at every setting. Popular items are popular because many customers actually buy them. Dropped.</td></tr>
<tr><td>6. Taste vector from whole history vs last 20 items</td><td>14.9% vs 15.3%</td><td>No meaningful difference. Used last 20.</td></tr></table>
<p style="font-size:.9rem;color:#555">Rows 1–2 and 5 come from earlier runs and the tuning half, so treat them as directional. The final table below is the one to quote.</p>
<h3>Final comparison (test half of customers, same customers for every method)</h3>
{rimg("final_eval.png","Left: overall hit rate @10 (share of customers who bought at least one of 10 recommended items in the held-out period). Right: by Dec-2020 segment.")}
{fe_html}
<p>The 95% interval is a paired bootstrap on the difference vs site-wide most popular.</p>
<h3>Example (own-history recommender)</h3>{ex_html}

<h3>Comparing the two segment options</h3>
<p><b>Option A:</b> recommend the most popular items among customers in the same segment. <b>Option B:</b> keep the neighbour search, but only among customers in the same segment. Segments are the Dec-2020 segments from the deck (or earlier, if the customer's history ends sooner, so nothing from the held-out period leaks in).</p>
{fs_html}
<ul>
<li><b>Option A (popular within segment): 14.6% vs 14.5% site-wide.</b> The difference is +0.13 points, with an interval of -0.26 to +0.53, which is indistinguishable from zero. Every segment's popular list is mostly the same gift cards, Fire TV sticks and batteries.</li>
<li><b>Option B (neighbours within segment): 15.0%</b>, which is no better than neighbours across everyone (15.3%) and not clearly better than site-wide popular (+0.53, interval -0.09 to +1.14). Restricting to a segment shrinks the neighbour pool without making it more relevant.</li>
<li><b>Neither option beats site-wide popular in a way we can show.</b> The best method overall (neighbours across all customers, +0.75 points, interval +0.04 to +1.45) is only marginally above popular.</li>
<li><b>Where segments do matter:</b> how <i>predictable</i> a customer is. Hit rate rises from about 6% in Lapsing Light to about 20% in Power Shoppers for every method. Segments tell us who responds, not what to show them.</li></ul>
<div class=warn><b>Recommendation to the CTO:</b> use segments to decide <i>who</i> gets promotion budget and how aggressive offers are (value and behaviour differences are large, see section 9), and treat the item-level recommender as a separate, modest add-on. On this data, neither embeddings nor segment-specific popularity gives a reliable lift over the site-wide bestseller list. Do not promise a personalization lift on items yet.</div>
<h3>Does location help? (usage x where they live)</h3>
<p>Each customer's home state is the most common delivery state in their history (46 customers have none and go to "Other / unknown"). States are grouped into the four US Census regions. Groups under 30 customers fall back to the next broader list. Same test customers and same metric as above.</p>
{rg_html}
<ul><li><b>Region does not help.</b> Popular-within-region scores 14.4% vs 14.5% site-wide (-0.09 pts, interval -0.35 to +0.18). The four regions' top-10 items overlap 9–10 of 10 with the site-wide top-10, so regions buy essentially the same top items.</li>
<li><b>State is worse</b> (13.2%, -1.3 pts, interval -2.1 to -0.6). Small state groups make noisy popularity counts.</li>
<li><b>Combining usage and region</b> (segment x region) is also level with site-wide (14.4%), and neighbours within a region (14.8%) are no better than neighbours across everyone (15.3%).</li>
<li>Neither "how much they shop" nor "where they live" gives a reliable item-level lift on this data. Location may still matter for specific seasonal or regional products, which this test is too coarse to detect.</li></ul>

<h3>Caveats</h3>
<ul><li>Catalog excludes items bought by fewer than 3 customers, so the long tail is not covered.</li>
<li>Only items the customer had never bought before count as hits, so repeat purchases of staples are not credited to any method (this is the same for all methods).</li>
<li>Cutoffs differ by customer, so popularity and neighbour counts mix different calendar periods. A single global time cutoff is a cleaner test and a good next step.</li>
<li>Hit rate counts any one hit in 10; recall @10 stays about 1% for every method because customers have ~25 held-out items.</li>
<li>Lapsing Light has only 99 test customers, so its row is noisy. Segments here reflect Dec 2020 and may be stale for later purchases.</li></ul>

<h2>Appendix: full numeric output</h2><pre>{raw}</pre>""".replace("{ka_html}", ka_html).replace("{sg_html}", sg_html)
open("eda/eda_report.html", "w").write(page)
