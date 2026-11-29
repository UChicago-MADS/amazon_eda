"""Embed item names and build a FAISS index. Run: uv run --no-project --with pandas,faiss-cpu,sentence-transformers,pyarrow python -I recs/build_index.py"""
import numpy as np, pandas as pd, faiss
from sentence_transformers import SentenceTransformer
MIN_BUYERS = 3  # shortcut: items bought by <3 customers are not recommendable or embedded (876k items -> 91k); lower to widen coverage at embedding cost
d = pd.read_csv("data/ecommerce_data.csv", usecols=["Date", "ProductISBN", "ProductName", "CustomerID"], parse_dates=["Date"]).dropna()
d = d[d.Date <= "2022-12-31"]
buyers = d.drop_duplicates(["CustomerID", "ProductISBN"]).groupby("ProductISBN").size()
cat = d.groupby(["ProductISBN", "ProductName"]).size().reset_index(name="n").sort_values("n", ascending=False).drop_duplicates("ProductISBN")  # most common name per ISBN
cat = cat[cat.ProductISBN.isin(buyers[buyers >= MIN_BUYERS].index)].assign(buyers=lambda x: x.ProductISBN.map(buyers)).reset_index(drop=True)[["ProductISBN", "ProductName", "buyers"]]
print("catalog items:", len(cat))
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="mps"); model.max_seq_length = 64  # product titles are long; first ~64 tokens carry the product type
emb = model.encode(cat.ProductName.tolist(), batch_size=256, normalize_embeddings=True, show_progress_bar=False).astype("float32")
index = faiss.IndexFlatIP(emb.shape[1]); index.add(emb)  # exact cosine search (normalized vectors); 91k x 384 is tiny, no approximate index needed
faiss.write_index(index, "recs/out/items.faiss"); np.save("recs/out/item_emb.npy", emb); cat.to_parquet("recs/out/catalog.parquet")
print("index size", index.ntotal, "dim", emb.shape[1])
q = "Fire TV Stick 4K streaming device with Alexa Voice Remote"
s, i = index.search(model.encode([q], normalize_embeddings=True).astype("float32"), 6)
print("sanity:", q); [print(f"  {sc:.2f}  {cat.ProductName[j][:80]}") for sc, j in zip(s[0], i[0])]
