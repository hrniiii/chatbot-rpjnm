# debug_faiss.py
import numpy as np
import pandas as pd
import faiss
from sentence_transformers import SentenceTransformer

# 1. Load embedding
embeddings = np.load('embeddings/embeddings.npy')
print(f"✅ Embedding shape: {embeddings.shape}")

# 2. Load metadata
chunks_df = pd.read_csv('embeddings/chunks_metadata.csv')
print(f"✅ Metadata: {len(chunks_df)} chunks")

# 3. Buat index
dim = embeddings.shape[1]
print(f"📐 Dimensi: {dim}")

# Normalisasi
emb_norm = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)

# Buat index
index = faiss.IndexFlatIP(dim)
index.add(emb_norm.astype('float32'))
print(f"✅ Index: {index.ntotal} vektor, dimensi {index.d}")

# 4. Buat query embedding dengan model yang SAMA
model_name = "intfloat/multilingual-e5-large"
print(f"\n🧠 Memuat model: {model_name}")
model = SentenceTransformer(model_name)

query = "Apa target pertumbuhan ekonomi dalam RPJMN 2025-2029?"
query_emb = model.encode([query], convert_to_numpy=True)
query_norm = query_emb / np.linalg.norm(query_emb, axis=1, keepdims=True)

print(f"📐 Query embedding shape: {query_norm.shape}")
print(f"📐 Query embedding dtype: {query_norm.dtype}")

# 5. Coba search
print("\n🔍 Mencoba search...")
try:
    scores, indices = index.search(query_norm.astype('float32'), 5)
    print(f"✅ Search berhasil!")
    print(f"   Scores: {scores}")
    print(f"   Indices: {indices}")
except Exception as e:
    print(f"❌ Error: {e}")