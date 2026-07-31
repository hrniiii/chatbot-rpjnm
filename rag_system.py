"""
rag_system.py - RAG System untuk RPJMN 2025-2029
"""

import os
import json
import numpy as np
import pandas as pd
import faiss
from sentence_transformers import SentenceTransformer, CrossEncoder
import ollama
from typing import List, Dict
import warnings
warnings.filterwarnings('ignore')

# ===== KONFIGURASI =====
EMBEDDING_DIR = "embeddings"
OUTPUT_DIR = "rag_results"
TOP_K_RETRIEVAL = 10
TOP_K_FINAL = 5
MODEL_NAME = "llama3.2"

os.makedirs(OUTPUT_DIR, exist_ok=True)

print("=" * 60)
print("🚀 TAHAP 4: RETRIEVAL-AUGMENTED GENERATION (RAG)")
print("=" * 60)

# ===== 1. LOAD EMBEDDING & METADATA =====
print("\n📂 1. Loading embedding dan metadata...")

# Load embedding
embedding_path = f"{EMBEDDING_DIR}/embeddings.npy"
embeddings = np.load(embedding_path)
print(f"   ✅ Embedding loaded: {embeddings.shape}")

# Load metadata
metadata_path = f"{EMBEDDING_DIR}/chunks_metadata.csv"
chunks_df = pd.read_csv(metadata_path)
print(f"   ✅ Metadata loaded: {len(chunks_df)} chunks")

# Ambil dimensi
dimension = embeddings.shape[1]
print(f"   📐 Dimensi embedding: {dimension}")

# ===== 2. BUILD FAISS INDEX =====
print("\n🔍 2. Membangun FAISS index...")

# Normalisasi (untuk cosine similarity)
embeddings_norm = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)

# Buat FAISS index
index = faiss.IndexFlatIP(dimension)
index.add(embeddings_norm.astype('float32'))
print(f"   ✅ FAISS index siap: {index.ntotal} vektor (dimensi {index.d})")

# ===== 3. LOAD MODEL EMBEDDING =====
print("\n🧠 3. Memuat model embedding...")

# Gunakan model yang SAMA dengan build_embeddings.py
MODEL_EMBEDDING = "intfloat/multilingual-e5-large"
embedding_model = SentenceTransformer(MODEL_EMBEDDING)
print(f"   ✅ Model embedding siap (dimensi: {embedding_model.get_sentence_embedding_dimension()})")

# ===== 4. LOAD RERANKER (Opsional) =====
print("\n🔄 4. Memuat CrossEncoder...")
try:
    reranker = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')
    print("   ✅ Reranker siap")
    USE_RERANKER = True
except:
    print("   ⚠️ Reranker gagal dimuat, menggunakan FAISS score")
    reranker = None
    USE_RERANKER = False

# ===== 5. FUNGSI RETRIEVAL =====
def retrieve(query: str, k: int = TOP_K_RETRIEVAL) -> List[Dict]:
    """Mencari k chunk paling relevan"""
    # Buat embedding query
    query_emb = embedding_model.encode([query], convert_to_numpy=True)
    query_emb_norm = query_emb / np.linalg.norm(query_emb, axis=1, keepdims=True)
    
    # Cari di FAISS
    scores, indices = index.search(query_emb_norm.astype('float32'), k)
    
    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx < len(chunks_df):
            chunk = chunks_df.iloc[idx]
            results.append({
                "chunk_id": int(chunk['chunk_id']),
                "page": int(chunk['page']),
                "file": chunk['file'],
                "text": chunk['text'],
                "faiss_score": float(score)
            })
    return results

def retrieve_with_rerank(query: str) -> List[Dict]:
    """Retrieve + rerank"""
    candidates = retrieve(query, k=TOP_K_RETRIEVAL)
    
    if not candidates:
        return []
    
    if USE_RERANKER and reranker is not None:
        pairs = [[query, c['text']] for c in candidates]
        rerank_scores = reranker.predict(pairs)
        for i, c in enumerate(candidates):
            c['rerank_score'] = float(rerank_scores[i])
        candidates.sort(key=lambda x: x['rerank_score'], reverse=True)
    else:
        candidates.sort(key=lambda x: x['faiss_score'], reverse=True)
    
    return candidates[:TOP_K_FINAL]

# ===== 6. FUNGSI GENERASI JAWABAN =====
def generate_answer(query: str, chunks: List[Dict]) -> Dict:
    """Generate jawaban dari chunks yang ditemukan"""
    if not chunks:
        return {
            "query": query,
            "answer": "Maaf, tidak ada dokumen relevan yang ditemukan.",
            "references": [],
            "retrieved_chunks": []
        }
    
    # Buat konteks
    context_parts = []
    for i, chunk in enumerate(chunks):
        context_parts.append(f"[{i+1}] Halaman {chunk['page']}: {chunk['text']}")
    context = "\n\n".join(context_parts)
    
    prompt = f"""Anda adalah asisten yang menjawab pertanyaan berdasarkan dokumen RPJMN 2025-2029.

Gunakan KONTEKS di bawah ini untuk menjawab pertanyaan.
Jika jawaban tidak ada dalam KONTEKS, katakan "Informasi tidak ditemukan."
Sebutkan nomor halaman sumber jawaban.

=== KONTEKS ===
{context}

=== PERTANYAAN ===
{query}

=== JAWABAN ===
"""
    
    try:
        response = ollama.chat(
            model=MODEL_NAME,
            messages=[{"role": "user", "content": prompt}]
        )
        answer = response['message']['content']
    except Exception as e:
        print(f"   ⚠️ Error Ollama: {e}")
        answer = "Maaf, terjadi kesalahan. Pastikan Ollama berjalan (ollama serve)."
    
    # Referensi
    references = []
    for chunk in chunks:
        ref = {
            "page": chunk['page'],
            "file": chunk['file'],
            "score": chunk.get('rerank_score', chunk.get('faiss_score', 0))
        }
        if not any(r['page'] == ref['page'] for r in references):
            references.append(ref)
    
    return {
        "query": query,
        "answer": answer,
        "references": references,
        "retrieved_chunks": chunks
    }

# ===== 7. TEST MODE =====
def test_rag():
    print("\n🧪 Running RAG Test...")
    
    queries = [
        "Apa target pertumbuhan ekonomi dalam RPJMN 2025-2029?",
        "Berapa target penurunan kemiskinan?",
        "Apa prioritas pembangunan di bidang pendidikan?",
    ]
    
    results = []
    for q in queries:
        print(f"\n📝 Pertanyaan: {q}")
        chunks = retrieve_with_rerank(q)
        
        if not chunks:
            print("   ❌ Tidak ada dokumen ditemukan.")
            continue
        
        print(f"   ✅ Ditemukan {len(chunks)} chunk")
        for c in chunks:
            print(f"      Halaman {c['page']} (skor: {c.get('rerank_score', c.get('faiss_score', 0)):.3f})")
        
        result = generate_answer(q, chunks)
        results.append(result)
        print(f"   💬 Jawaban: {result['answer'][:200]}...")
    
    # Simpan hasil
    with open(f"{OUTPUT_DIR}/test_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    print(f"\n✅ Hasil test disimpan di: {OUTPUT_DIR}/test_results.json")

# ===== 8. MAIN =====
if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("📋 Pilih mode:")
    print("   1. Test (otomatis)")
    print("   2. Chat (interaktif)")
    print("=" * 60)
    
    choice = input("\nPilih mode (1/2): ").strip()
    
    if choice == "2":
        # Chat mode (sederhana)
        print("\n💬 CHATBOT RPJMN (ketik 'quit' untuk keluar)")
        while True:
            q = input("\n❓ Anda: ").strip()
            if q.lower() in ['quit', 'exit', 'keluar']:
                break
            chunks = retrieve_with_rerank(q)
            result = generate_answer(q, chunks)
            print(f"\n💬 Jawaban:\n{result['answer']}")
            if result['references']:
                print("\n📚 Referensi:")
                for r in result['references']:
                    print(f"   Halaman {r['page']}")
    else:
        test_rag()