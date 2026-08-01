"""
app.py - Chatbot RPJMN 2025-2029 dengan Streamlit
"""

import os
import json
import numpy as np
import pandas as pd
import faiss
from sentence_transformers import SentenceTransformer
from groq import Groq
import streamlit as st
from typing import List, Dict
import warnings
warnings.filterwarnings('ignore')

# ===== KONFIGURASI =====
EMBEDDING_DIR = "embeddings"
TOP_K_RETRIEVAL = 10
TOP_K_FINAL = 5
MODEL_LLM = "llama-3.3-70b-versatile"  # model di Groq, gratis
MODEL_EMBEDDING = "intfloat/multilingual-e5-large"

# ===== GROQ CLIENT =====
# API key diambil dari Streamlit secrets, JANGAN ditulis langsung di kode
client = Groq(api_key=st.secrets["GROQ_API_KEY"])

# ===== LOAD SEMUA KOMPONEN =====
@st.cache_resource
def load_components():
    """Load semua komponen RAG (hanya sekali)"""
    # 1. Load embedding
    embeddings = np.load(f"{EMBEDDING_DIR}/embeddings.npy")
    
    # 2. Load metadata
    chunks_df = pd.read_csv(f"{EMBEDDING_DIR}/chunks_metadata.csv")
    
    # 3. Build FAISS index
    dimension = embeddings.shape[1]
    embeddings_norm = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)
    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings_norm.astype('float32'))
    
    # 4. Load model embedding
    embedding_model = SentenceTransformer(MODEL_EMBEDDING)
    
    return {
        "index": index,
        "chunks_df": chunks_df,
        "embedding_model": embedding_model,
        "dimension": dimension
    }

def retrieve(query: str, components: dict, k: int = TOP_K_RETRIEVAL) -> List[Dict]:
    """Cari chunk relevan"""
    index = components["index"]
    chunks_df = components["chunks_df"]
    embedding_model = components["embedding_model"]
    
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
                "page": int(chunk['page']),
                "text": chunk['text'],
                "score": float(score)
            })
    return results

def generate_answer(query: str, chunks: List[Dict]) -> Dict:
    """Generate jawaban dari chunks"""
    if not chunks:
        return {
            "answer": "Maaf, tidak ada dokumen relevan yang ditemukan.",
            "references": []
        }
    
    # Buat konteks
    context_parts = []
    for i, chunk in enumerate(chunks[:5]):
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
        response = client.chat.completions.create(
            model=MODEL_LLM,
            messages=[{"role": "user", "content": prompt}]
        )
        answer = response.choices[0].message.content
    except Exception as e:
        answer = f"Maaf, terjadi kesalahan: {e}"
    
    # Referensi
    references = []
    for chunk in chunks[:5]:
        ref = {"page": chunk['page'], "score": chunk['score']}
        if not any(r['page'] == ref['page'] for r in references):
            references.append(ref)
    
    return {
        "answer": answer,
        "references": references,
        "context_used": chunks[:5]
    }

# ===== STREAMLIT UI =====
st.set_page_config(
    page_title="Chatbot RPJMN 2025-2029",
    page_icon="📄",
    layout="wide"
)

st.title("📄 Chatbot RPJMN 2025-2029")
st.markdown("""
Tanyakan tentang **Rencana Pembangunan Jangka Menengah Nasional (RPJMN) 2025-2029**.
Sistem akan mencari dokumen relevan dan memberikan jawaban dengan referensi halaman.
""")

# Load komponen
with st.spinner("Memuat sistem RAG..."):
    components = load_components()
st.success("✅ Sistem siap!")

# Sidebar info
with st.sidebar:
    st.header("ℹ️ Informasi")
    st.write(f"**Total chunk:** {len(components['chunks_df'])}")
    st.write(f"**Dimensi embedding:** {components['dimension']}")
    st.write(f"**Model LLM:** {MODEL_LLM}")
    st.write(f"**Model Embedding:** {MODEL_EMBEDDING}")
    
    st.divider()
    st.header("📝 Contoh Pertanyaan")
    st.button("Apa target pertumbuhan ekonomi?", key="q1")
    st.button("Berapa target penurunan kemiskinan?", key="q2")
    st.button("Apa prioritas pembangunan di bidang pendidikan?", key="q3")

# State untuk history
if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "Halo! Silakan tanyakan tentang RPJMN 2025-2029."}
    ]

# Tampilkan history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Input
if prompt := st.chat_input("Tanyakan tentang RPJMN..."):
    # Tambahkan pertanyaan ke history
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    
    # Proses RAG
    with st.chat_message("assistant"):
        with st.spinner("🔍 Mencari dokumen..."):
            chunks = retrieve(prompt, components)
        
        if chunks:
            with st.spinner("💬 Menghasilkan jawaban..."):
                result = generate_answer(prompt, chunks)
            
            # Tampilkan jawaban
            st.markdown(result['answer'])
            
            # Tampilkan referensi
            if result['references']:
                st.write("---")
                st.write("📚 **Referensi:**")
                for ref in result['references']:
                    st.write(f"   - Halaman {ref['page']} (skor: {ref['score']:.3f})")
            
            # Simpan ke history
            st.session_state.messages.append({
                "role": "assistant",
                "content": result['answer'] + "\n\n📚 **Referensi:** " + ", ".join([f"Halaman {r['page']}" for r in result['references']])
            })
        else:
            st.markdown("Maaf, tidak ada dokumen relevan yang ditemukan.")
