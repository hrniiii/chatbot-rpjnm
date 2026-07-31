"""
build_embeddings.py
Tahap 3: Representasi Semantik Dokumen (Embedding)

Tujuan:
- Load semua teks dari hasil ekstraksi
- Split teks menjadi chunks (potongan kecil)
- Buat embedding untuk setiap chunk menggunakan Sentence-BERT
- Simpan vektor + metadata untuk digunakan di Tahap 4 (RAG)
"""

import os
import json
import glob
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from tqdm import tqdm
import re
import warnings
warnings.filterwarnings('ignore')

# ===== KONFIGURASI =====
TEKS_DIR = "extracted_content/teks/"
OUTPUT_DIR = "embeddings"
CHUNK_SIZE = 300  # Jumlah kata per chunk
OVERLAP = 50       # Overlap antar chunk (agar konteks tidak terputus)

# Buat folder output
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("=" * 60)
print("🚀 TAHAP 3: REPRESENTASI SEMANTIK DOKUMEN")
print("=" * 60)

# ===== 1. LOAD SEMUA TEKS =====
print("\n📂 1. Loading semua teks...")

all_texts = []
for file_path in glob.glob(f"{TEKS_DIR}/*_lengkap.txt"):
    with open(file_path, "r", encoding="utf-8") as f:
        text = f.read().strip()
        if text:  # Hanya ambil yang tidak kosong
            # Ekstrak nomor halaman dari nama file
            match = re.search(r'halaman_(\d{3})', file_path)
            page_num = int(match.group(1)) if match else None
            
            all_texts.append({
                "file": os.path.basename(file_path),
                "page": page_num,
                "text": text,
                "length": len(text)
            })

print(f"   ✅ Berhasil memuat {len(all_texts)} file teks")
print(f"   Total karakter: {sum([t['length'] for t in all_texts]):,}")

# ===== 2. CHUNKING =====
print("\n📝 2. Membagi teks menjadi chunks...")

def split_text_into_chunks(text, chunk_size=CHUNK_SIZE, overlap=OVERLAP):
    """
    Membagi teks menjadi chunks dengan ukuran tertentu dan overlap
    """
    words = text.split()
    chunks = []
    
    for i in range(0, len(words), chunk_size - overlap):
        chunk_words = words[i:i + chunk_size]
        chunk_text = " ".join(chunk_words)
        chunks.append(chunk_text)
        
        # Jika sudah mencapai akhir teks
        if i + chunk_size >= len(words):
            break
    
    return chunks

all_chunks = []
chunk_id = 0

for item in tqdm(all_texts, desc="   Memproses teks"):
    chunks = split_text_into_chunks(item['text'])
    
    for chunk_text in chunks:
        all_chunks.append({
            "chunk_id": chunk_id,
            "page": item['page'],
            "file": item['file'],
            "text": chunk_text,
            "word_count": len(chunk_text.split())
        })
        chunk_id += 1

print(f"   ✅ Total chunks: {len(all_chunks)} chunk")
print(f"   Rata-rata kata per chunk: {sum([c['word_count'] for c in all_chunks]) / len(all_chunks):.0f} kata")

# ===== 3. BUAT EMBEDDING =====
print("\n🧠 3. Membuat embedding dengan Sentence-BERT...")

# Load model
print("   🔄 Memuat model 'all-MiniLM-L6-v2'...")
model = SentenceTransformer('intfloat/multilingual-e5-large')
print("   ✅ Model siap")

# Buat embedding untuk semua chunk
print("   🚀 Membuat embedding...")
chunk_texts = [chunk['text'] for chunk in all_chunks]
embeddings = model.encode(
    chunk_texts,
    show_progress_bar=True,
    batch_size=32,
    convert_to_numpy=True
)

print(f"   ✅ Embedding selesai!")
print(f"   📊 Dimensi embedding: {embeddings.shape}")

# ===== 4. SIMPAN HASIL =====
print("\n💾 4. Menyimpan hasil...")

# Simpan embedding sebagai .npy
embedding_path = f"{OUTPUT_DIR}/embeddings.npy"
np.save(embedding_path, embeddings)
print(f"   ✅ Embedding disimpan di: {embedding_path}")

# Simpan metadata chunks sebagai CSV
chunks_df = pd.DataFrame(all_chunks)
chunks_df.to_csv(f"{OUTPUT_DIR}/chunks_metadata.csv", index=False)
print(f"   ✅ Metadata chunks disimpan di: {OUTPUT_DIR}/chunks_metadata.csv")

# Simpan ringkasan
summary = {
    "total_files": len(all_texts),
    "total_chunks": len(all_chunks),
    "embedding_dim": embeddings.shape[1],
    "model_name": "all-MiniLM-L6-v2",
    "chunk_size": CHUNK_SIZE,
    "overlap": OVERLAP
}

with open(f"{OUTPUT_DIR}/embedding_summary.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2)

print(f"   ✅ Ringkasan disimpan di: {OUTPUT_DIR}/embedding_summary.json")

# ===== 5. RINGKASAN =====
print("\n" + "=" * 60)
print("📊 RINGKASAN TAHAP 3")
print("=" * 60)
print(f"   📁 Total file teks      : {len(all_texts)}")
print(f"   📝 Total chunks         : {len(all_chunks)}")
print(f"   🧠 Dimensi embedding   : {embeddings.shape[1]}")
print(f"   🤖 Model               : all-MiniLM-L6-v2")
print(f"   📂 Output folder        : {OUTPUT_DIR}/")
print("\n✅ Tahap 3 selesai! Siap lanjut ke Tahap 4 (RAG).")
print("=" * 60)