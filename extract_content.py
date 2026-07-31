"""
extract_content.py
Tahap 1: Ekstraksi konten spesifik per kategori dari RPJMN 2025-2029

Tujuan:
- Membaca klasifikasi halaman dari klasifikasi_halaman.json
- Mengekstrak konten sesuai kategori (TABEL, DIAGRAM, TEKS)
- Menyimpan hasil ekstraksi dalam folder terstruktur
"""

import json
import os
from pathlib import Path
import pdfplumber
from PIL import Image
import io
import csv  # 🔥 PERBAIKAN: import csv di awal

# ===== KONFIGURASI =====
PDF_PATH = "RPJMN Tahun 2025-2029.pdf"
CLASSIFICATION_PATH = "klasifikasi_halaman.json"
OUTPUT_DIR = "extracted_content"

# Buat folder output
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(f"{OUTPUT_DIR}/teks", exist_ok=True)
os.makedirs(f"{OUTPUT_DIR}/tabel", exist_ok=True)
os.makedirs(f"{OUTPUT_DIR}/gambar", exist_ok=True)
os.makedirs(f"{OUTPUT_DIR}/metadata", exist_ok=True)


# ===== FUNGSI EKSTRAKSI =====

def extract_teks_murni(page, page_num):
    """Ekstrak teks narasi murni dari halaman"""
    teks = page.extract_text() or ""
    # Simpan ke file
    output_path = f"{OUTPUT_DIR}/teks/halaman_{page_num:03d}.txt"
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(teks)
    return {"halaman": page_num, "jenis": "TEKS", "panjang_teks": len(teks)}


def extract_tabel(page, page_num):
    """
    Ekstrak semua tabel dari halaman menggunakan pdfplumber
    🔥 PERBAIKAN: Filter tabel kosong dan tambahkan try-except
    """
    try:
        tables = page.extract_tables()
    except Exception as e:
        print(f"    ⚠️ Error ekstraksi tabel di halaman {page_num}: {e}")
        return {"halaman": page_num, "jenis": "TABEL", "jumlah_tabel": 0, "tabel": []}
    
    if not tables:
        return {"halaman": page_num, "jenis": "TABEL", "jumlah_tabel": 0, "tabel": []}
    
    table_data = []
    for i, table in enumerate(tables):
        # 🔥 PERBAIKAN: Lewati tabel yang tidak punya data (hanya header atau kosong)
        if not table or len(table) < 2:
            continue
            
        # 🔥 PERBAIKAN: Cek apakah ada data di dalam tabel (minimal 1 sel terisi)
        ada_data = False
        for row in table:
            for cell in row:
                if cell and str(cell).strip():
                    ada_data = True
                    break
            if ada_data:
                break
        
        if not ada_data:
            continue
        
        # Konversi tabel ke format yang lebih rapi
        table_clean = []
        for row in table:
            row_clean = [str(cell).strip() if cell else "" for cell in row]
            # Lewati baris yang semua kosong
            if any(row_clean):
                table_clean.append(row_clean)
        
        # 🔥 PERBAIKAN: Lewati jika setelah dibersihkan tidak ada data
        if not table_clean or len(table_clean) < 2:
            continue
        
        # Simpan tabel sebagai CSV
        csv_path = f"{OUTPUT_DIR}/tabel/halaman_{page_num:03d}_tabel_{i+1}.csv"
        with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerows(table_clean)
        
        table_data.append({
            "nomor": i+1,
            "baris": len(table_clean),
            "kolom": len(table_clean[0]) if table_clean else 0,
            "path_csv": csv_path
        })
    
    return {
        "halaman": page_num,
        "jenis": "TABEL",
        "jumlah_tabel": len(table_data),
        "tabel": table_data
    }


def extract_gambar(page, page_num):
    """
    Ekstrak gambar dari halaman (simpan sebagai file terpisah)
    Catatan: pdfplumber tidak bisa mengekstrak gambar langsung,
    sehingga kita menggunakan pendekatan dengan mengonversi halaman ke gambar
    """
    # Coba ekstrak gambar jika ada di pdfplumber
    images = page.images
    if not images:
        return {"halaman": page_num, "jenis": "DIAGRAM", "jumlah_gambar": 0}
    
    # Simpan informasi gambar ke file metadata
    image_info = []
    for i, img in enumerate(images):
        info = {
            "nomor": i+1,
            "x0": img.get("x0", 0),
            "y0": img.get("y0", 0),
            "width": img.get("width", 0),
            "height": img.get("height", 0),
        }
        image_info.append(info)
    
    # Simpan metadata gambar
    meta_path = f"{OUTPUT_DIR}/gambar/halaman_{page_num:03d}_metadata.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(image_info, f, indent=2)
    
    return {
        "halaman": page_num,
        "jenis": "DIAGRAM",
        "jumlah_gambar": len(images),
        "metadata_path": meta_path
    }


def extract_semua_teks(page, page_num):
    """
    Ekstrak semua teks dari halaman (termasuk teks di luar tabel/diagram)
    """
    teks_lengkap = page.extract_text() or ""
    teks_path = f"{OUTPUT_DIR}/teks/halaman_{page_num:03d}_lengkap.txt"
    with open(teks_path, "w", encoding="utf-8") as f:
        f.write(teks_lengkap)
    return teks_path


# ===== PROSES UTAMA =====

def main():
    # 1. Load klasifikasi
    print("📂 Loading klasifikasi halaman...")
    with open(CLASSIFICATION_PATH, "r", encoding="utf-8") as f:
        klasifikasi = json.load(f)
    
    # 2. Buka PDF
    print("📄 Membuka PDF...")
    with pdfplumber.open(PDF_PATH) as pdf:
        
        # 3. Ekstrak per halaman
        print("🚀 Memulai ekstraksi konten...")
        
        all_metadata = []
        
        for item in klasifikasi:
            page_num = item["page"]
            kategori = item["kategori"]
            
            # Ambil halaman (index mulai dari 0)
            page = pdf.pages[page_num - 1]
            
            # Ekstrak teks lengkap SEMUA halaman (narasi pendamping)
            teks_path = extract_semua_teks(page, page_num)
            
            # Ekstraksi berdasarkan kategori
            result = {
                "halaman": page_num,
                "kategori": kategori,
                "teks_lengkap_path": teks_path
            }
            
            if kategori == "TABEL":
                print(f"  📊 Halaman {page_num}: TABEL")
                tabel_result = extract_tabel(page, page_num)
                result.update(tabel_result)
                
            elif kategori == "DIAGRAM":
                print(f"  🖼️ Halaman {page_num}: DIAGRAM")
                gambar_result = extract_gambar(page, page_num)
                result.update(gambar_result)
                
            else:  # TEKS
                print(f"  📝 Halaman {page_num}: TEKS")
                teks_result = extract_teks_murni(page, page_num)
                result.update(teks_result)
            
            all_metadata.append(result)
        
        # 4. Simpan metadata keseluruhan
        metadata_path = f"{OUTPUT_DIR}/metadata/ekstraksi_metadata.json"
        with open(metadata_path, "w", encoding="utf-8") as f:
            json.dump(all_metadata, f, indent=2, ensure_ascii=False)
        
        print(f"\n✅ Ekstraksi selesai!")
        print(f"   📁 Hasil disimpan di folder: {OUTPUT_DIR}/")
        print(f"   📋 Metadata: {metadata_path}")

        # 5. Ringkasan
        from collections import Counter
        kategori_count = Counter([item["kategori"] for item in klasifikasi])
        print("\n=== RINGKASAN EKSTRAKSI ===")
        for k, v in kategori_count.items():
            print(f"  {k}: {v} halaman")


if __name__ == "__main__":
    main()