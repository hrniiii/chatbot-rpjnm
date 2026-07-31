"""
Klasifikasi tiap halaman RPJMN 2025-2029 ke 3 kategori:
- TABEL        : tabel data (indikator, target, kerangka regulasi, dsb)
- DIAGRAM      : diagram alur/infografis (kerangka pikir, ilustrasi, dsb)
- TEKS         : narasi kebijakan biasa

Pendekatan: gabungan 3 sinyal (heuristik, bukan ML) supaya cepat & bisa
divalidasi manual sebelum dipakai untuk pipeline ekstraksi sungguhan.
"""

import re
import json
from collections import defaultdict
import pdfplumber
from pypdf import PdfReader

PDF_PATH = "RPJMN Tahun 2025-2029.pdf"
IMAGES_LIST_PATH = "images_list.txt"

# ---------- Sinyal 1: kepadatan gambar tertanam per halaman ----------
def parse_images_per_page(path):
    per_page = defaultdict(lambda: {"count": 0, "large_count": 0, "max_area": 0})
    with open(path) as f:
        lines = f.readlines()
    # lewati 2 baris header
    for line in lines[2:]:
        parts = line.split()
        if len(parts) < 6 or not parts[0].isdigit():
            continue
        page = int(parts[0])
        try:
            width = int(parts[3])
            height = int(parts[4])
        except (ValueError, IndexError):
            continue
        area = width * height
        per_page[page]["count"] += 1
        per_page[page]["max_area"] = max(per_page[page]["max_area"], area)
        # "besar" didefinisikan >150x150px agar ikon kecil InDesign tidak dihitung
        if width > 150 and height > 150:
            per_page[page]["large_count"] += 1
    return per_page

# ---------- Sinyal 2: deteksi tabel via pdfplumber (text-strategy) ----------
def detect_table(page):
    try:
        tables = page.extract_tables(
            table_settings={
                "vertical_strategy": "text",
                "horizontal_strategy": "text",
                "min_words_vertical": 2,
                "min_words_horizontal": 1,
            }
        )
    except Exception:
        return 0, 0, 0

    # Hanya hitung tabel yang benar-benar multi-kolom (>=2 sel terisi
    # di minimal 2 baris) - menyaring false positive dari teks vertikal
    # (mis. judul cover yang tersusun 1 kata per baris).
    real_tables = []
    for t in tables:
        multi_col_rows = sum(
            1 for row in t if sum(1 for cell in row if cell and cell.strip()) >= 2
        )
        if multi_col_rows >= 2:
            real_tables.append(t)

    n_tables = len(real_tables)
    max_rows = max((len(t) for t in real_tables), default=0)
    max_multi_col_rows = max(
        (sum(1 for row in t if sum(1 for c in row if c and c.strip()) >= 2) for t in real_tables),
        default=0,
    )
    return n_tables, max_rows, max_multi_col_rows

# ---------- Sinyal 3: kata kunci penanda ----------
DIAGRAM_KEYWORDS = [
    "kerangka pikir", "ilustrasi", "digambarkan", "dituangkan dalam gambar",
    "infografis", "peta ", "dijabarkan pada gambar",
]
TABLE_KEYWORDS = [
    "tabel", "baseline", "target 20", "no  sasaran", "indikator",
]

def keyword_signal(text):
    t = text.lower()
    diagram_hits = sum(1 for k in DIAGRAM_KEYWORDS if k in t)
    table_hits = sum(1 for k in TABLE_KEYWORDS if k in t)
    return diagram_hits, table_hits

# ---------- Klasifikasi utama ----------
def classify():
    images_per_page = parse_images_per_page(IMAGES_LIST_PATH)
    reader = PdfReader(PDF_PATH)
    results = []

    with pdfplumber.open(PDF_PATH) as pdf:
        for i, (pp_page, pl_page) in enumerate(zip(reader.pages, pdf.pages), start=1):
            text = pp_page.extract_text() or ""
            n_tables, max_rows, max_multi_col_rows = detect_table(pl_page)
            diagram_kw, table_kw = keyword_signal(text)
            img_info = images_per_page.get(i, {"count": 0, "large_count": 0, "max_area": 0})

            # --- scoring sederhana ---
            table_score = 0
            diagram_score = 0

            # syarat lebih ketat: minimal 3 baris benar-benar multi-kolom
            if n_tables > 0 and max_multi_col_rows >= 3:
                table_score += 3
            table_score += table_kw

            if img_info["large_count"] >= 1:
                diagram_score += 2
            if img_info["count"] >= 15:  # banyak fragmen kecil = kemungkinan diagram vector kompleks
                diagram_score += 1
            diagram_score += diagram_kw

            if table_score == 0 and diagram_score == 0:
                category = "TEKS"
            elif table_score >= diagram_score:
                category = "TABEL"
            else:
                category = "DIAGRAM"

            results.append({
                "page": i,
                "kategori": category,
                "sinyal": {
                    "tabel_terdeteksi": n_tables,
                    "max_baris_tabel": max_rows,
                    "max_baris_multikolom": max_multi_col_rows,
                    "kata_kunci_tabel": table_kw,
                    "kata_kunci_diagram": diagram_kw,
                    "jumlah_gambar_tertanam": img_info["count"],
                    "gambar_besar_(>150px)": img_info["large_count"],
                },
                "skor": {"tabel": table_score, "diagram": diagram_score},
            })
    return results


if __name__ == "__main__":
    results = classify()
    with open("/tmp/klasifikasi_halaman.json", "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    # ringkasan
    summary = defaultdict(int)
    for r in results:
        summary[r["kategori"]] += 1
    print("=== RINGKASAN ===")
    for k, v in summary.items():
        print(f"{k}: {v} halaman")

    print("\n=== DETAIL PER HALAMAN ===")
    for r in results:
        print(f"Hal {r['page']:>3} | {r['kategori']:<8} | "
              f"tabel(n={r['sinyal']['tabel_terdeteksi']},baris_multikolom={r['sinyal']['max_baris_multikolom']}) | "
              f"img(total={r['sinyal']['jumlah_gambar_tertanam']},besar={r['sinyal']['gambar_besar_(>150px)']}) | "
              f"kw_tabel={r['sinyal']['kata_kunci_tabel']} kw_diagram={r['sinyal']['kata_kunci_diagram']}")
