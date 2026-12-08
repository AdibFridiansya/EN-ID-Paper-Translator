"""Pengujian integrasi: proteksi 100% Gambar, Tabel, Persamaan, render LaTeX inline, & tipografi template."""

import os
import sys
import time
from pathlib import Path

import pymupdf as fitz

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import AppConfig
from src.gemini_translator import ConversionCancelled, _parse_json_safe, _run_cancellable_call, translate_document
from src.models import DocumentAnalysis, PageLayoutData, TextBlockItem
from src.pdf_extractor import extract_document_layout
from src.pdf_rebuilder import rebuild_translated_pdf, render_inline_latex_to_html


def test_inline_latex_rendering() -> None:
    # Uji repair JSON dengan backslash LaTeX tunggal tak ter-escape
    raw_bad_json = '{"translations": [{"block_id": "b1", "text": "fase $\\Phi$ dan $\\Delta t$ serta $\\theta$"}]}'
    raw_unescaped = raw_bad_json.replace("\\\\", "\\")
    parsed = _parse_json_safe(raw_unescaped)
    assert parsed["translations"][0]["block_id"] == "b1"
    rendered_from_json = render_inline_latex_to_html(parsed["translations"][0]["text"])
    assert "Φ" in rendered_from_json and "Δ" in rendered_from_json and "θ" in rendered_from_json

    sample = r"Nilai offset Doppler $\Delta f$ pada sudut $\Phi = 0^\circ$ memenuhi $x_i = \alpha \cdot 2N + 1$ dengan daya $P_{tx}^2$."
    rendered = render_inline_latex_to_html(sample)
    assert "$" not in rendered, f"Masih ada simbol $ mentah: {rendered}"
    assert "\\Delta" not in rendered and "\\Phi" not in rendered and "\\alpha" not in rendered
    assert "Δ" in rendered and "Φ" in rendered and "α" in rendered and "°" in rendered
    assert "<sub>" in rendered and "<sup>" in rendered and "<i>" in rendered
    print("Inline LaTeX HTML & JSON escape repair PASSED!")


def test_preserve_figures_tables_equations_and_typography() -> None:
    out_dir = Path(__file__).resolve().parent / "_out"
    out_dir.mkdir(parents=True, exist_ok=True)
    src_pdf = str(out_dir / "sample_academic_v2.pdf")
    dst_pdf = str(out_dir / "sample_academic_v2_ID.pdf")

    doc = fitz.open()
    p1 = doc.new_page(width=595, height=842)
    # Banner kiri atas
    p1.draw_rect(fitz.Rect(30, 25, 290, 62), color=(0.53, 0.31, 0.19), fill=(0.53, 0.31, 0.19))
    p1.insert_textbox(fitz.Rect(36, 28, 285, 60), "6G NON-TERRESTRIAL NETWORKS", fontsize=10, color=(1, 1, 1))
    # Judul
    p1.insert_textbox(fitz.Rect(30, 75, 565, 108), "Direct-to-Smartphone for 6G NTN: Technical Routes", fontsize=16)
    # Paragraf prosa dengan variabel matematika
    p1.insert_textbox(
        fitz.Rect(30, 125, 280, 230),
        "ABSTRACT\nSatellite communication plays a crucial role in enhancing ubiquitous coverage with parameter N and phase Phi.",
        fontsize=9.5,
    )
    # Display Equation (HARUS tetap original!)
    p1.insert_textbox(fitz.Rect(30, 245, 280, 275), "y = Hx + n   (1)", fontsize=10, align=fitz.TEXT_ALIGN_CENTER)

    # Tabel bergaris di kolom kanan (HARUS tetap original, hanya caption diterjemahkan!)
    p1.insert_textbox(fitz.Rect(310, 125, 560, 145), "TABLE I. System Parameters.", fontsize=9)
    # Gambar grid tabel 3x2
    tx0, ty0, tx1, ty1 = 310, 150, 560, 235
    p1.draw_rect(fitz.Rect(tx0, ty0, tx1, ty1), color=(0, 0, 0), width=0.8)
    p1.draw_line((tx0, 178), (tx1, 178), color=(0, 0, 0), width=0.8)
    p1.draw_line((tx0, 206), (tx1, 206), color=(0, 0, 0), width=0.8)
    p1.draw_line((435, ty0), (435, ty1), color=(0, 0, 0), width=0.8)
    p1.insert_text((320, 168), "Parameter", fontsize=8.5)
    p1.insert_text((445, 168), "Value", fontsize=8.5)
    p1.insert_text((320, 196), "Altitude", fontsize=8.5)
    p1.insert_text((445, 196), "500 km", fontsize=8.5)
    p1.insert_text((320, 224), "Doppler", fontsize=8.5)
    p1.insert_text((445, 224), "48 kHz", fontsize=8.5)

    # Figure 1 dengan teks di dalam bingkai (HARUS tetap original 100%, hanya caption diterjemahkan!)
    p1.draw_rect(fitz.Rect(30, 310, 560, 440), color=(0.2, 0.2, 0.2))
    p1.draw_rect(fitz.Rect(60, 340, 220, 400), color=(0, 0, 0))
    p1.insert_textbox(fitz.Rect(65, 355, 215, 390), "Section I Introduction", fontsize=9, align=fitz.TEXT_ALIGN_CENTER)
    p1.insert_textbox(fitz.Rect(30, 448, 560, 468), "FIGURE 1. Structure and organization of the paper.", fontsize=8.5)

    # References (HARUS tetap original!)
    p1.insert_textbox(fitz.Rect(30, 500, 280, 520), "REFERENCES", fontsize=10, color=(0.53, 0.31, 0.19))
    p1.insert_textbox(fitz.Rect(30, 525, 280, 590), "[1] M. Giordani and M. Zorzi, \"Non-terrestrial networks in 6G,\" IEEE Netw., 2020.", fontsize=8)

    # Watermark
    p1.insert_text((60, 820), "Authorized licensed use limited to: Test Uni. Downloaded from IEEE Xplore. Restrictions apply.", fontsize=7)

    doc.save(src_pdf)
    doc.close()

    cfg = AppConfig()
    analysis = extract_document_layout(src_pdf, keep_references_original=True)
    p1_blocks = analysis.pages[0].blocks

    # Verifikasi proteksi di tahap ekstraksi
    eq_blocks = [b for b in p1_blocks if b.role == "equation_protected"]
    tbl_blocks = [b for b in p1_blocks if b.role == "table_protected"]
    fig_blocks = [b for b in p1_blocks if b.role == "figure_protected"]
    assert eq_blocks, "Equation tidak terdeteksi sebagai equation_protected!"
    assert tbl_blocks, "Isi tabel tidak terdeteksi sebagai table_protected!"
    assert fig_blocks, "Teks di dalam gambar tidak terdeteksi sebagai figure_protected!"

    # Simulasi terjemahan hanya pada blok yang tidak di-skip (termasuk inline LaTeX)
    for b in p1_blocks:
        if b.skip_translation:
            continue
        t = b.original_text
        if "Satellite communication" in t:
            b.translated_text = r"ABSTRAK Komunikasi satelit berperan penting meningkatkan ubiquitous coverage dengan parameter $N$ dan fase $\Phi$."
        elif "TABLE I." in t:
            b.translated_text = "TABEL I. Parameter Sistem."
        elif "FIGURE 1." in t:
            b.translated_text = "GAMBAR 1. Struktur dan organisasi paper."
        elif t.strip().upper() == "REFERENCES":
            b.translated_text = "REFERENSI"
        else:
            b.translated_text = t

    rebuild_translated_pdf(analysis, dst_pdf, cfg)
    assert os.path.exists(dst_pdf)

    with fitz.open(dst_pdf) as out_doc:
        full_text = " ".join(out_doc[0].get_text().split())

    assert "Authorized licensed use limited to" not in full_text, "Watermark tidak terhapus!"
    assert "y = Hx + n (1)" in full_text, f"Persamaan berubah! Text: {full_text}"
    assert "Altitude" in full_text and "500 km" in full_text, "Isi tabel berubah!"
    assert "Section I Introduction" in full_text, "Isi gambar berubah! Seharusnya tetap original!"
    assert "GAMBAR 1." in full_text and "TABEL I." in full_text
    assert "Φ" in full_text and "$" not in full_text, "Variabel LaTeX inline tidak ter-render rapi!"
    assert "Non-terrestrial networks in 6G" in full_text, "Referensi berubah!"
    print("Full protection (Figure + Table + Equation + Reference) & LaTeX pipeline PASSED!")


def test_instant_cancel() -> None:
    t0 = time.time()
    cancelled = False

    def slow_network_call() -> str:
        time.sleep(8.0)
        return "done"

    def check() -> bool:
        return (time.time() - t0) >= 0.25

    try:
        _run_cancellable_call(slow_network_call, check)
    except ConversionCancelled:
        cancelled = True
    elapsed = time.time() - t0
    assert cancelled, "Pembatalan tidak memicu ConversionCancelled!"
    assert elapsed < 0.7, f"Pembatalan terlalu lambat: {elapsed:.2f}s"
    print(f"Instant cancel test PASSED in {elapsed:.2f}s!")


def test_parallel_translation_speed() -> None:
    """Memastikan translate_document benar-benar mengeksekusi batch lintas halaman secara paralel."""
    pages = []
    for p in range(1, 5):
        blk = TextBlockItem(block_id=f"p{p}_b0", page_num=p, bbox=(10, 10, 200, 50), original_text=f"Paragraph {p}")
        pages.append(PageLayoutData(page_num=p, width=595, height=842, blocks=[blk]))
    analysis = DocumentAnalysis(source_path="dummy_parallel_test.pdf", total_pages=4, pages=pages)
    analysis.rebuild_lookups()
    cfg = AppConfig(provider="gemini")

    def fake_batch(**kwargs):
        time.sleep(0.6)
        return {b.block_id: f"Terjemahan {b.block_id}" for b in kwargs["blocks"]}

    t0 = time.time()
    translate_document("fake_key", analysis, cfg, max_workers=4, batch_fn=fake_batch)
    elapsed = time.time() - t0
    # Jika sekuensial = 4 * 0.6s = 2.4s; jika paralel 4 worker < 1.2s
    assert elapsed < 1.3, f"Terjemahan berjalan terlalu lambat/sekuensial: {elapsed:.2f}s"
    for p in range(1, 5):
        assert analysis.block_lookup[f"p{p}_b0"].translated_text == f"Terjemahan p{p}_b0"
    print(f"Parallel 4-page translation test PASSED in {elapsed:.2f}s (vs 2.40s sequential)!")


if __name__ == "__main__":
    test_inline_latex_rendering()
    test_instant_cancel()
    test_parallel_translation_speed()
    test_preserve_figures_tables_equations_and_typography()
