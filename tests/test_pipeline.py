"""Pengujian integrasi ekstraksi layout, gambar selektif, dan rebuild PDF tanpa memanggil API eksternal."""

import os
import sys
from pathlib import Path

import pymupdf as fitz

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import AppConfig
from src.pdf_extractor import extract_document_layout
from src.pdf_rebuilder import rebuild_translated_pdf


def test_redaction_preserves_bg() -> None:
    doc = fitz.open()
    p = doc.new_page()
    p.draw_rect(fitz.Rect(50, 50, 260, 120), color=(0.5, 0.2, 0.1), fill=(0.5, 0.2, 0.1))
    p.insert_text((60, 80), "Hello World Test", color=(1, 1, 1))
    p.add_redact_annot(fitz.Rect(55, 65, 200, 95), fill=False)
    p.apply_redactions(images=fitz.PDF_REDACT_IMAGE_NONE, graphics=fitz.PDF_REDACT_LINE_ART_NONE)
    res = p.insert_htmlbox(
        fitz.Rect(55, 65, 240, 115),
        '<div style="color:#ffffff;">Halo Dunia Uji Coba</div>',
        css="div{font-size:11pt;}",
        scale_low=0.75,
    )
    print("redaction fill=False -> drawings:", len(p.get_drawings()), "htmlbox:", res, "text:", p.get_text().strip())
    assert len(p.get_drawings()) >= 1, "Background rect hilang saat redaction!"
    assert "Halo Dunia" in p.get_text()
    assert "Hello World" not in p.get_text()


def test_multicolumn_ieee_like_pipeline() -> None:
    out_dir = Path(__file__).resolve().parent / "_out"
    out_dir.mkdir(parents=True, exist_ok=True)
    src_pdf = str(out_dir / "sample_ieee.pdf")
    dst_pdf = str(out_dir / "sample_ieee_ID.pdf")

    # Buat PDF sintetis 2 halaman menyerupai jurnal IEEE 3 kolom dengan banner, callout, diagram, & referensi
    doc = fitz.open()
    p1 = doc.new_page(width=595, height=842)
    # Banner kiri atas
    p1.draw_rect(fitz.Rect(30, 25, 290, 62), color=(0.53, 0.31, 0.19), fill=(0.53, 0.31, 0.19))
    p1.insert_textbox(fitz.Rect(36, 28, 285, 60), "6G NON-TERRESTRIAL NETWORKS FOR\nINTELLIGENT IoT SERVICES", fontsize=10, color=(1, 1, 1))
    # Judul
    p1.insert_textbox(fitz.Rect(30, 75, 565, 110), "Direct-to-Smartphone for 6G NTN: Technical Routes and Challenges", fontsize=16, color=(0, 0, 0))
    # 3 Kolom body
    p1.insert_textbox(fitz.Rect(30, 130, 195, 280), "ABSTRACT\nSatellite communication plays a crucial role in supplementing blind areas and enhancing ubiquitous coverage.", fontsize=9.5)
    p1.insert_textbox(fitz.Rect(210, 130, 380, 320), "INTRODUCTION\nThe emergence of 6G heralds a new era of intelligent interconnectivity of all entities.", fontsize=9.5)
    # Callout box di kolom 3
    p1.draw_rect(fitz.Rect(395, 130, 565, 200), color=(0.53, 0.31, 0.19), fill=(0.53, 0.31, 0.19))
    p1.insert_textbox(fitz.Rect(402, 138, 558, 195), "Second generation Direct-to-Smartphone technology provides broadband speeds.", fontsize=9, color=(1, 1, 1), align=fitz.TEXT_ALIGN_CENTER)
    # Watermark bawah
    p1.insert_text((60, 820), "Authorized licensed use limited to: Test University. Downloaded on July 24,2026 from IEEE Xplore. Restrictions apply.", fontsize=7, color=(0.4, 0.4, 0.4))

    # Halaman 2: Figure 1 (diagram teks) + Figure 2 (plot) + References
    p2 = doc.new_page(width=595, height=842)
    # Figure 1 frame + boxes
    p2.draw_rect(fitz.Rect(40, 40, 555, 240), color=(0.2, 0.2, 0.2))
    p2.draw_rect(fitz.Rect(60, 70, 180, 120), color=(0, 0, 0))
    p2.insert_textbox(fitz.Rect(65, 80, 175, 115), "Section I\nIntroduction", fontsize=9, align=fitz.TEXT_ALIGN_CENTER)
    p2.draw_rect(fitz.Rect(240, 70, 400, 120), color=(0, 0, 0))
    p2.insert_textbox(fitz.Rect(245, 80, 395, 115), "Section II\nTechnical Routes", fontsize=9, align=fitz.TEXT_ALIGN_CENTER)
    p2.insert_textbox(fitz.Rect(40, 246, 555, 266), "FIGURE 1. Structure and organization of the paper.", fontsize=8.5)

    # Figure 2 plot (keep original)
    p2.draw_rect(fitz.Rect(40, 300, 280, 460), color=(0, 0, 0))
    p2.draw_line((60, 430), (260, 330), color=(0, 0.4, 0.8), width=2)
    p2.insert_text((100, 445), "SNR (dB)", fontsize=8)
    p2.insert_textbox(fitz.Rect(40, 466, 280, 490), "FIGURE 2. Simulation results of RA detection performance.", fontsize=8.5)

    # References
    p2.insert_textbox(fitz.Rect(310, 300, 555, 320), "REFERENCES", fontsize=10, color=(0.53, 0.31, 0.19))
    p2.insert_textbox(fitz.Rect(310, 325, 555, 420), "[1] M. Giordani and M. Zorzi, \"Non-terrestrial networks in the 6G era,\" IEEE Netw., 2020.", fontsize=8)

    doc.save(src_pdf)
    doc.close()

    cfg = AppConfig()
    analysis = extract_document_layout(src_pdf, keep_references_original=True)
    assert analysis.total_pages == 2
    assert len(analysis.pages[1].figures) == 2

    # Set Figure 1 -> translate, Figure 2 -> keep
    analysis.pages[1].figures[0].action = "translate"
    analysis.pages[1].figures[1].action = "keep"

    # Simulasikan hasil terjemahan
    for p in analysis.pages:
        for b in p.blocks:
            if b.skip_translation:
                continue
            if b.inside_figure_id == analysis.pages[1].figures[1].figure_id:
                continue
            txt = b.original_text
            txt = txt.replace("ABSTRACT", "ABSTRAK").replace("INTRODUCTION", "PENDAHULUAN")
            txt = txt.replace("Section I", "Bagian I").replace("Section II", "Bagian II").replace("Technical Routes", "Rute Teknis")
            txt = txt.replace("FIGURE 1. Structure and organization of the paper.", "GAMBAR 1. Struktur dan organisasi paper.")
            txt = txt.replace("FIGURE 2. Simulation results of RA detection performance.", "GAMBAR 2. Hasil simulasi kinerja deteksi RA.")
            txt = txt.replace("Satellite communication plays a crucial role", "Komunikasi satelit memainkan peran penting")
            txt = txt.replace("REFERENCES", "REFERENSI")
            b.translated_text = txt

    rebuild_translated_pdf(analysis, dst_pdf, cfg)
    assert os.path.exists(dst_pdf)

    out_doc = fitz.open(dst_pdf)
    p1_text = " ".join(out_doc[0].get_text().split())
    p2_text = " ".join(out_doc[1].get_text().split())
    out_doc.close()

    assert "Authorized licensed use limited to" not in p1_text, "Watermark gagal dihapus!"
    assert "Komunikasi satelit memainkan peran penting" in p1_text
    assert "Bagian I" in p2_text, "Teks Figure 1 gagal diterjemahkan!"
    assert "SNR (dB)" in p2_text, "Label grafik Figure 2 seharusnya tetap dipertahankan!"
    assert "GAMBAR 2." in p2_text
    assert "Non-terrestrial networks in the 6G era" in p2_text, "Referensi seharusnya tetap asli!"
    print("Pipeline end-to-end test PASSED!")


if __name__ == "__main__":
    test_redaction_preserves_bg()
    test_multicolumn_ieee_like_pipeline()
