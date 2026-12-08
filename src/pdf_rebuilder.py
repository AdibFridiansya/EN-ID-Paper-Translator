"""Rekonstruksi PDF hasil terjemahan dengan mempertahankan layout, warna, kolom, dan gambar selektif."""

from __future__ import annotations

import html
import io
from typing import Callable, Dict, List, Optional, Tuple

import pymupdf as fitz  # PyMuPDF
from PIL import Image

from .config import AppConfig
from .models import BBox, DocumentAnalysis, FigureRegion, RGBTuple, SpanStyle, TextBlockItem


def _rgb_hex(rgb: RGBTuple) -> str:
    return f"#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}"


def _sample_bg_color_from_png(png_bytes: bytes, norm_box: List[float]) -> RGBTuple:
    """Mengambil warna dominan pinggiran box label pada gambar raster untuk masking yang mulus."""
    if not png_bytes:
        return (255, 255, 255)
    try:
        im = Image.open(io.BytesIO(png_bytes)).convert("RGB")
        w, h = im.size
        ymin, xmin, ymax, xmax = norm_box
        x0 = max(0, min(w - 1, int(xmin / 1000.0 * w)))
        y0 = max(0, min(h - 1, int(ymin / 1000.0 * h)))
        x1 = max(x0 + 1, min(w, int(xmax / 1000.0 * w)))
        y1 = max(y0 + 1, min(h, int(ymax / 1000.0 * h)))

        samples: List[Tuple[int, int, int]] = []
        for x in range(x0, x1, max(1, (x1 - x0) // 6)):
            samples.append(im.getpixel((x, y0)))
            samples.append(im.getpixel((x, y1 - 1)))
        for y in range(y0, y1, max(1, (y1 - y0) // 4)):
            samples.append(im.getpixel((x0, y)))
            samples.append(im.getpixel((x1 - 1, y)))
        if not samples:
            return (255, 255, 255)
        r = sum(p[0] for p in samples) // len(samples)
        g = sum(p[1] for p in samples) // len(samples)
        b = sum(p[2] for p in samples) // len(samples)
        return (r, g, b)
    except Exception:
        return (255, 255, 255)


def _build_block_html(block: TextBlockItem) -> str:
    """Membentuk HTML terformat untuk satu blok teks (mendukung run-in heading & alignment)."""
    text = block.effective_text().strip()
    st = block.primary_style

    # Tangani run-in heading (mis. "Rute Teknis A: Pendekatan ini...")
    if block.run_in_prefix and block.run_in_style and ":" in text:
        idx = text.find(":")
        if 1 <= idx <= 130:
            head = html.escape(text[: idx + 1])
            tail = html.escape(text[idx + 1 :])
            rs = block.run_in_style
            head_weight = "bold" if rs.is_bold else "normal"
            head_style = "italic" if rs.is_italic else "normal"
            head_span = (
                f'<span style="color:{_rgb_hex(rs.color_rgb)};'
                f'font-weight:{head_weight};font-style:{head_style};">{head}</span>'
            )
            body_html = f"{head_span}{tail}"
        else:
            body_html = html.escape(text)
    else:
        body_html = html.escape(text)

    body_html = body_html.replace("\n", "<br/>")
    font_weight = "bold" if st.is_bold else "normal"
    font_style = "italic" if st.is_italic else "normal"

    # Untuk banner atau heading kecil, jaga huruf kapital jika aslinya semua kapital
    return (
        f'<div style="color:{_rgb_hex(st.color_rgb)};'
        f'font-weight:{font_weight};font-style:{font_style};'
        f'text-align:{block.alignment};">{body_html}</div>'
    )


def _insert_fitted_html(
    page: fitz.Page,
    rect: fitz.Rect,
    block: TextBlockItem,
    min_scale: float = 0.74,
) -> None:
    """Menyisipkan HTML ke dalam rect dengan penyesuaian ukuran font otomatis agar tidak meluber."""
    st = block.primary_style
    font_family = '"Times New Roman", Georgia, serif' if st.is_serif else '"Segoe UI", Arial, Helvetica, sans-serif'
    html_str = _build_block_html(block)

    # Beri sedikit ruang napas di batas bawah untuk blok normal jika memungkinkan
    target_rect = fitz.Rect(rect)
    if block.role in ("body", "caption", "metadata"):
        target_rect.y1 += 2.5
        target_rect.x1 += 1.5

    # PyMuPDF insert_htmlbox mendukung parameter scale_low (0 = auto-scale hingga muat!)
    # Kita gunakan scale_low = min_scale, dan jika masih sempit, perluas sedikit rect atau turunkan scale_low.
    base_size = max(5.5, st.font_size)
    line_height = 1.16 if block.role in ("body", "metadata", "callout") else 1.12

    css = (
        f"body, div {{ font-family: {font_family}; font-size: {base_size:.2f}pt; "
        f"line-height: {line_height}; margin: 0; padding: 0; }}"
    )

    try:
        spare, scale = page.insert_htmlbox(target_rect, html_str, css=css, scale_low=min_scale)
        if spare < 0:
            # Coba satu kali lagi dengan scale_low lebih rendah agar tidak terpotong
            expanded = fitz.Rect(target_rect)
            expanded.y1 += 4.0
            page.insert_htmlbox(expanded, html_str, css=css, scale_low=0.55)
    except TypeError:
        # Fallback jika versi PyMuPDF tidak mendukung scale_low
        scale = 1.0
        while scale >= min_scale:
            fs = base_size * scale
            css_try = (
                f"body, div {{ font-family: {font_family}; font-size: {fs:.2f}pt; "
                f"line-height: {line_height}; margin: 0; padding: 0; }}"
            )
            res = page.insert_htmlbox(target_rect, html_str, css=css_try)
            spare = res[0] if isinstance(res, tuple) else res
            if spare >= 0:
                return
            scale -= 0.05
        # Render terakhir pada skala minimum
        fs = base_size * 0.65
        css_last = (
            f"body, div {{ font-family: {font_family}; font-size: {fs:.2f}pt; "
            f"line-height: {line_height}; margin: 0; padding: 0; }}"
        )
        page.insert_htmlbox(target_rect, html_str, css=css_last)


def rebuild_translated_pdf(
    analysis: DocumentAnalysis,
    output_path: str,
    config: AppConfig,
    raster_figure_overlays: Optional[Dict[str, List[Dict[str, object]]]] = None,
    progress_cb: Optional[Callable[[int, int, str], None]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
) -> str:
    """Membangun PDF output dari PDF sumber dengan mengganti teks secara presisi."""
    doc = fitz.open(analysis.source_path)
    try:
        total_pages = len(doc)
        raster_overlays = raster_figure_overlays or {}

        for page_idx in range(total_pages):
            if cancel_check and cancel_check():
                raise RuntimeError("Konversi dibatalkan oleh pengguna.")
            page = doc[page_idx]
            p_data = analysis.pages[page_idx]
            if progress_cb:
                progress_cb(page_idx, total_pages, f"Menyusun layout halaman {page_idx + 1}/{total_pages}...")

            fig_action_map = {f.figure_id: f.action for f in p_data.figures}
            keep_fig_rects = [fitz.Rect(f.bbox) for f in p_data.figures if f.action == "keep"]

            blocks_to_render: List[TextBlockItem] = []

            for blk in p_data.blocks:
                blk_rect = fitz.Rect(blk.bbox)
                if blk_rect.is_empty or blk_rect.width <= 1.0 or blk_rect.height <= 1.0:
                    continue

                # Watermark: hapus jika opsi aktif, dan jangan render ulang
                if blk.role == "watermark":
                    if config.remove_ieee_watermark:
                        page.add_redact_annot(blk_rect, fill=None)
                    continue

                # Referensi / skip lain: biarkan utuh tanpa redact
                if blk.skip_translation:
                    continue

                # Teks di dalam gambar: hanya redact & render ulang jika figure.action == "translate"
                if blk.inside_figure_id is not None:
                    if fig_action_map.get(blk.inside_figure_id, "keep") != "translate":
                        continue

                # Pengaman tambahan: jangan redact area yang masuk ke dalam gambar yang dipertahankan
                if blk.inside_figure_id is None and any(blk_rect.intersects(kr) and blk.role != "caption" for kr in keep_fig_rects):
                    blk_area = max(1.0, blk_rect.get_area())
                    skip_due_to_fig = False
                    for kr in keep_fig_rects:
                        inter = fitz.Rect(blk_rect).intersect(kr)
                        if not inter.is_empty and (inter.get_area() / blk_area) > 0.45:
                            skip_due_to_fig = True
                            break
                    if skip_due_to_fig:
                        continue

                # Redact teks lama saja, TANPA menutup kotak latar/garis/gambar
                page.add_redact_annot(blk_rect, fill=None)
                blocks_to_render.append(blk)

            # Terapkan redaksi hanya pada teks (pertahankan gambar & garis vektor!)
            page.apply_redactions(
                images=fitz.PDF_REDACT_IMAGE_NONE,
                graphics=fitz.PDF_REDACT_LINE_ART_NONE,
            )

            # Render ulang seluruh blok teks terjemahan di posisinya masing-masing
            for blk in blocks_to_render:
                _insert_fitted_html(
                    page=page,
                    rect=fitz.Rect(blk.bbox),
                    block=blk,
                    min_scale=config.min_font_scale,
                )

            # Tangani overlay untuk gambar raster yang secara eksplisit diset "translate"
            for fig in p_data.figures:
                if fig.action == "translate" and not fig.has_vector_text and fig.figure_id in raster_overlays:
                    fx0, fy0, fx1, fy1 = fig.bbox
                    fw = fx1 - fx0
                    fh = fy1 - fy0
                    if fw <= 2 or fh <= 2:
                        continue
                    for lbl in raster_overlays[fig.figure_id]:
                        box = lbl["box_2d"]  # [ymin, xmin, ymax, xmax] 0..1000
                        tr_text = str(lbl["translated"])
                        ymin, xmin, ymax, xmax = box
                        lrect = fitz.Rect(
                            fx0 + (xmin / 1000.0) * fw,
                            fy0 + (ymin / 1000.0) * fh,
                            fx0 + (xmax / 1000.0) * fw,
                            fy0 + (ymax / 1000.0) * fh,
                        )
                        if lrect.is_empty or lrect.width <= 2 or lrect.height <= 2:
                            continue
                        bg = _sample_bg_color_from_png(fig.thumbnail_png, box)
                        bg_float = (bg[0] / 255.0, bg[1] / 255.0, bg[2] / 255.0)
                        lum = 0.299 * bg[0] + 0.587 * bg[1] + 0.114 * bg[2]
                        txt_color = "#111111" if lum > 135 else "#ffffff"

                        page.draw_rect(lrect, color=bg_float, fill=bg_float)
                        font_sz = max(5.5, min(9.5, lrect.height * 0.72))
                        html_lbl = f'<div style="color:{txt_color};text-align:center;">{html.escape(tr_text)}</div>'
                        css_lbl = f'div {{ font-family: "Segoe UI", Arial, sans-serif; font-size: {font_sz:.2f}pt; line-height: 1.05; margin: 0; }}'
                        try:
                            page.insert_htmlbox(lrect, html_lbl, css=css_lbl, scale_low=0.55)
                        except TypeError:
                            page.insert_htmlbox(lrect, html_lbl, css=css_lbl)

        doc.save(output_path, garbage=4, deflate=True)
    finally:
        doc.close()

    if progress_cb:
        progress_cb(total_pages, total_pages, f"PDF berhasil disimpan ke {output_path}")
    return output_path
