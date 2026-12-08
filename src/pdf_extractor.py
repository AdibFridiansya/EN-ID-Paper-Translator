"""Ekstraktor layout PDF multi-kolom, gaya tipografi, latar belakang kotak, dan area gambar."""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Tuple

import pymupdf as fitz  # PyMuPDF

from .models import (
    BBox,
    BlockRole,
    DocumentAnalysis,
    FigureRegion,
    PageLayoutData,
    RGBTuple,
    SpanStyle,
    TextBlockItem,
)

CAPTION_RE = re.compile(r"^\s*(FIGURE|FIG\.|GAMBAR)\s*\d+[\.\:\-]?", re.IGNORECASE)
WATERMARK_RE = re.compile(
    r"(Authorized licensed use limited to|Downloaded on .* from IEEE Xplore|Restrictions apply\.)",
    re.IGNORECASE,
)
REF_HEADING_RE = re.compile(r"^\s*(REFERENCES|REFERENSI)\s*$", re.IGNORECASE)
BIO_HEADING_RE = re.compile(r"^\s*(BIOGRAPHIES|BIOGRAFI|APPENDIX|LAMPIRAN)\s*$", re.IGNORECASE)


def _int_to_rgb(color_int: int) -> RGBTuple:
    r = (color_int >> 16) & 0xFF
    g = (color_int >> 8) & 0xFF
    b = color_int & 0xFF
    return (r, g, b)


def _float_rgb_to_int(rgb: Tuple[float, ...]) -> RGBTuple:
    if len(rgb) >= 3:
        return (
            max(0, min(255, int(round(rgb[0] * 255)))),
            max(0, min(255, int(round(rgb[1] * 255)))),
            max(0, min(255, int(round(rgb[2] * 255)))),
        )
    if len(rgb) == 1:
        v = max(0, min(255, int(round(rgb[0] * 255))))
        return (v, v, v)
    return (0, 0, 0)


def _rect_area(r: BBox) -> float:
    return max(0.0, r[2] - r[0]) * max(0.0, r[3] - r[1])


def _overlap_ratio(inner: BBox, outer: BBox) -> float:
    ix0 = max(inner[0], outer[0])
    iy0 = max(inner[1], outer[1])
    ix1 = min(inner[2], outer[2])
    iy1 = min(inner[3], outer[3])
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    area = _rect_area(inner)
    if area <= 0:
        return 0.0
    return ((ix1 - ix0) * (iy1 - iy0)) / area


def _merge_rects(rects: List[BBox], padding: float = 4.0) -> BBox:
    return (
        min(r[0] for r in rects) - padding,
        min(r[1] for r in rects) - padding,
        max(r[2] for r in rects) + padding,
        max(r[3] for r in rects) + padding,
    )


def _is_serif_font(font_name: str) -> bool:
    low = font_name.lower()
    sans_hints = ("sans", "arial", "calibri", "helvetica", "condensed", "cn", "boldcn", "roboto", "inter", "myriad", "frutiger")
    if any(h in low for h in sans_hints):
        return False
    return True


def _clean_hyphens(text: str) -> str:
    """Menggabungkan pemenggalan kata di akhir baris PDF (hyphenation)."""
    # Hapus soft-hyphen / replacement char bila ada
    text = text.replace("\u00ad", "").replace("\ufffd", "")
    # Gabung "commu-\nnication" -> "communication", tapi pertahankan istilah seperti "Direct-to-\nSmartphone"
    lines = [ln.rstrip() for ln in text.splitlines()]
    if not lines:
        return ""
    out: List[str] = []
    for i, ln in enumerate(lines):
        if i == 0:
            out.append(ln)
            continue
        prev = out[-1]
        if prev.endswith("-") and len(prev) >= 2 and prev[-2].isalpha() and ln and ln[0].islower():
            out[-1] = prev[:-1] + ln.lstrip()
        elif prev.endswith("-"):
            out[-1] = prev + ln.lstrip()
        else:
            out.append(ln)
    return " ".join(part.strip() for part in out if part.strip())


def _extract_filled_boxes(page: fitz.Page) -> List[Tuple[BBox, RGBTuple]]:
    """Mendeteksi kotak latar berwarna (banner, callout quote, dsb.)."""
    boxes: List[Tuple[BBox, RGBTuple]] = []
    try:
        drawings = page.get_drawings()
    except Exception:
        return boxes

    page_area = page.rect.width * page.rect.height
    for d in drawings:
        fill = d.get("fill")
        rect = d.get("rect")
        if not fill or not rect:
            continue
        r = (rect.x0, rect.y0, rect.x1, rect.y1)
        area = _rect_area(r)
        if area < 400 or area > page_area * 0.85:
            continue
        rgb = _float_rgb_to_int(fill)
        # Abaikan putih polos
        if rgb[0] > 245 and rgb[1] > 245 and rgb[2] > 245:
            continue
        boxes.append((r, rgb))
    return boxes


def _detect_visual_clusters(page: fitz.Page) -> List[Tuple[BBox, bool]]:
    """Mengembalikan daftar (bbox, is_raster) area gambar dan cluster grafik vektor."""
    candidates: List[Tuple[BBox, bool]] = []

    # 1. Raster images
    try:
        for img in page.get_image_info(xrefs=True):
            bbox = img.get("bbox")
            if not bbox:
                continue
            r = tuple(float(v) for v in bbox)
            w = r[2] - r[0]
            h = r[3] - r[1]
            # Abaikan ikon super kecil (seperti ikon ORCID 8x8 pt)
            if w < 30 or h < 30:
                continue
            candidates.append((r, True))
    except Exception:
        pass

    # 2. Vector drawing clusters (diagram, plot, bingkai grafik)
    try:
        clusters = page.cluster_drawings(x_tolerance=12, y_tolerance=12)
        for c in clusters:
            r = (float(c.x0), float(c.y0), float(c.x1), float(c.y1))
            w = r[2] - r[0]
            h = r[3] - r[1]
            # Abaikan garis horizontal/vertikal tipis atau kotak banner sempit
            if w < 60 or h < 55:
                continue
            # Abaikan jika itu kotak banner penuh lebar pendek di paling atas/bawah
            if h < 45 and r[1] < 80:
                continue
            candidates.append((r, False))
    except Exception:
        pass

    # Gabungkan kandidat yang saling tumpang tindih atau sangat berdekatan secara vertikal/horizontal
    merged: List[Tuple[BBox, bool]] = []
    for rect, is_rast in candidates:
        placed = False
        for idx, (m_rect, m_rast) in enumerate(merged):
            # Cek overlap atau jarak < 8pt
            exp = (m_rect[0] - 8, m_rect[1] - 8, m_rect[2] + 8, m_rect[3] + 8)
            if _overlap_ratio(rect, exp) > 0.05 or _overlap_ratio(exp, rect) > 0.05:
                merged[idx] = (_merge_rects([m_rect, rect], padding=0.0), m_rast or is_rast)
                placed = True
                break
        if not placed:
            merged.append((rect, is_rast))
    return merged


def _detect_columns(blocks: List[TextBlockItem], page_width: float) -> int:
    """Memperkirakan jumlah kolom utama (1, 2, atau 3) berdasarkan distribusi x0 blok isi."""
    narrow_centers: List[float] = []
    for b in blocks:
        if b.role in ("banner", "title", "authors", "footer", "watermark", "caption"):
            continue
        w = b.bbox[2] - b.bbox[0]
        if w < page_width * 0.42:
            narrow_centers.append((b.bbox[0] + b.bbox[2]) / 2.0)

    if len(narrow_centers) < 3:
        # Cek 2 kolom
        mid_narrow = [
            (b.bbox[0] + b.bbox[2]) / 2.0
            for b in blocks
            if b.role not in ("footer", "watermark") and (b.bbox[2] - b.bbox[0]) < page_width * 0.55
        ]
        if len(mid_narrow) >= 3:
            left = sum(1 for x in mid_narrow if x < page_width * 0.48)
            right = sum(1 for x in mid_narrow if x > page_width * 0.52)
            if left >= 1 and right >= 1:
                return 2
        return 1

    # Cek 3 kolom vs 2 kolom
    c1 = sum(1 for x in narrow_centers if x < page_width * 0.36)
    c2 = sum(1 for x in narrow_centers if page_width * 0.36 <= x <= page_width * 0.64)
    c3 = sum(1 for x in narrow_centers if x > page_width * 0.64)
    if c2 >= 2 and (c1 >= 1 or c3 >= 1):
        return 3
    if c1 >= 1 and c3 >= 1:
        return 2
    return 1


def _assign_reading_order(blocks: List[TextBlockItem], page_width: float, page_height: float) -> Tuple[List[TextBlockItem], int]:
    num_cols = _detect_columns(blocks, page_width)

    def sort_key(b: TextBlockItem) -> Tuple[int, int, float, float]:
        x0, y0, x1, y1 = b.bbox
        w = x1 - x0
        cx = (x0 + x1) / 2.0

        # Watermark & footer paling akhir
        if b.role == "watermark":
            return (9, 0, y0, x0)
        if b.role == "footer":
            return (8, 0, y0, x0)

        # Blok lebar penuh di atas (banner, judul, penulis)
        if y0 < page_height * 0.25 and w > page_width * 0.45:
            return (0, 0, y0, x0)

        # Gambar / caption tetap dekat posisinya, atau ikuti kolom jika sempit
        if w > page_width * 0.55:
            # Blok lebar (multi-kolom) di tengah halaman: urut berdasarkan y
            return (1 if y0 < page_height * 0.5 else 3, 0, y0, x0)

        if num_cols == 3:
            if cx < page_width * 0.36:
                col = 0
            elif cx <= page_width * 0.64:
                col = 1
            else:
                col = 2
        elif num_cols == 2:
            col = 0 if cx < page_width * 0.5 else 1
        else:
            col = 0

        b.column_index = col
        return (2, col, y0, x0)

    ordered = sorted(blocks, key=sort_key)
    return ordered, num_cols


def extract_document_layout(pdf_path: str, keep_references_original: bool = True) -> DocumentAnalysis:
    """Mengekstrak seluruh halaman, blok teks, gaya, dan region gambar dari PDF."""
    pages_data: List[PageLayoutData] = []
    in_references = False

    with fitz.open(pdf_path) as doc:
        if len(doc) == 0:
            raise ValueError("File PDF tidak memiliki halaman.")
        for page_idx in range(len(doc)):
            page = doc[page_idx]
            p_num = page_idx + 1
            pw, ph = float(page.rect.width), float(page.rect.height)

            filled_boxes = _extract_filled_boxes(page)
            visual_clusters = _detect_visual_clusters(page)

            text_dict = page.get_text("dict", flags=fitz.TEXTFLAGS_TEXT)
            raw_blocks: List[TextBlockItem] = []

            for b_idx, blk in enumerate(text_dict.get("blocks", [])):
                if blk.get("type") != 0:
                    continue
                lines = blk.get("lines", [])
                if not lines:
                    continue

                spans_flat = []
                line_texts = []
                for ln in lines:
                    ln_parts = []
                    for sp in ln.get("spans", []):
                        t = sp.get("text", "")
                        if t:
                            spans_flat.append(sp)
                            ln_parts.append(t)
                    if ln_parts:
                        line_texts.append("".join(ln_parts))

                raw_text = "\n".join(line_texts).strip()
                if not raw_text:
                    continue
                clean_text = _clean_hyphens(raw_text)
                if not clean_text:
                    continue

                bbox = tuple(float(v) for v in blk["bbox"])  # type: ignore

                # Hitung gaya dominan berdasarkan jumlah karakter
                style_counts: Dict[Tuple[str, float, bool, bool, RGBTuple], int] = {}
                for sp in spans_flat:
                    t = sp.get("text", "").strip()
                    if not t:
                        continue
                    fname = sp.get("font", "Times New Roman")
                    fsize = round(float(sp.get("size", 9.5)), 2)
                    flags = int(sp.get("flags", 0))
                    is_bold = bool(flags & 16) or ("bold" in fname.lower())
                    is_italic = bool(flags & 2) or ("italic" in fname.lower() or "oblique" in fname.lower())
                    col = _int_to_rgb(int(sp.get("color", 0)))
                    key = (fname, fsize, is_bold, is_italic, col)
                    style_counts[key] = style_counts.get(key, 0) + len(t)

                if style_counts:
                    dom_key = max(style_counts.items(), key=lambda x: x[1])[0]
                else:
                    dom_key = ("Times New Roman", 9.5, False, False, (0, 0, 0))

                primary_style = SpanStyle(
                    font_name=dom_key[0],
                    font_size=dom_key[1],
                    is_bold=dom_key[2],
                    is_italic=dom_key[3],
                    is_serif=_is_serif_font(dom_key[0]),
                    color_rgb=dom_key[4],
                )

                # Deteksi inline run-in heading (misal: "Technical Route A: This route...")
                run_in_prefix = ""
                run_in_style: Optional[SpanStyle] = None
                if len(spans_flat) >= 2:
                    first_sp = spans_flat[0]
                    first_col = _int_to_rgb(int(first_sp.get("color", 0)))
                    first_flags = int(first_sp.get("flags", 0))
                    first_bold = bool(first_flags & 16) or ("bold" in first_sp.get("font", "").lower())
                    first_italic = bool(first_flags & 2) or ("italic" in first_sp.get("font", "").lower())
                    if (first_col != primary_style.color_rgb) or (first_bold != primary_style.is_bold) or (first_italic != primary_style.is_italic):
                        # Kumpulkan semua span awal yang punya gaya yang sama hingga tanda ':'
                        prefix_parts = []
                        for sp in spans_flat:
                            sp_col = _int_to_rgb(int(sp.get("color", 0)))
                            sp_flags = int(sp.get("flags", 0))
                            sp_bold = bool(sp_flags & 16) or ("bold" in sp.get("font", "").lower())
                            sp_italic = bool(sp_flags & 2) or ("italic" in sp.get("font", "").lower())
                            if (sp_col, sp_bold, sp_italic) == (first_col, first_bold, first_italic):
                                prefix_parts.append(sp.get("text", ""))
                            else:
                                break
                        candidate_prefix = _clean_hyphens(" ".join(prefix_parts)).strip()
                        if candidate_prefix and len(candidate_prefix) < 120 and ":" in candidate_prefix and len(clean_text) > len(candidate_prefix) + 10:
                            run_in_prefix = candidate_prefix
                            run_in_style = SpanStyle(
                                font_name=first_sp.get("font", primary_style.font_name),
                                font_size=round(float(first_sp.get("size", primary_style.font_size)), 2),
                                is_bold=first_bold,
                                is_italic=first_italic,
                                is_serif=_is_serif_font(first_sp.get("font", "")),
                                color_rgb=first_col,
                            )

                # Cek apakah blok berada di dalam kotak latar berwarna
                bg_rgb: Optional[RGBTuple] = None
                enclosing_box: Optional[BBox] = None
                for box_rect, box_rgb in filled_boxes:
                    if _overlap_ratio(bbox, box_rect) >= 0.65:
                        bg_rgb = box_rgb
                        enclosing_box = box_rect
                        break

                # Tentukan role awal blok
                role: BlockRole = "body"
                alignment = "justify"
                skip_translation = False

                if WATERMARK_RE.search(clean_text):
                    role = "watermark"
                    skip_translation = True
                elif CAPTION_RE.match(clean_text):
                    role = "caption"
                    alignment = "left"
                elif bg_rgb is not None:
                    if bbox[1] < ph * 0.15:
                        role = "banner"
                        alignment = "left"
                    else:
                        role = "callout"
                        alignment = "center"
                elif (bbox[1] > ph * 0.91 or bbox[3] < ph * 0.06) and primary_style.font_size <= 9.0:
                    role = "footer"
                    alignment = "left"
                    # Nomor halaman murni tidak perlu diterjemahkan
                    if re.fullmatch(r"[\d\s]+", clean_text):
                        skip_translation = True
                elif primary_style.font_size >= 15.0 and p_num == 1 and bbox[1] < ph * 0.25:
                    role = "title"
                    alignment = "left"
                elif primary_style.font_size >= 10.5 and len(clean_text) < 110 and primary_style.color_rgb != (0, 0, 0):
                    role = "heading"
                    alignment = "left"
                elif len(clean_text) < 80 and (
                    clean_text.isupper() or primary_style.is_bold or primary_style.color_rgb != (0, 0, 0)
                ) and primary_style.font_size >= 9.0:
                    role = "heading"
                    alignment = "left"

                if role not in ("watermark", "caption", "banner", "callout"):
                    if p_num == 1 and bbox[0] < pw * 0.30 and bbox[1] > ph * 0.72 and primary_style.font_size <= 8.5:
                        role = "metadata"
                        alignment = "left"
                    if p_num == 1 and bbox[1] > ph * 0.85 and (bbox[2] - bbox[0]) > pw * 0.55 and primary_style.font_size <= 8.5:
                        role = "metadata"
                        alignment = "left"

                # Jika blok berada di dalam kotak berwarna (banner / callout), gabungkan jika berbagi enclosing_box yang sama
                if role in ("banner", "callout") and enclosing_box is not None:
                    padded_box: BBox = (
                        enclosing_box[0] + 5.0,
                        enclosing_box[1] + 4.0,
                        enclosing_box[2] - 5.0,
                        enclosing_box[3] - 4.0,
                    )
                    merged_into_prev = False
                    for prev in raw_blocks:
                        if prev.role == role and prev.bg_rgb == bg_rgb and _overlap_ratio(bbox, enclosing_box) >= 0.65 and _overlap_ratio(prev.bbox, enclosing_box) >= 0.65:
                            prev.original_text = f"{prev.original_text} {clean_text}".strip()
                            prev.bbox = padded_box
                            merged_into_prev = True
                            break
                    if merged_into_prev:
                        continue
                    bbox = padded_box  # type: ignore

                raw_blocks.append(
                    TextBlockItem(
                        block_id=f"p{p_num}_b{b_idx}",
                        page_num=p_num,
                        bbox=bbox,  # type: ignore
                        original_text=clean_text,
                        role=role,
                        primary_style=primary_style,
                        run_in_prefix=run_in_prefix,
                        run_in_style=run_in_style,
                        bg_rgb=bg_rgb,
                        alignment=alignment,
                        skip_translation=skip_translation,
                    )
                )

            # Hubungkan caption dengan area gambar/diagram
            figures: List[FigureRegion] = []
            used_clusters = set()
            caption_blocks = [b for b in raw_blocks if b.role == "caption"]

            for f_idx, cap in enumerate(caption_blocks):
                cx0, cy0, cx1, cy1 = cap.bbox
                best_cluster_idx: Optional[int] = None
                best_score = 1e9

                for c_idx, (cl_rect, is_rast) in enumerate(visual_clusters):
                    if c_idx in used_clusters:
                        continue
                    # Biasanya gambar berada di atas caption (cl_rect[3] <= cy0 + 25)
                    v_dist = cy0 - cl_rect[3]
                    if -20 <= v_dist <= 120:
                        # Cek overlap horizontal dengan lebar caption atau area kolom
                        h_overlap = min(cx1, cl_rect[2]) - max(cx0, cl_rect[0])
                        if h_overlap > 20 or (cl_rect[2] - cl_rect[0]) > pw * 0.45:
                            score = abs(v_dist)
                            if score < best_score:
                                best_score = score
                                best_cluster_idx = c_idx

                if best_cluster_idx is not None:
                    fig_rect, is_rast = visual_clusters[best_cluster_idx]
                    used_clusters.add(best_cluster_idx)
                else:
                    # Fallback: perkirakan area tepat di atas caption jika berupa diagram/plot tak tercluster
                    fig_rect = (max(20.0, cx0 - 10), max(30.0, cy0 - 180), min(pw - 20.0, cx1 + 10), max(35.0, cy0 - 4))
                    is_rast = False

                fig_id = f"p{p_num}_fig{f_idx + 1}"
                has_vec_text = False
                for b in raw_blocks:
                    if b.block_id == cap.block_id:
                        continue
                    if _overlap_ratio(b.bbox, fig_rect) >= 0.55:
                        b.inside_figure_id = fig_id
                        b.role = "figure_text"
                        b.alignment = "left"
                        has_vec_text = True

                # Render thumbnail gambar untuk pratinjau UI & klasifikasi Gemini Vision
                clip = fitz.Rect(fig_rect)
                clip.intersect(page.rect)
                thumb_bytes = b""
                if not clip.is_empty and clip.width > 10 and clip.height > 10:
                    pix = page.get_pixmap(clip=clip, dpi=140)
                    thumb_bytes = pix.tobytes("png")

                # Heuristik awal: jika ada cukup banyak vector text & bukan raster plot -> kandidat translate
                fig_region = FigureRegion(
                    figure_id=fig_id,
                    page_num=p_num,
                    bbox=fig_rect,
                    caption_block_id=cap.block_id,
                    caption_text=cap.original_text,
                    has_vector_text=has_vec_text,
                    is_raster=is_rast,
                    action="keep",
                    ai_reason="Default: pertahankan visual asli (hanya caption diterjemahkan).",
                    thumbnail_png=thumb_bytes,
                )
                figures.append(fig_region)

            ordered_blocks, num_cols = _assign_reading_order(raw_blocks, pw, ph)

            # Tandai blok referensi agar tidak diterjemahkan bila user mengaktifkan opsi
            for b in ordered_blocks:
                if b.role in ("heading", "body") and REF_HEADING_RE.match(b.original_text):
                    in_references = True
                    continue
                if b.role in ("heading", "body") and BIO_HEADING_RE.match(b.original_text):
                    in_references = False
                    continue
                if in_references and keep_references_original and b.role == "body":
                    b.role = "reference"
                    b.skip_translation = True

            pages_data.append(
                PageLayoutData(
                    page_num=p_num,
                    width=pw,
                    height=ph,
                    num_columns=num_cols,
                    blocks=ordered_blocks,
                    figures=figures,
                )
            )

    analysis = DocumentAnalysis(
        source_path=pdf_path,
        total_pages=len(pages_data),
        pages=pages_data,
    )
    analysis.rebuild_lookups()
    return analysis
