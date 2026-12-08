"""Ekstraktor layout PDF presisi: melindungi Gambar, Tabel, dan Persamaan asli serta mengukur tipografi persis."""

from __future__ import annotations

import re
from statistics import median
from typing import Callable, Dict, List, Optional, Tuple

import pymupdf as fitz  # PyMuPDF

from .models import (
    BBox,
    BlockRole,
    DocumentAnalysis,
    PageLayoutData,
    ProtectedRegion,
    RGBTuple,
    SpanStyle,
    TextBlockItem,
)

FIG_CAPTION_RE = re.compile(r"^\s*(FIGURE|FIG\.|GAMBAR)\s*\d+[\.\:\-]?", re.IGNORECASE)
TABLE_CAPTION_RE = re.compile(r"^\s*(TABLE|TABEL)\s*([IVXLCDM]+|\d+)[\.\:\-]?", re.IGNORECASE)
WATERMARK_RE = re.compile(
    r"(Authorized licensed use limited to|Downloaded on .* from IEEE Xplore|Restrictions apply\.)",
    re.IGNORECASE,
)
REF_HEADING_RE = re.compile(r"^\s*(REFERENCES|REFERENSI)\s*$", re.IGNORECASE)
BIO_HEADING_RE = re.compile(r"^\s*(BIOGRAPHIES|BIOGRAFI|APPENDIX|LAMPIRAN)\s*$", re.IGNORECASE)
EQ_NUM_RE = re.compile(r"^\s*\(\s*\d+[a-zA-Z]?\s*\)\s*$")
EQ_NUM_END_RE = re.compile(r"\(\s*\d+[a-zA-Z]?\s*\)\s*$")

MATH_FONT_HINTS = (
    "cmmi", "cmsy", "cmex", "cmr", "cambriamath", "stix", "mtex", "mtsyn",
    "symbol", "euclid", "math", "msam", "msbm", "eufm", "rsfs", "txsy", "pxsy",
)
MATH_SYMBOLS = set("=≠≈≤≥<>±×÷∑∫∬∮∏√∞∂∇∈∉⊂⊆∪∩∀∃⇒⇔→←↔∝∼≃≅≡·⊗⊕⊥∥∠°′″αβγδεζηθικλμνξπρστυφχψωΓΔΘΛΞΠΣΥΦΨΩ")
PROSE_STOPWORDS = {
    "the", "and", "of", "in", "to", "for", "with", "that", "this", "is", "are",
    "be", "as", "by", "from", "on", "at", "an", "or", "we", "our", "can", "where",
}


def _int_to_rgb(color_int: int) -> RGBTuple:
    return ((color_int >> 16) & 0xFF, (color_int >> 8) & 0xFF, color_int & 0xFF)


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
    return ((ix1 - ix0) * (iy1 - iy0)) / area if area > 0 else 0.0


def _merge_rects(rects: List[BBox], padding: float = 2.0) -> BBox:
    return (
        min(r[0] for r in rects) - padding,
        min(r[1] for r in rects) - padding,
        max(r[2] for r in rects) + padding,
        max(r[3] for r in rects) + padding,
    )


def _is_serif_font(font_name: str) -> bool:
    low = font_name.lower()
    sans_hints = (
        "sans", "arial", "calibri", "helvetica", "condensed", "cn", "boldcn",
        "roboto", "inter", "myriad", "frutiger", "futura", "avant", "gill", "segoe", "verdana",
    )
    return not any(h in low for h in sans_hints)


def _is_condensed_font(font_name: str) -> bool:
    low = font_name.lower()
    return any(h in low for h in ("cond", "narrow", "boldcn", "cn-", "-cn", "cnmt"))


def _clean_hyphens(text: str) -> str:
    """Menggabungkan pemenggalan kata di akhir baris PDF (hyphenation)."""
    text = text.replace("\u00ad", "").replace("\ufffd", "")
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


def _is_equation_block(clean_text: str, spans_flat: List[dict], bbox: BBox) -> bool:
    """Mendeteksi apakah suatu blok merupakan persamaan matematika (display equation) yang harus tetap asli."""
    t = clean_text.strip()
    if not t:
        return False

    # Nomor persamaan berdiri sendiri: (1), (2a), dst.
    if EQ_NUM_RE.match(t):
        return True

    # Hitung rasio karakter dari font matematika
    total_chars = 0
    math_font_chars = 0
    for sp in spans_flat:
        stxt = sp.get("text", "").strip()
        if not stxt:
            continue
        total_chars += len(stxt)
        fname = sp.get("font", "").lower()
        if any(mh in fname for mh in MATH_FONT_HINTS):
            math_font_chars += len(stxt)

    if total_chars > 0 and (math_font_chars / total_chars) >= 0.45:
        # Pastikan bukan paragraf biasa yang kebetulan memakai CMR (Computer Modern Roman LaTeX)
        words = re.findall(r"[A-Za-z]{2,}", t.lower())
        stop_hits = sum(1 for w in words if w in PROSE_STOPWORDS)
        if stop_hits < 3:
            return True

    # Hitung simbol matematika & kata prosa
    non_space = [c for c in t if not c.isspace()]
    if not non_space:
        return False
    sym_count = sum(1 for c in non_space if c in MATH_SYMBOLS or c in "+-*/^_{}[]|()")
    words = re.findall(r"[A-Za-z]{3,}", t.lower())
    stop_hits = sum(1 for w in words if w in PROSE_STOPWORDS)

    # Baris persamaan bernomor di akhir, mis: "y = Hx + n (1)"
    if EQ_NUM_END_RE.search(t) and ("=" in t or sym_count >= 3) and stop_hits <= 2:
        return True

    # Blok formula pendek/menengah dengan banyak simbol matematika dan sangat sedikit kata prosa
    if len(non_space) <= 180 and sym_count >= 3 and (sym_count / len(non_space)) >= 0.22 and stop_hits <= 1:
        return True

    # Formula dengan '=' tanpa struktur kalimat biasa
    if "=" in t and len(words) <= 5 and stop_hits == 0 and not FIG_CAPTION_RE.match(t) and not TABLE_CAPTION_RE.match(t):
        return True

    return False


def _detect_alignment(lines: List[dict], block_bbox: BBox, page_width: float) -> str:
    """Mendeteksi rata teks (left, center, right, justify) dari geometri baris asli."""
    bx0, _, bx1, _ = block_bbox
    bw = bx1 - bx0
    if bw <= 10 or len(lines) == 0:
        return "left"

    if len(lines) == 1:
        # Cek apakah centered terhadap halaman (mis. judul halaman penuh)
        cx = (bx0 + bx1) / 2.0
        if abs(cx - page_width / 2.0) < 18.0 and bw < page_width * 0.72:
            return "center"
        return "left"

    # Bandingkan margin kanan dan margin kiri pada baris selain baris terakhir
    inner_lines = lines[:-1]
    left_offsets = [float(ln["bbox"][0]) - bx0 for ln in inner_lines]
    right_gaps = [bx1 - float(ln["bbox"][2]) for ln in inner_lines]

    # Cek center: setiap baris punya selisih (left_offset - right_gap) mendekati 0
    if all(abs(lo - rg) < 6.0 for lo, rg in zip(left_offsets, right_gaps)) and any(lo > 5.0 for lo in left_offsets):
        return "center"

    # Cek justify: sebagian besar baris non-akhir menyentuh tepi kanan (gap < 8pt)
    if bw >= 90.0:
        flush_right_count = sum(1 for rg in right_gaps if rg < 8.5)
        if flush_right_count >= max(1, int(len(inner_lines) * 0.65)):
            return "justify"

    return "left"


def _compute_line_metrics(lines: List[dict], block_bbox: BBox, font_size: float) -> Tuple[float, float]:
    """Menghitung first_line_indent (pt) dan line_height_ratio asli dari baris-baris blok."""
    first_indent = 0.0
    if len(lines) >= 2:
        l0_x0 = float(lines[0]["bbox"][0])
        rest_x0 = min(float(ln["bbox"][0]) for ln in lines[1:])
        diff = l0_x0 - rest_x0
        if 4.0 <= diff <= 30.0:
            first_indent = round(diff, 2)

    lh_ratio = 1.15
    if len(lines) >= 2 and font_size > 2.0:
        pitches = []
        for i in range(len(lines) - 1):
            dy = float(lines[i + 1]["bbox"][1]) - float(lines[i]["bbox"][1])
            if font_size * 0.85 <= dy <= font_size * 2.0:
                pitches.append(dy / font_size)
        if pitches:
            lh_ratio = round(max(1.04, min(1.50, float(median(pitches)))), 3)

    return first_indent, lh_ratio


def _extract_filled_boxes(page: fitz.Page) -> List[Tuple[BBox, RGBTuple]]:
    """Mendeteksi kotak latar berwarna (banner, callout quote, header tabel)."""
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
        r = (float(rect.x0), float(rect.y0), float(rect.x1), float(rect.y1))
        area = _rect_area(r)
        if area < 350 or area > page_area * 0.85:
            continue
        rgb = _float_rgb_to_int(fill)
        if rgb[0] > 245 and rgb[1] > 245 and rgb[2] > 245:
            continue
        boxes.append((r, rgb))
    return boxes


def _detect_table_bboxes(page: fitz.Page, drawing_count: int) -> List[BBox]:
    """Mendeteksi area tabel secara cepat (menghindari perlambatan pada halaman plot vektor super padat)."""
    table_rects: List[BBox] = []
    if drawing_count > 1200:
        return table_rects
    try:
        finder = page.find_tables()
        if finder and getattr(finder, "tables", None):
            for tbl in finder.tables:
                b = tbl.bbox
                if b and (b[2] - b[0]) > 40 and (b[3] - b[1]) > 25:
                    table_rects.append((float(b[0]) - 3, float(b[1]) - 3, float(b[2]) + 3, float(b[3]) + 3))
    except Exception:
        pass
    return table_rects


def _detect_visual_clusters(page: fitz.Page, drawings: list) -> List[BBox]:
    """Mengembalikan daftar bounding box gambar raster & cluster grafik vektor secara cepat."""
    candidates: List[BBox] = []

    try:
        for img in page.get_image_info(xrefs=True):
            bbox = img.get("bbox")
            if not bbox:
                continue
            r = tuple(float(v) for v in bbox)
            if (r[2] - r[0]) < 28 or (r[3] - r[1]) < 28:
                continue
            candidates.append(r)  # type: ignore
    except Exception:
        pass

    # Jika jumlah vektor wajar (< 700), gunakan cluster_drawings() presisi; jika padat, gabung cepat berdasar kedekatan
    if len(drawings) <= 700:
        try:
            clusters = page.cluster_drawings(x_tolerance=12, y_tolerance=12)
            for c in clusters:
                r: BBox = (float(c.x0), float(c.y0), float(c.x1), float(c.y1))
                w, h = r[2] - r[0], r[3] - r[1]
                if w < 55 or h < 50:
                    continue
                if h < 45 and r[1] < 80:
                    continue
                candidates.append(r)
        except Exception:
            pass
    else:
        for d in drawings:
            rect = d.get("rect")
            if not rect:
                continue
            r = (float(rect.x0), float(rect.y0), float(rect.x1), float(rect.y1))
            w, h = r[2] - r[0], r[3] - r[1]
            if w >= 55 and h >= 50:
                candidates.append(r)

    merged: List[BBox] = []
    for rect in candidates:
        placed = False
        for idx, m_rect in enumerate(merged):
            exp = (m_rect[0] - 8, m_rect[1] - 8, m_rect[2] + 8, m_rect[3] + 8)
            if _overlap_ratio(rect, exp) > 0.05 or _overlap_ratio(exp, rect) > 0.05:
                merged[idx] = _merge_rects([m_rect, rect], padding=0.0)
                placed = True
                break
        if not placed:
            merged.append(rect)
    return merged


def _detect_columns(blocks: List[TextBlockItem], page_width: float) -> int:
    narrow_centers: List[float] = []
    for b in blocks:
        if b.role in ("banner", "title", "authors", "footer", "watermark", "caption", "figure_protected", "table_protected"):
            continue
        w = b.bbox[2] - b.bbox[0]
        if w < page_width * 0.42:
            narrow_centers.append((b.bbox[0] + b.bbox[2]) / 2.0)

    if len(narrow_centers) < 3:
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

        if b.role == "watermark":
            return (9, 0, y0, x0)
        if b.role == "footer":
            return (8, 0, y0, x0)
        if y0 < page_height * 0.25 and w > page_width * 0.45:
            return (0, 0, y0, x0)
        if w > page_width * 0.55:
            return (1 if y0 < page_height * 0.5 else 3, 0, y0, x0)

        if num_cols == 3:
            col = 0 if cx < page_width * 0.36 else (1 if cx <= page_width * 0.64 else 2)
        elif num_cols == 2:
            col = 0 if cx < page_width * 0.5 else 1
        else:
            col = 0

        b.column_index = col
        return (2, col, y0, x0)

    return sorted(blocks, key=sort_key), num_cols


def extract_document_layout(
    pdf_path: str,
    keep_references_original: bool = True,
    progress_cb: Optional[Callable[[int, int, str], None]] = None,
) -> DocumentAnalysis:
    """Mengekstrak layout, metrik tipografi, serta area Gambar/Tabel/Persamaan yang dilindungi."""
    pages_data: List[PageLayoutData] = []
    in_references = False

    with fitz.open(pdf_path) as doc:
        total_pages = len(doc)
        if total_pages == 0:
            raise ValueError("File PDF tidak memiliki halaman.")

        for page_idx in range(total_pages):
            page = doc[page_idx]
            p_num = page_idx + 1
            if progress_cb:
                progress_cb(p_num, total_pages, f"Menganalisis layout halaman {p_num}/{total_pages}...")
            pw, ph = float(page.rect.width), float(page.rect.height)

            try:
                drawings = page.get_drawings()
            except Exception:
                drawings = []
            filled_boxes = _extract_filled_boxes(page)
            table_rects = _detect_table_bboxes(page, len(drawings))
            visual_clusters = _detect_visual_clusters(page, drawings)

            protected_regions: List[ProtectedRegion] = []
            for t_idx, tr in enumerate(table_rects, start=1):
                protected_regions.append(
                    ProtectedRegion(region_id=f"p{p_num}_tbl{t_idx}", page_num=p_num, kind="table", bbox=tr)
                )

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

                bbox: BBox = tuple(float(v) for v in blk["bbox"])  # type: ignore

                # Gaya dominan berdasarkan jumlah karakter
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

                dom_key = max(style_counts.items(), key=lambda x: x[1])[0] if style_counts else ("Times New Roman", 9.5, False, False, (0, 0, 0))
                alpha_chars = [c for c in clean_text if c.isalpha()]
                is_all_caps = bool(alpha_chars) and all(c.isupper() for c in alpha_chars)
                is_small_caps = ("sc" in dom_key[0].lower() or "smallcap" in dom_key[0].lower()) or (
                    is_all_caps and len(clean_text) < 85 and dom_key[4] != (0, 0, 0)
                )

                primary_style = SpanStyle(
                    font_name=dom_key[0],
                    font_size=dom_key[1],
                    is_bold=dom_key[2],
                    is_italic=dom_key[3],
                    is_serif=_is_serif_font(dom_key[0]),
                    is_condensed=_is_condensed_font(dom_key[0]),
                    is_small_caps=is_small_caps,
                    is_all_caps=is_all_caps,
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
                                is_condensed=_is_condensed_font(first_sp.get("font", "")),
                                color_rgb=first_col,
                            )

                # Cek kotak latar berwarna
                bg_rgb: Optional[RGBTuple] = None
                enclosing_box: Optional[BBox] = None
                for box_rect, box_rgb in filled_boxes:
                    if _overlap_ratio(bbox, box_rect) >= 0.65:
                        bg_rgb = box_rgb
                        enclosing_box = box_rect
                        break

                first_indent, lh_ratio = _compute_line_metrics(lines, bbox, primary_style.font_size)
                alignment = _detect_alignment(lines, bbox, pw)

                role: BlockRole = "body"
                skip_translation = False

                if WATERMARK_RE.search(clean_text):
                    role = "watermark"
                    skip_translation = True
                elif FIG_CAPTION_RE.match(clean_text) or TABLE_CAPTION_RE.match(clean_text):
                    role = "caption"
                    alignment = _detect_alignment(lines, bbox, pw)
                elif any(_overlap_ratio(bbox, tr) >= 0.45 for tr in table_rects):
                    role = "table_protected"
                    skip_translation = True
                elif _is_equation_block(clean_text, spans_flat, bbox):
                    role = "equation_protected"
                    skip_translation = True
                    protected_regions.append(
                        ProtectedRegion(region_id=f"p{p_num}_eq{b_idx}", page_num=p_num, kind="equation", bbox=bbox)
                    )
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
                    if re.fullmatch(r"[\d\s]+", clean_text):
                        skip_translation = True
                elif primary_style.font_size >= 15.0 and p_num == 1 and bbox[1] < ph * 0.25:
                    role = "title"
                    alignment = _detect_alignment(lines, bbox, pw)
                elif primary_style.font_size >= 10.5 and len(clean_text) < 110 and primary_style.color_rgb != (0, 0, 0):
                    role = "heading"
                    alignment = _detect_alignment(lines, bbox, pw)
                elif len(clean_text) < 80 and (
                    is_all_caps or primary_style.is_bold or primary_style.color_rgb != (0, 0, 0)
                ) and primary_style.font_size >= 9.0:
                    role = "heading"
                    alignment = _detect_alignment(lines, bbox, pw)

                if role not in ("watermark", "caption", "banner", "callout", "table_protected", "equation_protected"):
                    if p_num == 1 and bbox[0] < pw * 0.30 and bbox[1] > ph * 0.72 and primary_style.font_size <= 8.5:
                        role = "metadata"
                        alignment = "left"
                    if p_num == 1 and bbox[1] > ph * 0.85 and (bbox[2] - bbox[0]) > pw * 0.55 and primary_style.font_size <= 8.5:
                        role = "metadata"
                        alignment = "left"

                # Gabungkan beberapa baris di dalam kotak banner/callout yang sama
                if role in ("banner", "callout") and enclosing_box is not None:
                    padded_box: BBox = (
                        enclosing_box[0] + 5.0,
                        enclosing_box[1] + 4.0,
                        enclosing_box[2] - 5.0,
                        enclosing_box[3] - 4.0,
                    )
                    merged_into_prev = False
                    for prev in raw_blocks:
                        if (
                            prev.role == role
                            and prev.bg_rgb == bg_rgb
                            and _overlap_ratio(bbox, enclosing_box) >= 0.65
                            and _overlap_ratio(prev.bbox, enclosing_box) >= 0.65
                        ):
                            prev.original_text = f"{prev.original_text} {clean_text}".strip()
                            prev.target_chars = len(prev.original_text)
                            prev.line_count += len(lines)
                            prev.bbox = padded_box
                            merged_into_prev = True
                            break
                    if merged_into_prev:
                        continue
                    bbox = padded_box

                raw_blocks.append(
                    TextBlockItem(
                        block_id=f"p{p_num}_b{b_idx}",
                        page_num=p_num,
                        bbox=bbox,
                        original_text=clean_text,
                        role=role,
                        primary_style=primary_style,
                        run_in_prefix=run_in_prefix,
                        run_in_style=run_in_style,
                        bg_rgb=bg_rgb,
                        alignment=alignment,
                        first_line_indent=first_indent,
                        line_height_ratio=lh_ratio,
                        line_count=len(lines),
                        target_chars=len(clean_text),
                        skip_translation=skip_translation,
                    )
                )

            # Lindungi 100% semua area gambar/diagram (visual_clusters + yang berpasangan dengan caption FIGURE)
            used_clusters = set()
            fig_captions = [b for b in raw_blocks if b.role == "caption" and FIG_CAPTION_RE.match(b.original_text)]

            for f_idx, cap in enumerate(fig_captions, start=1):
                cx0, cy0, cx1, _ = cap.bbox
                best_idx: Optional[int] = None
                best_score = 1e9
                for c_idx, cl_rect in enumerate(visual_clusters):
                    if c_idx in used_clusters:
                        continue
                    v_dist = cy0 - cl_rect[3]
                    if -20 <= v_dist <= 130:
                        h_overlap = min(cx1, cl_rect[2]) - max(cx0, cl_rect[0])
                        if h_overlap > 20 or (cl_rect[2] - cl_rect[0]) > pw * 0.45:
                            if abs(v_dist) < best_score:
                                best_score = abs(v_dist)
                                best_idx = c_idx

                if best_idx is not None:
                    fig_rect = visual_clusters[best_idx]
                    used_clusters.add(best_idx)
                    protected_regions.append(
                        ProtectedRegion(
                            region_id=f"p{p_num}_fig{f_idx}",
                            page_num=p_num,
                            kind="figure",
                            bbox=fig_rect,
                            caption_block_id=cap.block_id,
                        )
                    )

            # Lindungi juga cluster gambar/diagram lain yang tidak terikat caption
            for c_idx, cl_rect in enumerate(visual_clusters):
                if c_idx in used_clusters:
                    continue
                # Jangan lindungi jika itu cuma kotak banner/callout yang berisi teks banner/callout
                if any(b.role in ("banner", "callout") and _overlap_ratio(b.bbox, cl_rect) >= 0.6 for b in raw_blocks):
                    continue
                protected_regions.append(
                    ProtectedRegion(region_id=f"p{p_num}_vis{c_idx}", page_num=p_num, kind="figure", bbox=cl_rect)
                )

            # Tandai semua teks di dalam area gambar/tabel terlindungi agar TIDAK pernah diterjemahkan
            fig_tbl_regions = [r for r in protected_regions if r.kind in ("figure", "table")]
            for b in raw_blocks:
                if b.role in ("caption", "banner", "callout", "watermark", "footer"):
                    continue
                for reg in fig_tbl_regions:
                    if _overlap_ratio(b.bbox, reg.bbox) >= 0.45:
                        b.role = "table_protected" if reg.kind == "table" else "figure_protected"
                        b.skip_translation = True
                        break

            ordered_blocks, num_cols = _assign_reading_order(raw_blocks, pw, ph)

            # Tandai daftar referensi agar tetap asli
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
                    protected_regions=protected_regions,
                )
            )

    analysis = DocumentAnalysis(
        source_path=pdf_path,
        total_pages=len(pages_data),
        pages=pages_data,
    )
    analysis.rebuild_lookups()
    return analysis
