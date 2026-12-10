"""Ekstraktor layout PDF berbasis baris (line-first): mencegah penggabungan lintas kolom, melindungi Gambar/Axis/Tabel/Persamaan/Penulis 100%."""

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

FIG_CAPTION_RE = re.compile(r"^\s*(FIGURE|FIG\.|GAMBAR)\s*\d+[\.\:\-\s]?", re.IGNORECASE)
SUBFIG_CAPTION_RE = re.compile(r"^\s*\([a-z]\)\s+[A-Za-z]", re.IGNORECASE)
TABLE_CAPTION_RE = re.compile(r"^\s*(TABLE|TABEL)\s*([IVXLCDM]+|\d+)[\.\:\-\s]?", re.IGNORECASE)
WATERMARK_RE = re.compile(
    r"(Authorized licensed use limited to|Downloaded on .* from IEEE Xplore|Restrictions apply\.)",
    re.IGNORECASE,
)
REF_HEADING_RE = re.compile(r"^\s*(REFERENCES|REFERENSI)\s*$", re.IGNORECASE)
BIO_HEADING_RE = re.compile(r"^\s*(BIOGRAPHIES|BIOGRAFI|APPENDIX|LAMPIRAN)\s*$", re.IGNORECASE)
ABSTRACT_START_RE = re.compile(r"^\s*(ABSTRACT|ABSTRAK)\b", re.IGNORECASE)
INDEX_TERMS_RE = re.compile(r"^\s*(INDEX\s+TERMS|KEYWORDS|KATA\s+KUNCI)\b", re.IGNORECASE)
SECTION_NUM_RE = re.compile(r"^\s*([IVXLCDM]+\.|[A-Z]\.|\d+\.)\s+[A-Za-z]")
EMAIL_RE = re.compile(r"[\w\.-]+@[\w\.-]+\.\w+")
EQ_NUM_RE = re.compile(r"^\s*\(\s*\d+[a-zA-Z]?\s*\)\s*$")
EQ_NUM_END_RE = re.compile(r"\(\s*\d+[a-zA-Z]?\s*\)\s*$")
AXIS_TICK_RE = re.compile(r"^\s*[-+]?\d+(?:\.\d+)?(?:\s+[-+]?\d+(?:\.\d+)?)*\s*$")
AXIS_LABEL_RE = re.compile(r"^\s*[A-Za-z][A-Za-z0-9_\s]{0,18}\([A-Za-z0-9/\-\s]{1,8}\)\s*$")

MATH_FONT_HINTS = (
    "cmmi", "cmsy", "cmex", "cambriamath", "stix", "mtex", "mtsyn",
    "symbol", "euclid", "math", "msam", "msbm", "eufm", "rsfs", "txsy", "pxsy",
)
MATH_SYMBOLS = set("=≠≈≤≥<>±×÷∑∫∬∮∏√∞∂∇∈∉⊂⊆∪∩∀∃⇒⇔→←↔∝∼≃≅≡·⊗⊕⊥∥∠°′″αβγδεζηθικλμνξπρστυφχψωΓΔΘΛΞΠΣΥΦΨΩ")
PROSE_STOPWORDS = {
    "the", "and", "of", "in", "to", "for", "with", "that", "this", "is", "are",
    "be", "as", "by", "from", "on", "at", "an", "or", "we", "our", "can", "where",
    "when", "which", "have", "has", "will", "not", "both", "method", "system",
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


def _merge_rects(rects: List[BBox], padding: float = 0.0) -> BBox:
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


def _dominant_style(spans: List[dict]) -> SpanStyle:
    style_counts: Dict[Tuple[str, float, bool, bool, RGBTuple], int] = {}
    for sp in spans:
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

    dom = max(style_counts.items(), key=lambda x: x[1])[0] if style_counts else ("Times New Roman", 9.5, False, False, (0, 0, 0))
    return SpanStyle(
        font_name=dom[0],
        font_size=dom[1],
        is_bold=dom[2],
        is_italic=dom[3],
        is_serif=_is_serif_font(dom[0]),
        is_condensed=_is_condensed_font(dom[0]),
        color_rgb=dom[4],
    )


def _is_equation_line(text: str, spans: List[dict]) -> bool:
    """Mendeteksi pada level BARIS apakah suatu baris merupakan display equation yang harus dipertahankan asli."""
    t = text.strip()
    if not t:
        return False
    if EQ_NUM_RE.match(t):
        return True
    if FIG_CAPTION_RE.match(t) or TABLE_CAPTION_RE.match(t) or SUBFIG_CAPTION_RE.match(t):
        return False

    # Hitung rasio font matematika
    total_chars = 0
    math_font_chars = 0
    for sp in spans:
        stxt = sp.get("text", "").strip()
        if not stxt:
            continue
        total_chars += len(stxt)
        fname = sp.get("font", "").lower()
        if any(mh in fname for mh in MATH_FONT_HINTS):
            math_font_chars += len(stxt)

    words = re.findall(r"[A-Za-z]{2,}", t.lower())
    stop_hits = sum(1 for w in words if w in PROSE_STOPWORDS)

    if total_chars > 0 and (math_font_chars / total_chars) >= 0.40 and stop_hits <= 1:
        return True

    non_space = [c for c in t if not c.isspace()]
    if not non_space:
        return False
    sym_count = sum(1 for c in non_space if c in MATH_SYMBOLS or c in "+-*/^_{}[]|()")

    # Baris yang diakhiri nomor persamaan (1), (10), (14) dengan simbol matematika / '='
    if EQ_NUM_END_RE.search(t) and ("=" in t or sym_count >= 2) and stop_hits <= 1:
        return True

    # Baris formula pendek/menengah dengan simbol matematika dominan
    if "=" in t and stop_hits == 0 and len(words) <= 6:
        return True

    if len(non_space) <= 95 and sym_count >= 3 and (sym_count / len(non_space)) >= 0.28 and stop_hits == 0:
        return True

    return False


def _detect_alignment(lines: List[dict], block_bbox: BBox, page_width: float) -> str:
    bx0, _, bx1, _ = block_bbox
    bw = bx1 - bx0
    if bw <= 10 or len(lines) == 0:
        return "left"

    if len(lines) == 1:
        cx = (bx0 + bx1) / 2.0
        if abs(cx - page_width / 2.0) < 18.0 and bw < page_width * 0.78:
            return "center"
        return "left"

    inner_lines = lines[:-1]
    left_offsets = [float(ln["bbox"][0]) - bx0 for ln in inner_lines]
    right_gaps = [bx1 - float(ln["bbox"][2]) for ln in inner_lines]

    if all(abs(lo - rg) < 6.0 for lo, rg in zip(left_offsets, right_gaps)) and any(lo > 5.0 for lo in left_offsets):
        return "center"

    if bw >= 90.0:
        flush_right_count = sum(1 for rg in right_gaps if rg < 9.0)
        if flush_right_count >= max(1, int(len(inner_lines) * 0.60)):
            return "justify"

    return "left"


def _compute_line_metrics(lines: List[dict], font_size: float) -> Tuple[float, float]:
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
            lh_ratio = round(max(1.04, min(1.48, float(median(pitches)))), 3)

    return first_indent, lh_ratio


def _extract_filled_boxes(page: fitz.Page, drawings: list) -> List[Tuple[BBox, RGBTuple]]:
    boxes: List[Tuple[BBox, RGBTuple]] = []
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
    """Mendeteksi area gambar raster & diagram vektor (untuk dilindungi 100%)."""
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
            if (r[2] - r[0]) >= 55 and (r[3] - r[1]) >= 50:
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


def _extract_raw_lines_split_by_gutter(page: fitz.Page, pw: float) -> Tuple[List[dict], int]:
    """Mengekstrak baris-baris dari PyMuPDF sambil memisahkan span yang melintasi gutter kolom."""
    text_dict = page.get_text("dict", flags=fitz.TEXTFLAGS_TEXT)
    raw_lines: List[dict] = []

    for blk in text_dict.get("blocks", []):
        if blk.get("type") != 0:
            continue
        for ln in blk.get("lines", []):
            spans = [sp for sp in ln.get("spans", []) if sp.get("text", "").strip()]
            if not spans:
                continue
            # Urutkan span dalam baris dari kiri ke kanan
            spans.sort(key=lambda s: float(s["bbox"][0]))

            # Pisahkan bila ada celah horizontal besar antar-span pada baris yang sama (mis. 2 kolom penulis/teks yang menyatu!)
            sub_groups: List[List[dict]] = [[spans[0]]]
            for sp in spans[1:]:
                prev_sp = sub_groups[-1][-1]
                gap = float(sp["bbox"][0]) - float(prev_sp["bbox"][2])
                avg_fs = max(6.0, (float(sp.get("size", 9.5)) + float(prev_sp.get("size", 9.5))) / 2.0)
                # Celah > 18pt atau > 2.2x font_size menandakan 2 kolom terpisah (kecuali nomor persamaan di ujung kanan)
                sp_txt = sp.get("text", "").strip()
                if gap > max(18.0, avg_fs * 2.4) and not EQ_NUM_RE.match(sp_txt):
                    sub_groups.append([sp])
                else:
                    sub_groups[-1].append(sp)

            for grp in sub_groups:
                bbox = _merge_rects([tuple(float(v) for v in s["bbox"]) for s in grp])  # type: ignore
                txt = " ".join(s.get("text", "").strip() for s in grp if s.get("text", "").strip())
                if not txt:
                    continue
                raw_lines.append({
                    "bbox": bbox,
                    "spans": grp,
                    "text": txt,
                    "style": _dominant_style(grp),
                })

    # Gabungkan fragmen baris yang duduk di y-band yang persis sama & berdekatan secara horizontal (seperti inline MathType!)
    raw_lines.sort(key=lambda l: (round(l["bbox"][1], 1), l["bbox"][0]))
    merged_lines: List[dict] = []
    for ln in raw_lines:
        if not merged_lines:
            merged_lines.append(ln)
            continue
        placed = False
        lx0, ly0, lx1, ly1 = ln["bbox"]
        lh = max(1.0, ly1 - ly0)
        for prev in reversed(merged_lines[-8:]):
            px0, py0, px1, py1 = prev["bbox"]
            ph_l = max(1.0, py1 - py0)
            y_inter = min(ly1, py1) - max(ly0, py0)
            # Overlap vertikal > 45% dan jarak horizontal kecil (< 14pt) -> satu baris yang sama (inline math/subscript)
            if y_inter > 0.45 * min(lh, ph_l):
                h_gap = max(lx0 - px1, px0 - lx1)
                if h_gap <= 14.0:
                    combined_spans = sorted(prev["spans"] + ln["spans"], key=lambda s: float(s["bbox"][0]))
                    prev["spans"] = combined_spans
                    prev["bbox"] = _merge_rects([prev["bbox"], ln["bbox"]])
                    prev["text"] = " ".join(s.get("text", "").strip() for s in combined_spans if s.get("text", "").strip())
                    prev["style"] = _dominant_style(combined_spans)
                    placed = True
                    break
        if not placed:
            merged_lines.append(ln)

    # Deteksi jumlah kolom (1, 2, atau 3) dari baris sempit
    narrow_centers = [
        (l["bbox"][0] + l["bbox"][2]) / 2.0
        for l in merged_lines
        if (l["bbox"][2] - l["bbox"][0]) < pw * 0.46 and l["style"].font_size <= 11.5
    ]
    num_cols = 1
    if len(narrow_centers) >= 6:
        c1 = sum(1 for x in narrow_centers if x < pw * 0.36)
        c2 = sum(1 for x in narrow_centers if pw * 0.36 <= x <= pw * 0.64)
        c3 = sum(1 for x in narrow_centers if x > pw * 0.64)
        if c2 >= 4 and (c1 >= 3 or c3 >= 3):
            num_cols = 3
        else:
            left = sum(1 for x in narrow_centers if x < pw * 0.48)
            right = sum(1 for x in narrow_centers if x > pw * 0.52)
            if left >= 3 and right >= 3:
                num_cols = 2

    return merged_lines, num_cols


def _line_col_index(bbox: BBox, pw: float, num_cols: int) -> int:
    w = bbox[2] - bbox[0]
    if w > pw * 0.55 or num_cols == 1:
        return -1  # full-width / multi-column
    cx = (bbox[0] + bbox[2]) / 2.0
    if num_cols == 3:
        return 0 if cx < pw * 0.36 else (1 if cx <= pw * 0.64 else 2)
    return 0 if cx < pw * 0.50 else 1


def _can_merge_lines(prev_grp: List[dict], ln: dict, pw: float, num_cols: int) -> bool:
    """Menentukan apakah baris `ln` merupakan kelanjutan paragraf dari `prev_grp`."""
    last = prev_grp[-1]
    l_col = _line_col_index(last["bbox"], pw, num_cols)
    n_col = _line_col_index(ln["bbox"], pw, num_cols)
    if l_col != n_col:
        return False

    # Jangan gabung jika salah satu baris adalah equation, caption, heading, watermark, atau pemisah khusus
    for item in (last, ln):
        t = item["text"]
        if (
            WATERMARK_RE.search(t)
            or FIG_CAPTION_RE.match(t)
            or TABLE_CAPTION_RE.match(t)
            or SUBFIG_CAPTION_RE.match(t)
            or REF_HEADING_RE.match(t)
            or BIO_HEADING_RE.match(t)
            or _is_equation_line(t, item["spans"])
            or AXIS_TICK_RE.match(t)
        ):
            return False

    # Jangan gabung jika baris baru adalah awal Abstract, Index Terms, atau Section bernomor (I., II., A., B.)
    nt = ln["text"].strip()
    if ABSTRACT_START_RE.match(nt) or INDEX_TERMS_RE.match(nt) or SECTION_NUM_RE.match(nt):
        return False

    # Cek jarak vertikal antar baris
    fs = max(6.0, last["style"].font_size)
    dy = ln["bbox"][1] - last["bbox"][3]
    if dy < -3.0 or dy > max(6.5, fs * 0.85):
        return False

    # Cek konsistensi gaya dominan (font size, bold, warna) -> mencegah Author menyatu ke Abstract, atau Heading ke Body!
    st1: SpanStyle = last["style"]
    st2: SpanStyle = ln["style"]
    if abs(st1.font_size - st2.font_size) > 1.3:
        return False
    if st1.color_rgb != st2.color_rgb:
        return False
    # Izinkan run-in heading di baris pertama (bold/italic) diikuti body regular, tapi jangan gabung body regular ke heading bold
    if (not st1.is_bold and st2.is_bold) or (not st1.is_italic and st2.is_italic and len(nt) < 70):
        return False
    if st1.is_bold and not st2.is_bold and len(prev_grp) == 1 and ":" not in last["text"]:
        return False

    # Cek indentasi paragraf baru: jika baris baru menjorok ke kanan >= 7pt dibanding tepi kiri grup, itu paragraf baru!
    grp_left = min(x["bbox"][0] for x in prev_grp)
    if (ln["bbox"][0] - grp_left) >= 7.0 and len(prev_grp) >= 2:
        return False

    # Cek overlap horizontal (harus berada di kolom vertikal yang sama)
    h_overlap = min(last["bbox"][2], ln["bbox"][2]) - max(last["bbox"][0], ln["bbox"][0])
    if h_overlap < 10.0:
        return False

    return True


def extract_document_layout(
    pdf_path: str,
    keep_references_original: bool = True,
    progress_cb: Optional[Callable[[int, int, str], None]] = None,
) -> DocumentAnalysis:
    """Mengekstrak layout berbasis baris, melindungi 100% Gambar/Axis/Tabel/Persamaan/Penulis, dan mengukur tipografi persis."""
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
            filled_boxes = _extract_filled_boxes(page, drawings)
            table_rects = _detect_table_bboxes(page, len(drawings))
            visual_clusters = _detect_visual_clusters(page, drawings)

            raw_lines, num_cols = _extract_raw_lines_split_by_gutter(page, pw)

            # Urutkan baris berdasarkan kolom lalu posisi vertikal agar pengelompokan paragraf per kolom bersih
            def _line_sort_key(l: dict) -> Tuple[int, float, float]:
                col = _line_col_index(l["bbox"], pw, num_cols)
                if l["bbox"][1] < ph * 0.24 and col == -1:
                    return (-2, l["bbox"][1], l["bbox"][0])
                return (col, l["bbox"][1], l["bbox"][0])

            raw_lines.sort(key=_line_sort_key)

            # Kelompokkan baris menjadi blok paragraf yang bersih (tidak pernah melintasi gutter atau menyerap equation!)
            line_groups: List[List[dict]] = []
            for ln in raw_lines:
                if line_groups and _can_merge_lines(line_groups[-1], ln, pw, num_cols):
                    line_groups[-1].append(ln)
                else:
                    line_groups.append([ln])

            # Temukan batas y judul, email penulis, & Abstract pada halaman 1 agar blok penulis/afiliasi terlindungi 100%
            title_y1: Optional[float] = None
            abstract_y0: Optional[float] = None
            max_email_y1: Optional[float] = None
            if p_num == 1:
                top_candidates = []
                for grp in line_groups:
                    gtxt = " ".join(x["text"] for x in grp)
                    gst = grp[0]["style"]
                    gbbox = _merge_rects([x["bbox"] for x in grp])
                    if gbbox[1] < ph * 0.30 and gst.font_size >= 12.5:
                        top_candidates.append((gst.font_size, gbbox[3]))
                    if abstract_y0 is None and (ABSTRACT_START_RE.match(gtxt) or SECTION_NUM_RE.match(gtxt)):
                        abstract_y0 = gbbox[1]
                    if EMAIL_RE.search(gtxt) and gbbox[1] < ph * 0.45:
                        max_email_y1 = max(max_email_y1 or 0.0, gbbox[3])
                if top_candidates:
                    max_fs = max(c[0] for c in top_candidates)
                    title_y1 = max(c[1] for c in top_candidates if c[0] >= max_fs - 1.0)
                if abstract_y0 is None and max_email_y1 is not None:
                    abstract_y0 = max_email_y1 + 4.0

            protected_regions: List[ProtectedRegion] = []
            for t_idx, tr in enumerate(table_rects, start=1):
                protected_regions.append(
                    ProtectedRegion(region_id=f"p{p_num}_tbl{t_idx}", page_num=p_num, kind="table", bbox=tr)
                )

            # Bangun TextBlockItem dari setiap line_group
            raw_blocks: List[TextBlockItem] = []
            for b_idx, grp in enumerate(line_groups):
                spans_flat = [sp for ln in grp for sp in ln["spans"]]
                raw_text = "\n".join(ln["text"] for ln in grp).strip()
                clean_text = _clean_hyphens(raw_text)
                if not clean_text:
                    continue

                bbox = _merge_rects([ln["bbox"] for ln in grp])
                primary_style = _dominant_style(spans_flat)
                alpha_chars = [c for c in clean_text if c.isalpha()]
                is_all_caps = bool(alpha_chars) and all(c.isupper() for c in alpha_chars)
                primary_style.is_all_caps = is_all_caps
                primary_style.is_small_caps = ("sc" in primary_style.font_name.lower() or "smallcap" in primary_style.font_name.lower()) or (
                    is_all_caps and len(clean_text) < 85 and primary_style.color_rgb != (0, 0, 0)
                )

                # Deteksi run-in heading (mis. "Abstract - ...", "Index Terms - ...", "Rute Teknis: ...")
                run_in_prefix = ""
                run_in_style: Optional[SpanStyle] = None
                if len(spans_flat) >= 2:
                    first_sp = spans_flat[0]
                    first_col = _int_to_rgb(int(first_sp.get("color", 0)))
                    first_flags = int(first_sp.get("flags", 0))
                    first_bold = bool(first_flags & 16) or ("bold" in first_sp.get("font", "").lower())
                    first_italic = bool(first_flags & 2) or ("italic" in first_sp.get("font", "").lower())
                    if (first_col, first_bold, first_italic) != (primary_style.color_rgb, primary_style.is_bold, primary_style.is_italic):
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
                        cand = _clean_hyphens(" ".join(prefix_parts)).strip()
                        if cand and len(cand) < 110 and (":" in cand or " - " in cand or cand.endswith("-")) and len(clean_text) > len(cand) + 10:
                            run_in_prefix = cand
                            run_in_style = SpanStyle(
                                font_name=first_sp.get("font", primary_style.font_name),
                                font_size=round(float(first_sp.get("size", primary_style.font_size)), 2),
                                is_bold=first_bold,
                                is_italic=first_italic,
                                is_serif=_is_serif_font(first_sp.get("font", "")),
                                is_condensed=_is_condensed_font(first_sp.get("font", "")),
                                color_rgb=first_col,
                            )

                bg_rgb: Optional[RGBTuple] = None
                enclosing_box: Optional[BBox] = None
                for box_rect, box_rgb in filled_boxes:
                    if _overlap_ratio(bbox, box_rect) >= 0.65:
                        bg_rgb = box_rgb
                        enclosing_box = box_rect
                        break

                first_indent, lh_ratio = _compute_line_metrics(grp, primary_style.font_size)
                alignment = _detect_alignment(grp, bbox, pw)

                role: BlockRole = "body"
                skip_translation = False

                if WATERMARK_RE.search(clean_text):
                    role = "watermark"
                    skip_translation = True
                elif FIG_CAPTION_RE.match(clean_text) or TABLE_CAPTION_RE.match(clean_text) or SUBFIG_CAPTION_RE.match(clean_text):
                    role = "caption"
                    alignment = _detect_alignment(grp, bbox, pw)
                elif any(_overlap_ratio(bbox, tr) >= 0.45 for tr in table_rects):
                    role = "table_protected"
                    skip_translation = True
                elif len(grp) == 1 and _is_equation_line(clean_text, spans_flat):
                    role = "equation_protected"
                    skip_translation = True
                    protected_regions.append(
                        ProtectedRegion(region_id=f"p{p_num}_eq{b_idx}", page_num=p_num, kind="equation", bbox=bbox)
                    )
                elif AXIS_TICK_RE.match(clean_text) or (AXIS_LABEL_RE.match(clean_text) and len(clean_text) <= 24):
                    role = "figure_protected"
                    skip_translation = True
                elif p_num == 1 and title_y1 is not None and abstract_y0 is not None and (title_y1 - 2 <= bbox[1] < abstract_y0 - 2):
                    # Blok nama penulis, afiliasi, dan email di bawah judul halaman 1 -> pertahankan 100% original!
                    role = "authors"
                    skip_translation = True
                elif p_num == 1 and EMAIL_RE.search(clean_text) and bbox[1] < ph * 0.45:
                    role = "authors"
                    skip_translation = True
                elif bg_rgb is not None:
                    role = "banner" if bbox[1] < ph * 0.15 else "callout"
                    alignment = "left" if role == "banner" else "center"
                elif (bbox[1] > ph * 0.91 or bbox[3] < ph * 0.06) and primary_style.font_size <= 9.0:
                    role = "footer"
                    alignment = "left"
                    if re.fullmatch(r"[\d\s]+", clean_text):
                        skip_translation = True
                elif primary_style.font_size >= 14.5 and p_num == 1 and bbox[1] < ph * 0.28:
                    role = "title"
                    alignment = "center" if abs(((bbox[0] + bbox[2]) / 2.0) - pw / 2.0) < 35 else "left"
                elif SECTION_NUM_RE.match(clean_text) and len(clean_text) < 90:
                    role = "heading"
                    alignment = _detect_alignment(grp, bbox, pw)
                elif primary_style.font_size >= 10.5 and len(clean_text) < 110 and primary_style.color_rgb != (0, 0, 0):
                    role = "heading"
                    alignment = _detect_alignment(grp, bbox, pw)
                elif len(clean_text) < 75 and is_all_caps and primary_style.font_size >= 8.5 and not ABSTRACT_START_RE.match(clean_text):
                    role = "heading"
                    alignment = _detect_alignment(grp, bbox, pw)

                if role in ("banner", "callout") and enclosing_box is not None:
                    bbox = (
                        enclosing_box[0] + 5.0,
                        enclosing_box[1] + 4.0,
                        enclosing_box[2] - 5.0,
                        enclosing_box[3] - 4.0,
                    )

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
                        line_count=len(grp),
                        target_chars=len(clean_text),
                        column_index=max(0, _line_col_index(bbox, pw, num_cols)),
                        skip_translation=skip_translation,
                    )
                )

            # Lindungi 100% semua area gambar + margin label sumbu (x-axis ticks, y-axis title, t(s)) tanpa menyentuh caption!
            caption_rects = [b.bbox for b in raw_blocks if b.role == "caption"]
            for c_idx, cl_rect in enumerate(visual_clusters):
                if any(b.role in ("banner", "callout") and _overlap_ratio(b.bbox, cl_rect) >= 0.6 for b in raw_blocks):
                    continue
                # Perluas batas bawah & kiri untuk melindungi angka sumbu (0 100 200 500) dan label sumbu (t(s), Test Statistics)
                exp_x0 = max(0.0, cl_rect[0] - 32.0)
                exp_y0 = max(0.0, cl_rect[1] - 10.0)
                exp_x1 = min(pw, cl_rect[2] + 12.0)
                exp_y1 = min(ph, cl_rect[3] + 28.0)

                # Jangan sampai perluasan ke bawah menelan caption (a) / Fig. X di bawahnya
                for cap_r in caption_rects:
                    h_ov = min(exp_x1, cap_r[2]) - max(exp_x0, cap_r[0])
                    if h_ov > 10.0 and cl_rect[3] - 2.0 <= cap_r[1] < exp_y1:
                        exp_y1 = max(cl_rect[3] + 1.0, cap_r[1] - 2.0)

                protected_regions.append(
                    ProtectedRegion(
                        region_id=f"p{p_num}_vis{c_idx}",
                        page_num=p_num,
                        kind="figure",
                        bbox=(exp_x0, exp_y0, exp_x1, exp_y1),
                    )
                )

            # Tandai semua teks di dalam area gambar/tabel terlindungi agar TIDAK pernah diterjemahkan
            fig_tbl_regions = [r for r in protected_regions if r.kind in ("figure", "table")]
            for b in raw_blocks:
                if b.role in ("caption", "banner", "callout", "watermark", "footer", "authors", "equation_protected"):
                    continue
                for reg in fig_tbl_regions:
                    if _overlap_ratio(b.bbox, reg.bbox) >= 0.35:
                        b.role = "table_protected" if reg.kind == "table" else "figure_protected"
                        b.skip_translation = True
                        break

            # Urutkan blok akhir sesuai urutan baca
            def _block_sort_key(b: TextBlockItem) -> Tuple[int, int, float, float]:
                if b.role == "watermark":
                    return (9, 0, b.bbox[1], b.bbox[0])
                if b.role == "footer":
                    return (8, 0, b.bbox[1], b.bbox[0])
                col = _line_col_index(b.bbox, pw, num_cols)
                if b.bbox[1] < ph * 0.28 and col == -1:
                    return (0, 0, b.bbox[1], b.bbox[0])
                if col == -1:
                    return (1 if b.bbox[1] < ph * 0.5 else 3, 0, b.bbox[1], b.bbox[0])
                return (2, col, b.bbox[1], b.bbox[0])

            ordered_blocks = sorted(raw_blocks, key=_block_sort_key)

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
