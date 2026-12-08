"""Rekonstruksi PDF layout-preserving: tipografi presisi, render variabel LaTeX inline, & proteksi 100% Gambar/Tabel/Persamaan."""

from __future__ import annotations

import html
import re
from typing import Callable, List, Optional

import pymupdf as fitz  # PyMuPDF

from .config import AppConfig
from .models import DocumentAnalysis, RGBTuple, SpanStyle, TextBlockItem

# Pemetaan simbol LaTeX ke Unicode matematika standar
LATEX_SYMBOLS = {
    r"\alpha": "α", r"\beta": "β", r"\gamma": "γ", r"\delta": "δ",
    r"\epsilon": "ϵ", r"\varepsilon": "ε", r"\zeta": "ζ", r"\eta": "η",
    r"\theta": "θ", r"\vartheta": "ϑ", r"\iota": "ι", r"\kappa": "κ",
    r"\lambda": "λ", r"\mu": "μ", r"\nu": "ν", r"\xi": "ξ",
    r"\pi": "π", r"\rho": "ρ", r"\sigma": "σ", r"\tau": "τ",
    r"\upsilon": "υ", r"\phi": "ϕ", r"\varphi": "φ", r"\chi": "χ",
    r"\psi": "ψ", r"\omega": "ω",
    r"\Gamma": "Γ", r"\Delta": "Δ", r"\Theta": "Θ", r"\Lambda": "Λ",
    r"\Xi": "Ξ", r"\Pi": "Π", r"\Sigma": "Σ", r"\Upsilon": "Υ",
    r"\Phi": "Φ", r"\Psi": "Ψ", r"\Omega": "Ω",
    r"\pm": "±", r"\mp": "∓", r"\times": "×", r"\cdot": "·", r"\div": "÷",
    r"\leq": "≤", r"\le": "≤", r"\geq": "≥", r"\ge": "≥",
    r"\neq": "≠", r"\ne": "≠", r"\approx": "≈", r"\sim": "∼",
    r"\simeq": "≃", r"\equiv": "≡", r"\propto": "∝", r"\infty": "∞",
    r"\partial": "∂", r"\nabla": "∇", r"\sum": "∑", r"\prod": "∏",
    r"\int": "∫", r"\in": "∈", r"\notin": "∉", r"\subset": "⊂",
    r"\subseteq": "⊆", r"\cup": "∪", r"\cap": "∩", r"\forall": "∀",
    r"\exists": "∃", r"\rightarrow": "→", r"\to": "→", r"\leftarrow": "←",
    r"\leftrightarrow": "↔", r"\Rightarrow": "⇒", r"\Leftrightarrow": "⇔",
    r"\circ": "°", r"\degree": "°", r"\prime": "′", r"\ldots": "…",
    r"\cdots": "⋯", r"\perp": "⊥", r"\parallel": "∥", r"\angle": "∠",
    r"\otimes": "⊗", r"\oplus": "⊕", r"\dagger": "†", r"\ast": "*",
    r"\star": "⋆", r"\hat": "", r"\tilde": "", r"\bar": "", r"\vec": "",
}

INLINE_MATH_RE = re.compile(r"(?<!\\)\$([^$\n]+?)(?<!\\)\$")


def _rgb_hex(rgb: RGBTuple) -> str:
    return f"#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}"


def _convert_latex_expr_to_html(expr: str) -> str:
    """Mengubah ekspresi LaTeX inline (isi $...$) menjadi HTML tipografi matematika (serif italic, sub/sup, simbol)."""
    # Pulihkan karakter kontrol SEBELUM strip() agar \theta/\beta/\frac/\rho/\nabla tidak terpotong oleh strip()
    s = (
        expr.replace("\t", r"\t")
        .replace("\b", r"\b")
        .replace("\f", r"\f")
        .replace("\r", r"\r")
        .replace("\n", r"\n")
        .strip(" ")
    )

    # \frac{a}{b} -> (a/b)
    s = re.sub(r"\\frac\s*\{([^{}]+)\}\s*\{([^{}]+)\}", r"(\1/\2)", s)
    # \sqrt{x} -> √(x)
    s = re.sub(r"\\sqrt\s*\{([^{}]+)\}", r"√(\1)", s)

    # Simpan blok \mathrm / \text / \mathbf / \boldsymbol dengan placeholder aman
    tokens: List[str] = []

    def _stash(html_fragment: str) -> str:
        idx = len(tokens)
        tokens.append(html_fragment)
        return f"\x00TOK{idx}\x00"

    s = re.sub(
        r"\\(?:mathrm|text|operatorname)\s*\{([^{}]+)\}",
        lambda m: _stash(f'<span style="font-style:normal;">{html.escape(m.group(1))}</span>'),
        s,
    )
    s = re.sub(
        r"\\(?:mathbf|bf)\s*\{([^{}]+)\}",
        lambda m: _stash(f'<span style="font-style:normal;font-weight:bold;">{html.escape(m.group(1))}</span>'),
        s,
    )
    s = re.sub(
        r"\\(?:boldsymbol|bm)\s*\{([^{}]+)\}",
        lambda m: _stash(f'<span style="font-style:italic;font-weight:bold;">{html.escape(m.group(1))}</span>'),
        s,
    )

    # Ganti perintah simbol LaTeX terpanjang lebih dahulu
    for cmd in sorted(LATEX_SYMBOLS.keys(), key=len, reverse=True):
        s = re.sub(re.escape(cmd) + r"(?![A-Za-z])", LATEX_SYMBOLS[cmd], s)

    # Hapus spasi LaTeX (\, \; \: \!) dan backslash tak dikenal
    s = re.sub(r"\\[,;:!\s]", " ", s)
    s = s.replace(r"\left", "").replace(r"\right", "")

    # Escape HTML sebelum membungkus sub/sup & variabel italic
    s = html.escape(s)

    # Superscript ^{...} dan ^x
    s = re.sub(r"\^\{([^{}]+)\}", lambda m: f"<sup>{m.group(1)}</sup>", s)
    s = re.sub(r"\^([A-Za-z0-9°′*+\-])", lambda m: f"<sup>{m.group(1)}</sup>", s)

    # Subscript _{...} dan _x
    s = re.sub(r"_\{([^{}]+)\}", lambda m: f"<sub>{m.group(1)}</sub>", s)
    s = re.sub(r"_([A-Za-z0-9+\-])", lambda m: f"<sub>{m.group(1)}</sub>", s)

    # Hapus sisa kurung kurawal pengelompokan LaTeX
    s = s.replace("{", "").replace("}", "")

    # Miringkan variabel huruf Latin di luar tag HTML dan placeholder
    parts = re.split(r"(<[^>]+>|\x00TOK\d+\x00)", s)
    styled_parts: List[str] = []
    for part in parts:
        if not part:
            continue
        if part.startswith("<") or part.startswith("\x00TOK"):
            styled_parts.append(part)
        else:
            # Variabel 1-2 huruf atau huruf tunggal di dalam rumus dimiringkan sesuai konvensi LaTeX
            styled_parts.append(re.sub(r"([A-Za-z]+)", r"<i>\1</i>", part))
    out = "".join(styled_parts)

    # Kembalikan placeholder
    for idx, frag in enumerate(tokens):
        out = out.replace(f"\x00TOK{idx}\x00", frag)

    return f'<span style="font-family:\'Times New Roman\',Georgia,serif;">{out}</span>'


def render_inline_latex_to_html(text: str) -> str:
    """Mengonversi seluruh blok teks prosa menjadi HTML aman sambil merender LaTeX inline `$...$`."""
    chunks: List[str] = []
    last_end = 0
    for m in INLINE_MATH_RE.finditer(text):
        if m.start() > last_end:
            plain = text[last_end : m.start()].replace(r"\$", "$")
            chunks.append(html.escape(plain))
        chunks.append(_convert_latex_expr_to_html(m.group(1)))
        last_end = m.end()
    if last_end < len(text):
        plain = text[last_end:].replace(r"\$", "$")
        chunks.append(html.escape(plain))
    return "".join(chunks).replace("\n", "<br/>")


def _select_font_family(st: SpanStyle) -> str:
    """Memilih keluarga font Windows yang paling dekat dengan template font asli paper."""
    if st.is_condensed and not st.is_serif:
        return '"Arial Narrow", "Segoe UI", Arial, sans-serif'
    if not st.is_serif:
        return '"Segoe UI", Arial, Helvetica, sans-serif'
    low = st.font_name.lower()
    if "georgia" in low or "palatino" in low or "book" in low:
        return 'Georgia, "Times New Roman", serif'
    return '"Times New Roman", Georgia, serif'


def _build_block_html(block: TextBlockItem) -> str:
    """Membentuk HTML terformat dengan gaya heading, run-in subheading, indent, dan inline LaTeX."""
    text = block.effective_text().strip()
    st = block.primary_style

    if st.is_all_caps and block.role in ("heading", "banner"):
        text = text.upper()

    # Tangani inline run-in heading (mis. "Rute Teknis: Pendekatan ini...")
    if block.run_in_prefix and block.run_in_style and ":" in text:
        idx = text.find(":")
        if 1 <= idx <= 135:
            head_html = render_inline_latex_to_html(text[: idx + 1])
            tail_html = render_inline_latex_to_html(text[idx + 1 :])
            rs = block.run_in_style
            head_weight = "bold" if rs.is_bold else "normal"
            head_style = "italic" if rs.is_italic else "normal"
            head_span = (
                f'<span style="color:{_rgb_hex(rs.color_rgb)};'
                f'font-family:{_select_font_family(rs)};'
                f'font-weight:{head_weight};font-style:{head_style};">{head_html}</span>'
            )
            body_html = f"{head_span}{tail_html}"
        else:
            body_html = render_inline_latex_to_html(text)
    else:
        body_html = render_inline_latex_to_html(text)

    font_weight = "bold" if st.is_bold else "normal"
    font_style = "italic" if st.is_italic else "normal"
    font_variant = "small-caps" if (st.is_small_caps and block.role == "heading") else "normal"
    indent_css = f"text-indent:{block.first_line_indent:.2f}pt;" if block.first_line_indent >= 4.0 and block.role == "body" else ""

    return (
        f'<div style="color:{_rgb_hex(st.color_rgb)};'
        f'font-weight:{font_weight};font-style:{font_style};'
        f'font-variant:{font_variant};text-align:{block.alignment};{indent_css}">{body_html}</div>'
    )


def _insert_fitted_html(
    page: fitz.Page,
    rect: fitz.Rect,
    block: TextBlockItem,
    min_scale: float = 0.84,
) -> None:
    """Menyisipkan HTML ke rect asli dengan menjaga ukuran font seragam dan mengisi ruang vertikal dengan rapi."""
    st = block.primary_style
    font_family = _select_font_family(st)
    html_str = _build_block_html(block)

    target_rect = fitz.Rect(rect)
    if block.role in ("body", "caption", "metadata"):
        target_rect.y1 += 2.0
        target_rect.x1 += 1.2

    base_size = max(5.5, st.font_size)
    orig_lh = max(1.04, min(1.48, block.line_height_ratio))

    def _make_css(fs: float, lh: float) -> str:
        return (
            f"body, div {{ font-family: {font_family}; font-size: {fs:.2f}pt; "
            f"line-height: {lh:.3f}; margin: 0; padding: 0; }}"
        )

    # Coba render langsung dengan ukuran & line-height persis template asli (tanpa mengecilkan font dulu)
    try:
        spare, _scale = page.insert_htmlbox(
            target_rect,
            html_str,
            css=_make_css(base_size, orig_lh),
            scale_low=0.98,
        )
        if spare >= 0:
            return
    except TypeError:
        pass

    # Jika sedikit meluber, coba sedikit rapatkan line-height terlebih dahulu sebelum mengecilkan font
    tight_lh = max(1.02, orig_lh * 0.94)
    try:
        spare, _scale = page.insert_htmlbox(
            target_rect,
            html_str,
            css=_make_css(base_size, tight_lh),
            scale_low=min_scale,
        )
        if spare >= 0:
            return
        # Fallback terakhir bila teks benar-benar padat
        expanded = fitz.Rect(target_rect)
        expanded.y1 += 3.5
        page.insert_htmlbox(expanded, html_str, css=_make_css(base_size, tight_lh), scale_low=0.62)
    except TypeError:
        scale = 1.0
        while scale >= min_scale:
            res = page.insert_htmlbox(target_rect, html_str, css=_make_css(base_size * scale, tight_lh))
            spare = res[0] if isinstance(res, tuple) else res
            if spare >= 0:
                return
            scale -= 0.04
        page.insert_htmlbox(target_rect, html_str, css=_make_css(base_size * 0.72, tight_lh))


def rebuild_translated_pdf(
    analysis: DocumentAnalysis,
    output_path: str,
    config: AppConfig,
    progress_cb: Optional[Callable[[int, int, str], None]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
) -> str:
    """Membangun PDF output dengan menjaga 100% Gambar, Tabel, Persamaan asli serta tipografi template."""
    doc = fitz.open(analysis.source_path)
    try:
        total_pages = len(doc)

        for page_idx in range(total_pages):
            if cancel_check and cancel_check():
                raise RuntimeError("Konversi dibatalkan oleh pengguna.")
            page = doc[page_idx]
            p_data = analysis.pages[page_idx]
            if progress_cb:
                progress_cb(page_idx, total_pages, f"Menyusun layout halaman {page_idx + 1}/{total_pages}...")

            protected_rects = [fitz.Rect(r.bbox) for r in p_data.protected_regions]
            blocks_to_render: List[TextBlockItem] = []

            for blk in p_data.blocks:
                blk_rect = fitz.Rect(blk.bbox)
                if blk_rect.is_empty or blk_rect.width <= 1.0 or blk_rect.height <= 1.0:
                    continue

                if blk.role == "watermark":
                    if config.remove_ieee_watermark:
                        page.add_redact_annot(blk_rect, fill=None)
                    continue

                # Lindungi Gambar, Tabel, Persamaan, Referensi, dan blok skip lainnya
                if blk.skip_translation or blk.role in (
                    "figure_protected",
                    "table_protected",
                    "equation_protected",
                    "reference",
                ):
                    continue

                # Pengaman spasial tambahan terhadap area Gambar/Tabel/Persamaan
                if blk.role not in ("caption", "banner", "callout"):
                    blk_area = max(1.0, blk_rect.get_area())
                    hits_protected = False
                    for pr in protected_rects:
                        inter = fitz.Rect(blk_rect).intersect(pr)
                        if not inter.is_empty and (inter.get_area() / blk_area) > 0.40:
                            hits_protected = True
                            break
                    if hits_protected:
                        continue

                page.add_redact_annot(blk_rect, fill=None)
                blocks_to_render.append(blk)

            # Hapus teks asli saja (pertahankan gambar, tabel, persamaan, kotak latar, dan garis!)
            page.apply_redactions(
                images=fitz.PDF_REDACT_IMAGE_NONE,
                graphics=fitz.PDF_REDACT_LINE_ART_NONE,
            )

            for blk in blocks_to_render:
                _insert_fitted_html(
                    page=page,
                    rect=fitz.Rect(blk.bbox),
                    block=blk,
                    min_scale=config.min_font_scale,
                )

        doc.save(output_path, garbage=4, deflate=True)
    finally:
        doc.close()

    if progress_cb:
        progress_cb(total_pages, total_pages, f"PDF berhasil disimpan ke {output_path}")
    return output_path
