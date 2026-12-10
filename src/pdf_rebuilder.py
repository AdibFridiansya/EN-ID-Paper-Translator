"""Rekonstruksi PDF layout-preserving: anti-overlap ketat, tipografi presisi, render LaTeX lengkap, & proteksi 100% elemen non-prosa."""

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
    r"\pi": "π", r"\rho": "ρ", r"\varrho": "ϱ", r"\sigma": "σ",
    r"\tau": "τ", r"\upsilon": "υ", r"\phi": "ϕ", r"\varphi": "φ",
    r"\chi": "χ", r"\psi": "ψ", r"\omega": "ω",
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
    r"\star": "⋆",
}

# Aksen LaTeX -> Unicode combining marks
LATEX_ACCENTS = {
    "hat": "\u0302",
    "widehat": "\u0302",
    "bar": "\u0304",
    "overline": "\u0304",
    "tilde": "\u0303",
    "widetilde": "\u0303",
    "vec": "\u20d7",
    "dot": "\u0307",
    "ddot": "\u0308",
}

INLINE_MATH_RE = re.compile(r"(?<!\\)\$([^$\n]+?)(?<!\\)\$")


def _rgb_hex(rgb: RGBTuple) -> str:
    return f"#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}"


def _apply_latex_accents(s: str) -> str:
    """Mengubah \\hat{X}, \\dot{x}, \\ddot{\\delta}, \\bar{r}, \\vec{r} menjadi karakter dengan combining mark."""
    for cmd, comb in LATEX_ACCENTS.items():
        # Bentuk \cmd{...}
        s = re.sub(
            rf"\\{cmd}\s*\{{([^{{}}]+)\}}",
            lambda m, c=comb: m.group(1) + c,
            s,
        )
        # Bentuk \cmd\alpha atau \cmd x (tanpa kurung kurawal)
        s = re.sub(
            rf"\\{cmd}\s*([A-Za-zα-ωΑ-Ω])",
            lambda m, c=comb: m.group(1) + c,
            s,
        )
    return s


def _convert_latex_expr_to_html(expr: str) -> str:
    """Mengubah ekspresi LaTeX inline (isi $...$) menjadi HTML tipografi matematika tanpa backslash tersisa."""
    s = (
        expr.replace("\t", r"\t")
        .replace("\b", r"\b")
        .replace("\f", r"\f")
        .replace("\r", r"\r")
        .replace("\n", r"\n")
        .strip(" ")
    )

    s = re.sub(r"\\frac\s*\{([^{}]+)\}\s*\{([^{}]+)\}", r"(\1/\2)", s)
    s = re.sub(r"\\sqrt\s*\{([^{}]+)\}", r"√(\1)", s)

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

    # Ganti simbol Yunani & operator dulu agar \ddot{\delta} -> \ddot{δ} -> δ̈
    for cmd in sorted(LATEX_SYMBOLS.keys(), key=len, reverse=True):
        s = re.sub(re.escape(cmd) + r"(?![A-Za-z])", LATEX_SYMBOLS[cmd], s)

    # Terapkan aksen (\hat, \dot, \ddot, \bar, \vec, \tilde)
    s = _apply_latex_accents(s)

    # Hapus spasi LaTeX & sisa command tak dikenal agar tidak pernah tercetak literal "\xyz"
    s = re.sub(r"\\[,;:!\s]", " ", s)
    s = s.replace(r"\left", "").replace(r"\right", "")
    s = re.sub(r"\\[A-Za-z]+", "", s)

    s = html.escape(s)

    s = re.sub(r"\^\{([^{}]+)\}", lambda m: f"<sup>{m.group(1)}</sup>", s)
    s = re.sub(r"\^([A-Za-z0-9°′*+\-])", lambda m: f"<sup>{m.group(1)}</sup>", s)

    s = re.sub(r"_\{([^{}]+)\}", lambda m: f"<sub>{m.group(1)}</sub>", s)
    s = re.sub(r"_([A-Za-z0-9+\-])", lambda m: f"<sub>{m.group(1)}</sub>", s)

    s = s.replace("{", "").replace("}", "")

    parts = re.split(r"(<[^>]+>|\x00TOK\d+\x00)", s)
    styled_parts: List[str] = []
    for part in parts:
        if not part:
            continue
        if part.startswith("<") or part.startswith("\x00TOK"):
            styled_parts.append(part)
        else:
            styled_parts.append(re.sub(r"([A-Za-z]+)", r"<i>\1</i>", part))
    out = "".join(styled_parts)

    for idx, frag in enumerate(tokens):
        out = out.replace(f"\x00TOK{idx}\x00", frag)

    return f'<span style="font-family:\'Times New Roman\',Georgia,serif;">{out}</span>'


def render_inline_latex_to_html(text: str) -> str:
    """Mengonversi seluruh blok teks prosa menjadi HTML aman sambil merender LaTeX inline `$...$` dan membersihkan sisa backslash."""
    chunks: List[str] = []
    last_end = 0
    for m in INLINE_MATH_RE.finditer(text):
        if m.start() > last_end:
            plain = text[last_end : m.start()].replace(r"\$", "$")
            # Tangani juga simbol LaTeX yang lupa dibungkus $...$ (mis. \kappa, \ddot\delta)
            for cmd in sorted(LATEX_SYMBOLS.keys(), key=len, reverse=True):
                if cmd in plain:
                    plain = re.sub(re.escape(cmd) + r"(?![A-Za-z])", LATEX_SYMBOLS[cmd], plain)
            plain = _apply_latex_accents(plain)
            plain = re.sub(r"\\[A-Za-z]+", "", plain)
            chunks.append(html.escape(plain))
        chunks.append(_convert_latex_expr_to_html(m.group(1)))
        last_end = m.end()
    if last_end < len(text):
        plain = text[last_end:].replace(r"\$", "$")
        for cmd in sorted(LATEX_SYMBOLS.keys(), key=len, reverse=True):
            if cmd in plain:
                plain = re.sub(re.escape(cmd) + r"(?![A-Za-z])", LATEX_SYMBOLS[cmd], plain)
        plain = _apply_latex_accents(plain)
        plain = re.sub(r"\\[A-Za-z]+", "", plain)
        chunks.append(html.escape(plain))
    return "".join(chunks).replace("\n", "<br/>")


def _select_font_family(st: SpanStyle) -> str:
    if st.is_condensed and not st.is_serif:
        return '"Arial Narrow", "Segoe UI", Arial, sans-serif'
    if not st.is_serif:
        return '"Segoe UI", Arial, Helvetica, sans-serif'
    low = st.font_name.lower()
    if "georgia" in low or "palatino" in low or "book" in low:
        return 'Georgia, "Times New Roman", serif'
    return '"Times New Roman", Georgia, serif'


def _build_block_html(block: TextBlockItem) -> str:
    text = block.effective_text().strip()
    st = block.primary_style

    if st.is_all_caps and block.role in ("heading", "banner"):
        text = text.upper()

    # Tangani run-in heading baik pemisah ":" maupun " - " / "—" (seperti "Abstrak - ...", "Kata Kunci - ...")
    body_html: Optional[str] = None
    if block.run_in_prefix and block.run_in_style:
        split_idx = -1
        for sep in (":", " - ", " — ", " – "):
            pos = text.find(sep)
            if 1 <= pos <= 130:
                split_idx = pos + len(sep)
                break
        if split_idx > 0:
            head_html = render_inline_latex_to_html(text[:split_idx])
            tail_html = render_inline_latex_to_html(text[split_idx:])
            rs = block.run_in_style
            head_weight = "bold" if rs.is_bold else "normal"
            head_style = "italic" if rs.is_italic else "normal"
            head_span = (
                f'<span style="color:{_rgb_hex(rs.color_rgb)};'
                f'font-family:{_select_font_family(rs)};'
                f'font-weight:{head_weight};font-style:{head_style};">{head_html}</span>'
            )
            body_html = f"{head_span}{tail_html}"

    if body_html is None:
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
    max_y1: float,
    min_scale: float = 0.80,
) -> None:
    """Menyisipkan HTML ke rect asli dengan batas bawah ketat (`max_y1`) agar TIDAK pernah menabrak blok di bawahnya."""
    st = block.primary_style
    font_family = _select_font_family(st)
    html_str = _build_block_html(block)

    target_rect = fitz.Rect(rect)
    if block.role in ("body", "caption", "metadata"):
        target_rect.y1 = min(max_y1, target_rect.y1 + 1.8)
        target_rect.x1 += 1.0
    else:
        target_rect.y1 = min(max_y1, target_rect.y1 + 1.0)

    if target_rect.y1 <= target_rect.y0 + 3.0:
        target_rect.y1 = rect.y1

    base_size = max(5.5, st.font_size)
    orig_lh = max(1.04, min(1.45, block.line_height_ratio))

    def _make_css(fs: float, lh: float) -> str:
        return (
            f"body, div {{ font-family: {font_family}; font-size: {fs:.2f}pt; "
            f"line-height: {lh:.3f}; margin: 0; padding: 0; }}"
        )

    try:
        spare, _scale = page.insert_htmlbox(
            target_rect,
            html_str,
            css=_make_css(base_size, orig_lh),
            scale_low=0.96,
        )
        if spare >= 0:
            return
    except TypeError:
        pass

    tight_lh = max(1.02, orig_lh * 0.93)
    try:
        spare, _scale = page.insert_htmlbox(
            target_rect,
            html_str,
            css=_make_css(base_size, tight_lh),
            scale_low=min_scale,
        )
        if spare >= 0:
            return
        # Jika tetap sempit, kecilkan font lagi tetapi TETAP patuhi max_y1 agar tidak menabrak blok di bawah!
        page.insert_htmlbox(target_rect, html_str, css=_make_css(base_size, tight_lh), scale_low=0.58)
    except TypeError:
        scale = 1.0
        while scale >= 0.60:
            res = page.insert_htmlbox(target_rect, html_str, css=_make_css(base_size * scale, tight_lh))
            spare = res[0] if isinstance(res, tuple) else res
            if spare >= 0:
                return
            scale -= 0.04
        page.insert_htmlbox(target_rect, html_str, css=_make_css(base_size * 0.62, tight_lh))


def rebuild_translated_pdf(
    analysis: DocumentAnalysis,
    output_path: str,
    config: AppConfig,
    progress_cb: Optional[Callable[[int, int, str], None]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
) -> str:
    """Membangun PDF output dengan proteksi 100% Gambar/Axis/Tabel/Persamaan/Penulis serta anti-overlap antarblok."""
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

                if blk.skip_translation or blk.role in (
                    "figure_protected",
                    "table_protected",
                    "equation_protected",
                    "authors",
                    "reference",
                ):
                    continue

                # Pengaman spasial terhadap area Gambar/Axis/Tabel/Persamaan
                if blk.role not in ("caption", "banner", "callout"):
                    blk_area = max(1.0, blk_rect.get_area())
                    hits_protected = False
                    for pr in protected_rects:
                        inter = fitz.Rect(blk_rect).intersect(pr)
                        if not inter.is_empty and (inter.get_area() / blk_area) > 0.35:
                            hits_protected = True
                            break
                    if hits_protected:
                        continue

                # Pengaman anti-duplikat: jangan render dua blok yang saling bertumpuk > 35%
                is_dup_overlap = False
                for existing in blocks_to_render:
                    ex_rect = fitz.Rect(existing.bbox)
                    inter = fitz.Rect(blk_rect).intersect(ex_rect)
                    if not inter.is_empty:
                        min_area = max(1.0, min(blk_rect.get_area(), ex_rect.get_area()))
                        if (inter.get_area() / min_area) > 0.35:
                            is_dup_overlap = True
                            break
                if is_dup_overlap:
                    continue

                page.add_redact_annot(blk_rect, fill=None)
                blocks_to_render.append(blk)

            page.apply_redactions(
                images=fitz.PDF_REDACT_IMAGE_NONE,
                graphics=fitz.PDF_REDACT_LINE_ART_NONE,
            )

            # Kumpulkan semua batas atas rintangan (blok lain + area terlindungi) untuk menghitung max_y1 tiap blok
            all_obstacles: List[fitz.Rect] = [fitz.Rect(b.bbox) for b in p_data.blocks] + protected_rects

            for blk in blocks_to_render:
                rect = fitz.Rect(blk.bbox)
                max_y1 = float(page.rect.height) - 10.0
                for obs in all_obstacles:
                    if obs == rect:
                        continue
                    # Hanya perhitungkan rintangan di jalur horizontal yang sama dan berada tepat di bawah `rect`
                    h_ov = min(rect.x1, obs.x1) - max(rect.x0, obs.x0)
                    if h_ov > 8.0 and obs.y0 >= rect.y1 - 2.0:
                        max_y1 = min(max_y1, obs.y0 - 1.5)

                _insert_fitted_html(
                    page=page,
                    rect=rect,
                    block=blk,
                    max_y1=max(rect.y1, max_y1),
                    min_scale=config.min_font_scale,
                )

        doc.save(output_path, garbage=4, deflate=True)
    finally:
        doc.close()

    if progress_cb:
        progress_cb(total_pages, total_pages, f"PDF berhasil disimpan ke {output_path}")
    return output_path
