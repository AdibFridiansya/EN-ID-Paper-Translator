"""Model data terstruktur untuk ekstraksi layout, blok teks, gambar, dan hasil terjemahan."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Literal, Optional, Tuple

BBox = Tuple[float, float, float, float]  # (x0, y0, x1, y1)
RGBTuple = Tuple[int, int, int]

BlockRole = Literal[
    "banner",
    "title",
    "authors",
    "metadata",
    "heading",
    "body",
    "caption",
    "callout",
    "footer",
    "watermark",
    "reference",
    "figure_text",
]

FigureAction = Literal["keep", "translate"]


@dataclass
class SpanStyle:
    font_name: str = "Times New Roman"
    font_size: float = 9.5
    is_bold: bool = False
    is_italic: bool = False
    is_serif: bool = True
    color_rgb: RGBTuple = (0, 0, 0)


@dataclass
class TextBlockItem:
    """Satu blok teks pada halaman PDF dengan metadata posisi dan gaya."""

    block_id: str
    page_num: int
    bbox: BBox
    original_text: str
    translated_text: str = ""
    role: BlockRole = "body"
    primary_style: SpanStyle = field(default_factory=SpanStyle)
    run_in_prefix: str = ""
    run_in_style: Optional[SpanStyle] = None
    bg_rgb: Optional[RGBTuple] = None
    alignment: str = "left"  # left | center | right | justify
    column_index: int = 0
    inside_figure_id: Optional[str] = None
    skip_translation: bool = False

    def effective_text(self) -> str:
        return self.translated_text.strip() if self.translated_text.strip() else self.original_text


@dataclass
class FigureRegion:
    """Area gambar/diagram beserta caption terkait pada halaman."""

    figure_id: str
    page_num: int
    bbox: BBox
    caption_block_id: Optional[str] = None
    caption_text: str = ""
    has_vector_text: bool = False
    is_raster: bool = False
    action: FigureAction = "keep"
    ai_reason: str = ""
    thumbnail_png: bytes = b""


@dataclass
class PageLayoutData:
    """Representasi lengkap satu halaman PDF."""

    page_num: int
    width: float
    height: float
    num_columns: int = 1
    blocks: List[TextBlockItem] = field(default_factory=list)
    figures: List[FigureRegion] = field(default_factory=list)


@dataclass
class DocumentAnalysis:
    """Hasil analisis seluruh dokumen PDF sebelum/sesudah terjemahan."""

    source_path: str
    total_pages: int
    pages: List[PageLayoutData] = field(default_factory=list)
    block_lookup: Dict[str, TextBlockItem] = field(default_factory=dict)
    figure_lookup: Dict[str, FigureRegion] = field(default_factory=dict)

    def rebuild_lookups(self) -> None:
        self.block_lookup = {}
        self.figure_lookup = {}
        for p in self.pages:
            for b in p.blocks:
                self.block_lookup[b.block_id] = b
            for f in p.figures:
                self.figure_lookup[f.figure_id] = f
