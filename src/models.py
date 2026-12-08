"""Model data terstruktur untuk ekstraksi layout, tipografi presisi, gambar, tabel, dan persamaan."""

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
    "figure_protected",
    "table_protected",
    "equation_protected",
]


@dataclass
class SpanStyle:
    font_name: str = "Times New Roman"
    font_size: float = 9.5
    is_bold: bool = False
    is_italic: bool = False
    is_serif: bool = True
    is_condensed: bool = False
    is_small_caps: bool = False
    is_all_caps: bool = False
    color_rgb: RGBTuple = (0, 0, 0)


@dataclass
class TextBlockItem:
    """Satu blok teks pada halaman PDF dengan metrik tipografi & geometri persis aslinya."""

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
    alignment: str = "justify"  # left | center | right | justify
    first_line_indent: float = 0.0
    line_height_ratio: float = 1.15
    line_count: int = 1
    target_chars: int = 0
    column_index: int = 0
    skip_translation: bool = False

    def effective_text(self) -> str:
        return self.translated_text.strip() if self.translated_text.strip() else self.original_text


@dataclass
class ProtectedRegion:
    """Area yang wajib dipertahankan 100% original (Gambar, Tabel, atau Persamaan)."""

    region_id: str
    page_num: int
    kind: Literal["figure", "table", "equation"]
    bbox: BBox
    caption_block_id: Optional[str] = None


@dataclass
class PageLayoutData:
    """Representasi lengkap satu halaman PDF."""

    page_num: int
    width: float
    height: float
    num_columns: int = 1
    blocks: List[TextBlockItem] = field(default_factory=list)
    protected_regions: List[ProtectedRegion] = field(default_factory=list)


@dataclass
class DocumentAnalysis:
    """Hasil analisis seluruh dokumen PDF sebelum/sesudah terjemahan."""

    source_path: str
    total_pages: int
    pages: List[PageLayoutData] = field(default_factory=list)
    block_lookup: Dict[str, TextBlockItem] = field(default_factory=dict)

    def rebuild_lookups(self) -> None:
        self.block_lookup = {}
        for p in self.pages:
            for b in p.blocks:
                self.block_lookup[b.block_id] = b
