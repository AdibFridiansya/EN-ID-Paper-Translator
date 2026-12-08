"""Konfigurasi aplikasi, aturan terminologi, dan penyimpanan pengaturan lokal."""

from __future__ import annotations

import json
import os
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import List, Union


def get_app_dir() -> Path:
    """Mengembalikan direktori root aplikasi (mendukung mode script maupun .exe PyInstaller)."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


APP_NAME = "JurnalTrans ID"
APP_VERSION = "1.0.0"
CONFIG_FILE = get_app_dir() / "config.json"

DEFAULT_PROVIDER = "gemini"  # "gemini" | "openrouter"

DEFAULT_MODEL = "gemini-4-hydrogen"

AVAILABLE_MODELS = [
    "gemini-4-hydrogen",
    "gemini-4-neon",
    "gemini-4-carbon",
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-3.5-flash",
    "gemini-3.8-flash",
]

DEFAULT_OPENROUTER_MODEL = "openrouter/free"

OPENROUTER_FREE_MODELS = [
    "openrouter/free",
    "google/gemma-4-31b-it:free",
    "google/gemma-4-26b-a4b-it:free",
    "nvidia/nemotron-3-ultra-550b-a55b:free",
    "nvidia/nemotron-3.5-super-vl:free",
    "nvidia/nemotron-3.5-lightning:free",
]

DEFAULT_KEEP_ENGLISH_TERMS: List[str] = [
    "Direct-to-Smartphone",
    "Internet of Things (IoT)",
    "IoT-NTN",
    "NR-NTN",
    "Mobile Satellite Services (MSS)",
    "Low Earth Orbit (LEO)",
    "high-dynamic",
    "air interface",
    "space-ground",
    "spaceborne",
    "ultra-large array",
    "multi-beam",
    "on-demand scheduling",
    "extremely narrow beam",
    "random access (RA)",
    "high-integration",
    "high-density",
    "blind area",
    "blind spot",
    "ubiquitous coverage",
    "seamless",
    "path loss",
    "phased-array antenna",
    "ground base station (BS)",
    "co-frequency sharing",
    "gateway",
    "elevation angle",
    "Doppler frequency offset",
    "subcarrier",
    "OFDM",
    "preamble sequence",
    "Time Advance (TA)",
    "ephemeris",
    "Zadoff-Chu (ZC)",
    "cyclic prefix (CP)",
    "CSI-RS",
    "PSS",
    "Slotted-ALOHA",
    "wing-array",
    "solar wing",
    "tight coupling",
    "shared aperture",
    "microstrip",
    "sparse array",
    "digital beamforming",
    "field of view (FOV)",
    "spot beam",
    "conformal",
    "circularly polarized",
    "linearly polarized",
    "Planar Inverted-F Antenna (PIFA)",
    "eccentric feed",
    "coupling feed",
    "bridge coupler",
    "reconfigurable SoC",
    "power amplifier",
    "low-noise amplifier",
    "baseband",
    "handover",
    "beam splicing",
    "transparent forwarding",
]

DEFAULT_SECTION_MAP = {
    "ABSTRACT": "ABSTRAK",
    "INTRODUCTION": "PENDAHULUAN",
    "CONCLUSION": "KESIMPULAN",
    "REFERENCES": "REFERENSI",
    "BIOGRAPHIES": "BIOGRAFI",
    "ACKNOWLEDGMENT": "UCAPAN TERIMA KASIH",
    "ACKNOWLEDGMENTS": "UCAPAN TERIMA KASIH",
}


@dataclass
class AppConfig:
    """Menyimpan preferensi pengguna dan aturan terjemahan."""

    provider: str = DEFAULT_PROVIDER
    gemini_api_key: str = ""
    model_name: str = DEFAULT_MODEL
    openrouter_api_key: str = ""
    openrouter_model: str = DEFAULT_OPENROUTER_MODEL
    domain_profile: str = "Teknik, Telekomunikasi & Ilmu Komputer (IEEE Style)"
    keep_english_terms: List[str] = field(default_factory=lambda: list(DEFAULT_KEEP_ENGLISH_TERMS))
    custom_term_mappings: str = (
        "Technical Routes = Rute Teknis\n"
        "Challenges = Tantangan\n"
        "Key Technologies = Teknologi Kunci\n"
        "Joint Coverage = Cakupan Gabungan\n"
        "Satellite Base Station Networking = Jaringan Base Station Satelit\n"
        "corresponding author = penulis korespondensi\n"
        "Date of Publication = Tanggal Publikasi\n"
        "Date of Current Version = Tanggal Versi Terkini"
    )
    remove_ieee_watermark: bool = True
    keep_references_original: bool = True
    min_font_scale: float = 0.84
    last_output_dir: str = str(get_app_dir() / "output")

    def active_api_key(self) -> str:
        return self.openrouter_api_key if self.provider == "openrouter" else self.gemini_api_key

    def active_model(self) -> str:
        return self.openrouter_model if self.provider == "openrouter" else self.model_name

    def save(self, path: Union[str, Path] = CONFIG_FILE) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            json.dump(asdict(self), f, indent=2, ensure_ascii=False)

    @classmethod
    def load(cls, path: Union[str, Path] = CONFIG_FILE) -> "AppConfig":
        p = Path(path)
        if not p.exists():
            cfg = cls()
            os.makedirs(cfg.last_output_dir, exist_ok=True)
            return cfg
        try:
            with open(p, "r", encoding="utf-8") as f:
                data = json.load(f)
            valid_fields = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
            cfg = cls(**valid_fields)
            os.makedirs(cfg.last_output_dir, exist_ok=True)
            return cfg
        except Exception:
            return cls()
