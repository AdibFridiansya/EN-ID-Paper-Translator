"""Mesin penerjemah konteks-sadar dan klasifikasi gambar berbasis Google Gemini API."""

from __future__ import annotations

import json
import re
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

from google import genai
from google.genai import types

from .config import AppConfig, DEFAULT_MODEL, DEFAULT_SECTION_MAP
from .models import DocumentAnalysis, FigureRegion, TextBlockItem


class ConversionCancelled(Exception):
    """Dilemparkan ketika pengguna membatalkan proses konversi."""


def _make_client(api_key: str, timeout_ms: int = 45000) -> genai.Client:
    """Membuat Gemini Client dengan HTTP timeout eksplisit agar tidak pernah hang."""
    return genai.Client(
        api_key=api_key.strip(),
        http_options=types.HttpOptions(timeout=timeout_ms),
    )


def _parse_json_safe(raw: str) -> Dict[str, Any]:
    """Mem-parsing JSON secara defensif (menghapus markdown fence bila ada)."""
    text = (raw or "").strip()
    if not text:
        return {}
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else {}
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end > start:
            try:
                parsed = json.loads(text[start : end + 1])
                return parsed if isinstance(parsed, dict) else {}
            except json.JSONDecodeError:
                return {}
        return {}


def _should_fallback(err_str: str) -> bool:
    return any(code in err_str for code in ("404", "503", "504", "DEADLINE_EXCEEDED", "UNAVAILABLE", "NOT_FOUND"))


def _build_system_instruction(config: AppConfig) -> str:
    terms_list = ", ".join(config.keep_english_terms[:120]) if config.keep_english_terms else "(otomatis sesuai konteks)"
    custom_map = config.custom_term_mappings.strip() or "(tidak ada)"

    return f"""Anda adalah penerjemah profesional jurnal ilmiah internasional (khususnya format IEEE / akademik) dari Bahasa Inggris ke Bahasa Indonesia baku (sesuai KBBI/EYD).

ATURAN WAJIB PENERJEMAHAN (GAYA HYBRID TEKNIS):
1. Terjemahkan struktur kalimat, kata kerja, kata penghubung, dan narasi umum ke dalam Bahasa Indonesia akademis yang alami, formal, dan mengalir.
2. PERTAHANKAN istilah-istilah teknis domain ({config.domain_profile}) dalam Bahasa Inggris ASLI tanpa diterjemahkan ke Bahasa Indonesia jika memang lebih lazim atau lebih tepat secara teknis disebut dalam bahasa Inggris.
   - Daftar istilah yang WAJIB dipertahankan dalam Bahasa Inggris (dan istilah sejenisnya di bidang yang sama):
     {terms_list}
   - Terapkan gaya frasa campuran alami, contoh:
     * "high-dynamic characteristics of LEO satellites" -> "karakteristik high-dynamic satelit LEO"
     * "high-performance miniaturized conformal antenna" -> "antena conformal miniatur high-performance"
     * "on-demand scheduling of extremely narrow beams for random access (RA)" -> "on-demand scheduling extremely narrow beams untuk random access (RA)"
     * "ubiquitous connectivity demands of the future 6G Internet of Things (IoT)" -> "kebutuhan konektivitas ubiquitous dari Internet of Things (IoT) 6G di masa depan"
3. Pemetaan istilah khusus pengguna (patuhi persis):
{custom_map}
4. Judul bagian struktural utama diterjemahkan:
   - ABSTRACT -> ABSTRAK
   - INTRODUCTION -> PENDAHULUAN
   - CONCLUSION -> KESIMPULAN
   - REFERENCES -> REFERENSI
   - BIOGRAPHIES -> BIOGRAFI
   - FIGURE X. / Fig. X. -> GAMBAR X.
5. Jangan menerjemahkan nama produk, nama satelit, nama chipset, nama institusi, email, sitasi [1], [2], angka, atau satuan (500km, ±48kHz, 3.1dBi, -13.5dB).
6. Untuk metadata penulis/tanggal: terjemahkan labelnya (mis. "Date of Publication" -> "Tanggal Publikasi", "corresponding author" -> "penulis korespondensi", nama bulan ke Bahasa Indonesia, "China" -> "Tiongkok"), tetapi pertahankan gelar akademik (B.S., M.S., Ph.D.), jabatan (Senior Engineer, Chief Scientist, Researcher), dan nama institusi.
7. PENTING UNTUK LAYOUT:
   - Setiap blok memiliki panjang ruang kolom terbatas. Usahakan terjemahan padat, ringkas, dan tidak bertele-tele agar muat rapi di bounding box kolom asli.
   - Jika suatu blok memiliki tanda titik dua ":" di awal kalimat (run-in heading), pertahankan struktur "Subjudul:" tersebut di awal kalimat hasil terjemahan.
   - Jika kalimat terpotong di akhir blok sebelumnya dan berlanjut di blok berikutnya, terjemahkan bagian masing-masing blok secara selaras agar terbaca menyambung dengan rapi.
8. Kembalikan HANYA JSON valid sesuai skema yang diminta."""


def test_gemini_connection(api_key: str, model_name: str) -> Tuple[bool, str]:
    """Menguji apakah API Key dan model Gemini aktif dengan batas waktu 15 detik."""
    if not api_key.strip():
        return False, "API Key belum diisi."
    try:
        client = _make_client(api_key, timeout_ms=15000)
        resp = client.models.generate_content(
            model=model_name or DEFAULT_MODEL,
            contents="Reply with exact word: OK",
        )
        txt = (resp.text or "").strip()
        return True, f"Terhubung ke {model_name}. Respon: {txt[:40]}"
    except Exception as exc:
        return False, f"Gagal terhubung: {exc}"


def classify_figures_with_gemini(
    api_key: str,
    model_name: str,
    figures: List[FigureRegion],
    progress_cb: Optional[Callable[[str], None]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
) -> None:
    """Menggunakan Gemini Vision untuk merekomendasikan gambar mana yang diterjemahkan vs dipertahankan."""
    if not figures:
        return
    client = _make_client(api_key, timeout_ms=30000)

    prompt = (
        "Anda sedang menganalisis gambar dari sebuah jurnal ilmiah berbahasa Inggris yang akan dikonversi ke Bahasa Indonesia.\n"
        "Tentukan apakah isi teks DI DALAM gambar ini sebaiknya:\n"
        "- 'translate': jika gambar adalah diagram alir konseptual, peta struktur organisasi paper, atau blok diagram berbasis teks sederhana yang jauh lebih membantu pembaca jika diterjemahkan.\n"
        "- 'keep': jika gambar adalah grafik plot simulasi, kurva matematis, polar plot antena, foto, atau diagram skematik hardware yang label teknisnya sebaiknya dipertahankan asli agar integritas data terjaga.\n\n"
        'Jawab dalam JSON valid: {"action": "keep" | "translate", "reason": "alasan singkat dalam Bahasa Indonesia"}.'
    )

    active_model = model_name or DEFAULT_MODEL
    for idx, fig in enumerate(figures, start=1):
        if cancel_check and cancel_check():
            raise ConversionCancelled("Konversi dibatalkan oleh pengguna.")
        if progress_cb:
            progress_cb(f"Menganalisis gambar {idx}/{len(figures)} ({fig.figure_id})...")
        if not fig.thumbnail_png:
            continue

        for attempt in range(2):
            try:
                resp = client.models.generate_content(
                    model=active_model,
                    contents=[
                        types.Part.from_bytes(data=fig.thumbnail_png, mime_type="image/png"),
                        f"Caption gambar: {fig.caption_text}\n\n{prompt}",
                    ],
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        temperature=0.1,
                    ),
                )
                data = _parse_json_safe(resp.text or "{}")
                action = data.get("action", "keep")
                if action not in ("keep", "translate"):
                    action = "keep"
                if action == "translate" and not fig.has_vector_text and not fig.is_raster:
                    action = "keep"
                fig.action = action  # type: ignore
                fig.ai_reason = str(data.get("reason", "")).strip() or (
                    "Diagram teks/struktur konseptual" if action == "translate" else "Grafik ilmiah/skematik teknis"
                )
                break
            except Exception as exc:
                if _should_fallback(str(exc)) and active_model != DEFAULT_MODEL and attempt == 0:
                    active_model = DEFAULT_MODEL
                    continue
                fig.action = "keep"
                fig.ai_reason = f"Fallback keep ({exc})"
                break


def _apply_quick_rule_override(block: TextBlockItem) -> Optional[str]:
    """Menangani judul bagian tunggal yang sederhana tanpa perlu menebak."""
    up = block.original_text.strip().upper()
    if up in DEFAULT_SECTION_MAP:
        return DEFAULT_SECTION_MAP[up]
    return None


def _translate_batch(
    client: genai.Client,
    model_name: str,
    sys_instruction: str,
    blocks: List[TextBlockItem],
    prev_tail_context: str = "",
    cancel_check: Optional[Callable[[], bool]] = None,
) -> Dict[str, str]:
    payload_items = [
        {
            "block_id": b.block_id,
            "role": b.role,
            "has_run_in_prefix": bool(b.run_in_prefix),
            "text": b.original_text,
        }
        for b in blocks
    ]

    user_prompt = (
        f"Konteks akhir halaman/kolom sebelumnya (HANYA untuk referensi kesinambungan kalimat, JANGAN dimasukkan ke output):\n"
        f"{prev_tail_context[-400:] if prev_tail_context else '(awal dokumen)'}\n\n"
        f"Terjemahkan daftar blok teks berikut sesuai aturan sistem. Kembalikan JSON dengan format persis:\n"
        f'{{"translations": [{{"block_id": "...", "text": "..."}}]}}\n\n'
        f"DATA BLOK:\n{json.dumps(payload_items, ensure_ascii=False, indent=2)}"
    )

    last_err: Optional[Exception] = None
    active_model = model_name or DEFAULT_MODEL
    for attempt in range(4):
        if cancel_check and cancel_check():
            raise ConversionCancelled("Konversi dibatalkan oleh pengguna.")
        try:
            resp = client.models.generate_content(
                model=active_model,
                contents=user_prompt,
                config=types.GenerateContentConfig(
                    system_instruction=sys_instruction,
                    response_mime_type="application/json",
                    temperature=0.2,
                ),
            )
            parsed = _parse_json_safe(resp.text or "{}")
            out: Dict[str, str] = {}
            for item in parsed.get("translations", []):
                if not isinstance(item, dict):
                    continue
                bid = str(item.get("block_id", "")).strip()
                txt = str(item.get("text", "")).strip()
                if bid and txt:
                    out[bid] = txt
            if out or not blocks:
                return out
            raise ValueError("Respon JSON Gemini kosong.")
        except ConversionCancelled:
            raise
        except Exception as exc:
            last_err = exc
            if _should_fallback(str(exc)) and active_model != DEFAULT_MODEL:
                active_model = DEFAULT_MODEL
            # Tunggu bertahap tetapi tetap responsif terhadap cancel
            delay_steps = int((1.5 * (attempt + 1)) * 5)
            for _ in range(delay_steps):
                if cancel_check and cancel_check():
                    raise ConversionCancelled("Konversi dibatalkan oleh pengguna.")
                time.sleep(0.2)

    raise RuntimeError(f"Gagal menerjemahkan batch melalui Gemini API: {last_err}")


def translate_document(
    api_key: str,
    analysis: DocumentAnalysis,
    config: AppConfig,
    progress_cb: Optional[Callable[[int, int, str], None]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
) -> None:
    """Menerjemahkan seluruh blok yang aktif per halaman dengan menjaga konteks antar-kolom."""
    client = _make_client(api_key, timeout_ms=50000)
    sys_instruction = _build_system_instruction(config)

    total_pages = len(analysis.pages)
    prev_tail = ""

    for p_idx, page_data in enumerate(analysis.pages, start=1):
        if cancel_check and cancel_check():
            raise ConversionCancelled("Konversi dibatalkan oleh pengguna.")
        if progress_cb:
            progress_cb(p_idx - 1, total_pages, f"Menerjemahkan halaman {p_idx} dari {total_pages}...")

        fig_action_map = {f.figure_id: f.action for f in page_data.figures}
        translatable: List[TextBlockItem] = []

        for blk in page_data.blocks:
            if blk.skip_translation:
                continue
            if blk.inside_figure_id is not None:
                if fig_action_map.get(blk.inside_figure_id, "keep") != "translate":
                    continue
            quick = _apply_quick_rule_override(blk)
            if quick is not None:
                blk.translated_text = quick
                continue
            translatable.append(blk)

        chunk_size = 20
        for i in range(0, len(translatable), chunk_size):
            chunk = translatable[i : i + chunk_size]
            result_map = _translate_batch(
                client=client,
                model_name=config.model_name,
                sys_instruction=sys_instruction,
                blocks=chunk,
                prev_tail_context=prev_tail,
                cancel_check=cancel_check,
            )
            for blk in chunk:
                blk.translated_text = result_map.get(blk.block_id, blk.original_text)

        body_blocks = [b for b in page_data.blocks if b.role == "body" and not b.skip_translation]
        if body_blocks:
            prev_tail = body_blocks[-1].original_text

    if progress_cb:
        progress_cb(total_pages, total_pages, "Penerjemahan teks selesai.")


def extract_and_translate_raster_figure_labels(
    api_key: str,
    model_name: str,
    figure: FigureRegion,
    config: AppConfig,
) -> List[Dict[str, object]]:
    """Untuk gambar raster yang dipilih untuk diterjemahkan: deteksi teks & lokasinya (0-1000)."""
    if not figure.thumbnail_png:
        return []
    client = _make_client(api_key, timeout_ms=40000)
    sys_instruction = _build_system_instruction(config)

    prompt = (
        "Ekstrak semua label teks berbahasa Inggris di dalam gambar diagram ini, beserta bounding box relatif [ymin, xmin, ymax, xmax] "
        "dalam skala 0 sampai 1000, lalu berikan terjemahan Bahasa Indonesia (tetap pertahankan istilah teknis Bahasa Inggris sesuai aturan).\n"
        "Kembalikan JSON valid persis:\n"
        '{"labels": [{"box_2d": [ymin, xmin, ymax, xmax], "original": "...", "translated": "..."}]}'
    )
    active_model = model_name or DEFAULT_MODEL
    for attempt in range(2):
        try:
            resp = client.models.generate_content(
                model=active_model,
                contents=[
                    types.Part.from_bytes(data=figure.thumbnail_png, mime_type="image/png"),
                    prompt,
                ],
                config=types.GenerateContentConfig(
                    system_instruction=sys_instruction,
                    response_mime_type="application/json",
                    temperature=0.1,
                ),
            )
            data = _parse_json_safe(resp.text or "{}")
            labels = data.get("labels", [])
            cleaned: List[Dict[str, object]] = []
            for item in labels:
                if not isinstance(item, dict):
                    continue
                box = item.get("box_2d")
                tr = str(item.get("translated", "")).strip()
                if isinstance(box, list) and len(box) == 4 and tr:
                    cleaned.append({"box_2d": [float(v) for v in box], "translated": tr})
            return cleaned
        except Exception as exc:
            if _should_fallback(str(exc)) and active_model != DEFAULT_MODEL and attempt == 0:
                active_model = DEFAULT_MODEL
                continue
            return []
    return []
