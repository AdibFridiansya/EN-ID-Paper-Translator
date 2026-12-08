"""Mesin penerjemah konteks-sadar berbasis Google Gemini API (Hybrid Teknis, Inline LaTeX, & Layout Length Matching)."""

from __future__ import annotations

import json
import re
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

from google import genai
from google.genai import types

from .config import AppConfig, DEFAULT_MODEL, DEFAULT_SECTION_MAP
from .models import DocumentAnalysis, TextBlockItem


class ConversionCancelled(Exception):
    """Dilemparkan ketika pengguna membatalkan proses konversi."""


def _make_client(api_key: str, timeout_ms: int = 50000) -> genai.Client:
    """Membuat Gemini Client dengan HTTP timeout eksplisit agar tidak pernah hang."""
    return genai.Client(
        api_key=api_key.strip(),
        http_options=types.HttpOptions(timeout=timeout_ms),
    )


FALLBACK_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-3.5-flash",
    "gemini-3.8-flash",
]


def _parse_json_safe(raw: str) -> Dict[str, Any]:
    """Mem-parsing JSON secara defensif (menghapus markdown fence & memperbaiki backslash LaTeX tak ter-escape)."""
    text = (raw or "").strip()
    if not text:
        return {}
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)

    def _try_loads(s: str) -> Optional[Dict[str, Any]]:
        try:
            parsed = json.loads(s)
            return parsed if isinstance(parsed, dict) else None
        except json.JSONDecodeError:
            # Perbaiki backslash LaTeX tunggal seperti \Phi, \Delta, \alpha, \sigma yang bukan escape JSON valid
            repaired = re.sub(r'(?<!\\)\\(?!["\\/bfnrtu])', r"\\\\", s)
            try:
                parsed = json.loads(repaired)
                return parsed if isinstance(parsed, dict) else None
            except json.JSONDecodeError:
                return None

    res = _try_loads(text)
    if res is not None:
        return res

    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        res = _try_loads(text[start : end + 1])
        if res is not None:
            return res
    return {}


def _should_fallback(err_str: str) -> bool:
    return any(code in err_str for code in ("404", "503", "504", "DEADLINE_EXCEEDED", "UNAVAILABLE", "NOT_FOUND"))


def _build_system_instruction(config: AppConfig) -> str:
    terms_list = ", ".join(config.keep_english_terms[:120]) if config.keep_english_terms else "(otomatis sesuai konteks)"
    custom_map = config.custom_term_mappings.strip() or "(tidak ada)"

    return f"""Anda adalah penerjemah profesional jurnal ilmiah internasional (format IEEE / akademik) dari Bahasa Inggris ke Bahasa Indonesia baku (EYD/KBBI).

ATURAN WAJIB PENERJEMAHAN:
1. GAYA HYBRID TEKNIS:
   - Terjemahkan struktur kalimat, kata kerja, kata penghubung, dan narasi umum ke Bahasa Indonesia akademis yang formal, jernih, dan mengalir alami.
   - PERTAHANKAN istilah teknis domain ({config.domain_profile}) dalam Bahasa Inggris ASLI tanpa diterjemahkan jika memang lebih tepat/lazim dalam bahasa Inggris:
     {terms_list}
   - Contoh frasa campuran alami:
     * "high-dynamic characteristics of LEO satellites" -> "karakteristik high-dynamic satelit LEO"
     * "high-performance miniaturized conformal antenna" -> "antena conformal miniatur high-performance"
     * "on-demand scheduling of extremely narrow beams for random access (RA)" -> "on-demand scheduling extremely narrow beams untuk random access (RA)"
2. PEMETAAN ISTILAH KHUSUS PENGGUNA:
{custom_map}
3. VARIABEL PERSAMAAN & NOTASI MATEMATIKA (GUNAKAN LATEX INLINE):
   - Apabila di dalam kalimat prosa terdapat variabel persamaan, indeks, simbol Yunani, atau ekspresi matematika (contoh: x_i, 2N+1, Δt, Φ=0°, α, β, SNR, N_0, P_e, f(t), H_k, ±48 kHz), WAJIB tuliskan variabel/ekspresi persamaan tersebut menggunakan notasi LaTeX inline `$...$` (misal: `$x_i$`, `$2N+1$`, `$\\Delta t$`, `$\\Phi = 0^\\circ$`, `$\\alpha$`, `$P_e$`, `$\\mathbf{{H}}$`).
   - JANGAN menerjemahkan nama variabel matematika atau mengubah huruf kapital/kecilnya.
   - Untuk satuan biasa tanpa variabel persamaan (mis. 500km, 3.1dBi, 120KHz) atau sitasi ([1], [2]), biarkan apa adanya tanpa perlu dibungkus `$...$`.
4. PENYELARASAN PANJANG TEKS AGAR SESUAI HALAMAN (ZERO WHITESPACE / NO OVERFLOW):
   - Setiap blok menyertakan `target_chars` (panjang karakter blok aslinya) dan `line_count` (jumlah baris asli).
   - SESUAIKAN kepadatan kalimat Bahasa Indonesia (tambahkan penjelas akademis yang akurat dan tidak mengubah makna jika terjemahan terlalu singkat, atau ringkas frasa secara halus jika terlalu panjang) sehingga panjang karakter hasil terjemahan SANGAT MENDEKATI `target_chars` (ideal 95%–104% dari `target_chars`).
   - Tujuannya agar paragraf mengisi tinggi kolom/halaman persis seperti template aslinya tanpa meninggalkan ruang kosong di bawah halaman dan tanpa meluber keluar kolom.
5. HEADING, CAPTION, METADATA & KESINAMBUNGAN:
   - Judul bagian utama: ABSTRACT -> ABSTRAK, INTRODUCTION -> PENDAHULUAN, CONCLUSION -> KESIMPULAN, REFERENCES -> REFERENSI, BIOGRAPHIES -> BIOGRAFI.
   - Caption gambar/tabel: FIGURE X. / Fig. X. -> GAMBAR X., TABLE I. / Table 1. -> TABEL I. / TABEL 1.
   - Jika `is_all_caps` bernilai true, pertahankan gaya HURUF KAPITAL pada heading tersebut.
   - Jika `has_run_in_prefix` bernilai true, pertahankan format "Subjudul:" di awal paragraf hasil terjemahan.
   - Jangan menerjemahkan nama produk, satelit, chipset, institusi, email, atau gelar akademik (B.S., M.S., Ph.D., Senior Engineer).
   - Jika kalimat terpotong di akhir blok sebelumnya dan berlanjut di blok berikutnya, selaraskan terjemahannya agar mengalir menyambung antar-kolom/halaman.
6. Kembalikan HANYA JSON valid sesuai skema yang diminta. Di dalam string JSON, semua backslash LaTeX WAJIB di-escape ganda (contoh: `\\Phi`, `\\Delta`, `\\alpha`, `\\theta`)."""


def _format_friendly_api_error(exc: Exception, model_name: str) -> str:
    err = str(exc)
    if "401" in err or "403" in err or "API_KEY_INVALID" in err or "PERMISSION_DENIED" in err:
        return "API Key tidak valid atau belum memiliki izin."
    if "404" in err or "NOT_FOUND" in err:
        return f"Model {model_name} sudah tidak tersedia (404)."
    if "429" in err or "RESOURCE_EXHAUSTED" in err:
        return f"Kuota model {model_name} habis/terbatas (429)."
    if "503" in err or "UNAVAILABLE" in err:
        return f"Server model {model_name} sedang penuh/sibuk (503)."
    if "504" in err or "DEADLINE_EXCEEDED" in err or "timed out" in err.lower():
        return f"Model {model_name} terlalu lambat merespons / timeout (504)."
    return f"Gagal terhubung ({err[:100]})."


def test_gemini_connection(api_key: str, model_name: str) -> Tuple[bool, str]:
    """Menguji API Key dan model Gemini; otomatis mengecek model cadangan aktif jika model pilihan sedang sibuk."""
    if not api_key.strip():
        return False, "API Key belum diisi."
    chosen = model_name.strip() or DEFAULT_MODEL
    try:
        client = _make_client(api_key, timeout_ms=15000)
        resp = client.models.generate_content(
            model=chosen,
            contents="Reply with exact word: OK",
        )
        _ = (resp.text or "").strip()
        return True, f"Terhubung ke {chosen}."
    except Exception as exc:
        friendly = _format_friendly_api_error(exc, chosen)
        # Jika error bukan karena API key invalid, cek apakah model stabil (gemini-3.5-flash-lite) aktif
        if chosen != DEFAULT_MODEL and not any(k in str(exc) for k in ("401", "403", "API_KEY_INVALID")):
            try:
                client = _make_client(api_key, timeout_ms=12000)
                client.models.generate_content(model=DEFAULT_MODEL, contents="OK")
                return (
                    True,
                    f"API Key valid! Namun {friendly} Disarankan beralih ke {DEFAULT_MODEL}.",
                )
            except Exception:
                pass
        return False, friendly


def _apply_quick_rule_override(block: TextBlockItem) -> Optional[str]:
    """Menangani judul bagian tunggal yang sederhana."""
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
            "target_chars": b.target_chars,
            "line_count": b.line_count,
            "is_all_caps": b.primary_style.is_all_caps,
            "has_run_in_prefix": bool(b.run_in_prefix),
            "text": b.original_text,
        }
        for b in blocks
    ]

    user_prompt = (
        f"Konteks akhir halaman/kolom sebelumnya (HANYA referensi kesinambungan kalimat, JANGAN dimasukkan ke output):\n"
        f"{prev_tail_context[-400:] if prev_tail_context else '(awal dokumen)'}\n\n"
        f"Terjemahkan daftar blok teks berikut sesuai aturan sistem. Perhatikan `target_chars` pada tiap blok agar panjang hasil mendekati 95%-104% dari `target_chars`, "
        f"dan bungkus variabel persamaan di dalam teks dengan LaTeX `$...$`.\n"
        f'Kembalikan JSON dengan format persis: {{"translations": [{{"block_id": "...", "text": "..."}}]}}\n\n'
        f"DATA BLOK:\n{json.dumps(payload_items, ensure_ascii=False, indent=2)}"
    )

    last_err: Optional[Exception] = None
    # Susun urutan model: model pilihan user terlebih dahulu, lalu model fallback aktif lainnya
    model_chain: List[str] = []
    for m in [model_name or DEFAULT_MODEL] + FALLBACK_MODELS:
        if m and m not in model_chain:
            model_chain.append(m)

    for attempt in range(max(4, len(model_chain))):
        if cancel_check and cancel_check():
            raise ConversionCancelled("Konversi dibatalkan oleh pengguna.")
        active_model = model_chain[min(attempt, len(model_chain) - 1)]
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
            delay_steps = int((1.2 * (attempt + 1)) * 5)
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
    """Menerjemahkan seluruh blok teks prosa & caption per halaman (Gambar/Tabel/Persamaan tetap asli)."""
    client = _make_client(api_key, timeout_ms=50000)
    sys_instruction = _build_system_instruction(config)

    total_pages = len(analysis.pages)
    prev_tail = ""

    for p_idx, page_data in enumerate(analysis.pages, start=1):
        if cancel_check and cancel_check():
            raise ConversionCancelled("Konversi dibatalkan oleh pengguna.")
        if progress_cb:
            progress_cb(p_idx - 1, total_pages, f"Menerjemahkan halaman {p_idx} dari {total_pages}...")

        translatable: List[TextBlockItem] = []

        for blk in page_data.blocks:
            if blk.skip_translation:
                continue
            quick = _apply_quick_rule_override(blk)
            if quick is not None:
                blk.translated_text = quick
                continue
            translatable.append(blk)

        chunk_size = 18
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
