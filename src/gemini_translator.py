"""Mesin penerjemah paralel konteks-sadar multi-provider: Google Gemini API & OpenRouter."""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import threading
import time
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import requests
from google import genai
from google.genai import types

from .config import AppConfig, DEFAULT_MODEL, DEFAULT_OPENROUTER_MODEL, DEFAULT_SECTION_MAP
from .models import DocumentAnalysis, TextBlockItem

OPENROUTER_CHAT_URL = "https://openrouter.ai/api/v1/chat/completions"


class ConversionCancelled(Exception):
    """Dilemparkan ketika pengguna membatalkan proses konversi."""


def _run_cancellable_call(fn: Callable[[], Any], cancel_check: Optional[Callable[[], bool]]) -> Any:
    """Menjalankan panggilan API di thread daemon agar pembatalan merespons instan (< 0.15 detik)."""
    result: Dict[str, Any] = {}
    done = threading.Event()

    def _runner() -> None:
        try:
            result["val"] = fn()
        except Exception as exc:
            result["err"] = exc
        finally:
            done.set()

    t = threading.Thread(target=_runner, daemon=True)
    t.start()

    while not done.wait(timeout=0.15):
        if cancel_check and cancel_check():
            raise ConversionCancelled("Konversi dibatalkan oleh pengguna.")

    if cancel_check and cancel_check():
        raise ConversionCancelled("Konversi dibatalkan oleh pengguna.")
    if "err" in result:
        raise result["err"]
    return result.get("val")


def _make_gemini_client(api_key: str, timeout_ms: int = 45000) -> genai.Client:
    """Membuat Gemini Client dengan HTTP timeout eksplisit agar tidak pernah hang."""
    return genai.Client(
        api_key=api_key.strip(),
        http_options=types.HttpOptions(timeout=timeout_ms),
    )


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


def _format_friendly_api_error(exc: Exception, model_name: str) -> str:
    err = str(exc)
    if "401" in err or "403" in err or "API_KEY_INVALID" in err or "PERMISSION_DENIED" in err:
        return "API Key tidak valid atau belum memiliki izin."
    if "402" in err:
        return f"Saldo/kredit untuk model {model_name} tidak mencukupi (402). Pilih model :free."
    if "404" in err or "NOT_FOUND" in err:
        return f"Model {model_name} tidak ditemukan / sudah tidak tersedia (404)."
    if "429" in err or "RESOURCE_EXHAUSTED" in err:
        return f"Kuota/rate limit model {model_name} tercapai (429)."
    if "502" in err or "503" in err or "UNAVAILABLE" in err:
        return f"Server model {model_name} sedang penuh/sibuk (503)."
    if "504" in err or "DEADLINE_EXCEEDED" in err or "timed out" in err.lower():
        return f"Model {model_name} terlalu lambat merespons / timeout (504)."
    return f"Gagal terhubung ({err[:110]})."


def _call_openrouter_chat(
    api_key: str,
    model_name: str,
    messages: List[Dict[str, str]],
    connect_timeout_s: float = 10.0,
    read_timeout_s: float = 28.0,
    temperature: float = 0.2,
    max_tokens: Optional[int] = None,
) -> str:
    """Memanggil endpoint OpenAI-compatible OpenRouter dengan connect+read timeout ketat."""
    headers = {
        "Authorization": f"Bearer {api_key.strip()}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://github.com/AdibFridiansya/EN-ID-Paper-Translator",
        "X-Title": "EN-ID Paper Translator",
    }
    payload: Dict[str, Any] = {
        "model": model_name.strip() or DEFAULT_OPENROUTER_MODEL,
        "messages": messages,
        "temperature": temperature,
    }
    if max_tokens is not None:
        payload["max_tokens"] = max_tokens

    resp = requests.post(
        OPENROUTER_CHAT_URL,
        headers=headers,
        json=payload,
        timeout=(connect_timeout_s, read_timeout_s),
    )
    if resp.status_code >= 400:
        try:
            err_msg = resp.json().get("error", {}).get("message", resp.text)
        except Exception:
            err_msg = resp.text
        raise RuntimeError(f"{resp.status_code} {err_msg}")

    data = resp.json()
    choices = data.get("choices") or []
    if not choices:
        raise RuntimeError("Respon OpenRouter tidak berisi choices.")
    msg_obj = choices[0].get("message", {}) or {}
    content = msg_obj.get("content", "")
    if isinstance(content, list):
        content = "".join(part.get("text", "") for part in content if isinstance(part, dict))
    content_str = str(content or "").strip()
    if not content_str and msg_obj.get("reasoning"):
        content_str = str(msg_obj.get("reasoning") or "").strip()
    return content_str


def _build_system_instruction(config: AppConfig) -> str:
    terms_list = ", ".join(config.keep_english_terms[:120]) if config.keep_english_terms else "(otomatis sesuai konteks)"
    custom_map = config.custom_term_mappings.strip() or "(tidak ada)"

    return f"""Anda adalah penerjemah profesional jurnal ilmiah internasional (format IEEE / akademik) dari Bahasa Inggris ke Bahasa Indonesia baku (EYD/KBBI).

ATURAN WAJIB PENERJEMAHAN:
1. GAYA HYBRID TEKNIS & BAHASA AKADEMIS BAKU:
   - Terjemahkan struktur kalimat, kata kerja, kata penghubung, dan narasi umum ke Bahasa Indonesia akademis yang formal, jernih, dan mengalir alami.
   - LARANGAN TERJEMAHAN KAKU/SALAH:
     * "This paper" WAJIB diterjemahkan "Paper ini" atau "Makalah ini" (JANGAN PERNAH "Kertas ini"!).
     * JANGAN menerjemahkan istilah teknis secara harfiah yang aneh (mis. jangan ubah "roll, pitch, yaw" menjadi "pergelangan, miring"; jangan ubah "snap method" menjadi "metode cepetan"; jangan ubah "infected" menjadi "terinfeksi" dalam konteks sinyal -> pakai "terpengaruh/terkontaminasi").
     * JANGAN menyisakan kata umum Inggris seperti "both", "are", "with", "equations" di tengah kalimat Indonesia.
   - PERTAHANKAN istilah teknis domain ({config.domain_profile}) dalam Bahasa Inggris ASLI (termasuk istilah navigasi/kendali/sinyal seperti: tightly coupled, loosely coupled, Kalman filter, pseudorange, roll, pitch, yaw, step failure, ramp failure, failure tracking, stand-alone, least squares, innovation, residual, a priori, a posteriori, covariance, epoch, threshold, serta daftar berikut):
     {terms_list}
   - Contoh frasa campuran alami:
     * "high-dynamic characteristics of LEO satellites" -> "karakteristik high-dynamic satelit LEO"
     * "high-performance miniaturized conformal antenna" -> "antena conformal miniatur high-performance"
     * "on-demand scheduling of extremely narrow beams for random access (RA)" -> "on-demand scheduling extremely narrow beams untuk random access (RA)"
2. PEMETAAN ISTILAH KHUSUS PENGGUNA:
{custom_map}
3. VARIABEL PERSAMAAN & NOTASI MATEMATIKA (GUNAKAN LATEX INLINE):
   - Apabila di dalam kalimat prosa terdapat variabel persamaan, indeks, simbol Yunani, atau ekspresi matematika (contoh: x_i, 2N+1, Δt, Φ=0°, α, β, P_{{k/k-1}}, K_k, Z_k, r_k), WAJIB tuliskan variabel/ekspresi persamaan tersebut menggunakan notasi LaTeX inline `$...$` (misal: `$x_i$`, `$2N+1$`, `$\\Delta t$`, `$\\Phi = 0^\\circ$`, `$\\alpha$`, `$P_{{k/k-1}}$`, `$K_k$`, `$\\mathbf{{H}}$`).
   - Jika pada teks sumber PDF lama urutan indeks matematika terbalik akibat ekstraksi PDF (mis. `k K`, `1 / - k kP`, `k Z`, `GNSS ρ`, `m_k -`), perbaiki otomatis berdasarkan konteks ilmiahnya menjadi `$K_k$`, `$P_{{k/k-1}}$`, `$Z_k$`, `$\\rho_{{\\mathrm{{GNSS}}}}$`, `$k-m$`.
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
6. Kembalikan HANYA JSON valid sesuai skema yang diminta (tanpa teks pembuka/penutup di luar JSON). Di dalam string JSON, semua backslash LaTeX WAJIB di-escape ganda (contoh: `\\\\Phi`, `\\\\Delta`, `\\\\alpha`, `\\\\theta`)."""


def test_provider_connection(provider: str, api_key: str, model_name: str) -> Tuple[bool, str]:
    """Menguji API Key dan model untuk provider yang dipilih ('gemini' atau 'openrouter')."""
    if not api_key.strip():
        return False, "API Key belum diisi."

    prov = (provider or "gemini").strip().lower()
    if prov == "openrouter":
        chosen = model_name.strip() or DEFAULT_OPENROUTER_MODEL
        try:
            _call_openrouter_chat(
                api_key=api_key,
                model_name=chosen,
                messages=[{"role": "user", "content": "Reply with exact word: OK"}],
                connect_timeout_s=10.0,
                read_timeout_s=18.0,
                temperature=0.0,
                max_tokens=16,
            )
            return True, f"Terhubung ke OpenRouter ({chosen})."
        except Exception as exc:
            return False, _format_friendly_api_error(exc, chosen)

    chosen = model_name.strip() or DEFAULT_MODEL
    try:
        client = _make_gemini_client(api_key, timeout_ms=15000)
        resp = client.models.generate_content(
            model=chosen,
            contents="Reply with exact word: OK",
        )
        _ = (resp.text or "").strip()
        return True, f"Terhubung ke Gemini ({chosen})."
    except Exception as exc:
        return False, _format_friendly_api_error(exc, chosen)


def test_gemini_connection(api_key: str, model_name: str) -> Tuple[bool, str]:
    """Alias kompatibilitas untuk pengujian koneksi Gemini."""
    return test_provider_connection("gemini", api_key, model_name)


def _apply_quick_rule_override(block: TextBlockItem) -> Optional[str]:
    """Menangani judul bagian tunggal yang sederhana."""
    up = block.original_text.strip().upper()
    if up in DEFAULT_SECTION_MAP:
        return DEFAULT_SECTION_MAP[up]
    return None


def _checkpoint_path_for(source_pdf: str, provider: str) -> Path:
    tmp_dir = Path(tempfile.gettempdir()) / "jurnaltrans_id"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    sig = f"{os.path.abspath(source_pdf)}|{provider}".encode("utf-8", errors="ignore")
    digest = hashlib.sha1(sig).hexdigest()[:16]
    return tmp_dir / f"ckpt_{digest}.json"


def _load_checkpoint(ckpt_path: Path) -> Dict[str, str]:
    if not ckpt_path.exists():
        return {}
    try:
        with open(ckpt_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _save_checkpoint(ckpt_path: Path, cache: Dict[str, str]) -> None:
    try:
        with open(ckpt_path, "w", encoding="utf-8") as f:
            json.dump(cache, f, ensure_ascii=False)
    except Exception:
        pass


def _translate_batch(
    provider: str,
    api_key: str,
    model_name: str,
    sys_instruction: str,
    blocks: List[TextBlockItem],
    prev_tail_context: str = "",
    gemini_client: Optional[genai.Client] = None,
    status_cb: Optional[Callable[[str], None]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
    worker_index: int = 0,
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
        f'Kembalikan HANYA JSON valid dengan format persis: {{"translations": [{{"block_id": "...", "text": "..."}}]}}\n\n'
        f"DATA BLOK:\n{json.dumps(payload_items, ensure_ascii=False, indent=2)}"
    )

    prov = (provider or "gemini").strip().lower()
    chosen_model = model_name.strip() or (DEFAULT_OPENROUTER_MODEL if prov == "openrouter" else DEFAULT_MODEL)
    or_rotations = ["openrouter/free", "nvidia/nemotron-3.5-lightning:free", "openrouter/free", "google/gemma-4-31b-it:free"]

    # Stagger kecil antar worker paralel agar tidak menembak API pada milidetik yang persis sama
    if worker_index > 0:
        time.sleep(min(1.0, 0.25 * (worker_index % 4)))

    out_all: Dict[str, str] = {}
    remaining = list(blocks)

    for pass_idx in range(2):
        if not remaining:
            break
        pass_payload = [
            {
                "block_id": b.block_id,
                "role": b.role,
                "target_chars": b.target_chars,
                "line_count": b.line_count,
                "is_all_caps": b.primary_style.is_all_caps,
                "has_run_in_prefix": bool(b.run_in_prefix),
                "text": b.original_text,
            }
            for b in remaining
        ]
        pass_prompt = (
            f"Konteks akhir halaman/kolom sebelumnya (HANYA referensi kesinambungan kalimat, JANGAN dimasukkan ke output):\n"
            f"{prev_tail_context[-400:] if prev_tail_context else '(awal dokumen)'}\n\n"
            f"Terjemahkan SEMUA {len(remaining)} blok teks berikut tanpa ada satu pun `block_id` yang terlewat. "
            f"Perhatikan `target_chars` (95%-104%), dan bungkus variabel persamaan dengan LaTeX `$...$`.\n"
            f'Kembalikan HANYA JSON valid dengan format persis: {{"translations": [{{"block_id": "...", "text": "..."}}]}}\n\n'
            f"DATA BLOK:\n{json.dumps(pass_payload, ensure_ascii=False, indent=2)}"
        )

        last_err: Optional[Exception] = None
        pass_out: Dict[str, str] = {}
        for attempt in range(4):
            if cancel_check and cancel_check():
                raise ConversionCancelled("Konversi dibatalkan oleh pengguna.")
            active_model = or_rotations[attempt] if (prov == "openrouter" and chosen_model == "openrouter/free") else chosen_model

            try:
                if prov == "openrouter":
                    raw_text = _run_cancellable_call(
                        lambda m=active_model, p=pass_prompt: _call_openrouter_chat(
                            api_key=api_key,
                            model_name=m,
                            messages=[
                                {"role": "system", "content": sys_instruction},
                                {"role": "user", "content": p},
                            ],
                            connect_timeout_s=10.0,
                            read_timeout_s=28.0,
                            temperature=0.2,
                        ),
                        cancel_check,
                    )
                else:
                    assert gemini_client is not None
                    resp = _run_cancellable_call(
                        lambda m=active_model, p=pass_prompt: gemini_client.models.generate_content(
                            model=m,
                            contents=p,
                            config=types.GenerateContentConfig(
                                system_instruction=sys_instruction,
                                response_mime_type="application/json",
                                temperature=0.2,
                            ),
                        ),
                        cancel_check,
                    )
                    raw_text = resp.text or "{}"

                parsed = _parse_json_safe(raw_text)
                for item in parsed.get("translations", []):
                    if not isinstance(item, dict):
                        continue
                    bid = str(item.get("block_id", "")).strip()
                    txt = str(item.get("text", "")).strip()
                    if bid and txt:
                        pass_out[bid] = txt
                if pass_out or not remaining:
                    break
                raise ValueError(f"Respon JSON {prov} kosong.")
            except ConversionCancelled:
                raise
            except Exception as exc:
                last_err = exc
                err_s = str(exc)
                wait_sec = 6 if "429" in err_s else (2 * (attempt + 1))
                if status_cb and attempt < 3:
                    reason = "limit 429" if "429" in err_s else ("timeout" if "timed out" in err_s.lower() else "gangguan server")
                    status_cb(f"{active_model} mengalami {reason}, mencoba ulang ({attempt + 2}/4) dalam {wait_sec} dtk...")
                for _ in range(wait_sec * 5):
                    if cancel_check and cancel_check():
                        raise ConversionCancelled("Konversi dibatalkan oleh pengguna.")
                    time.sleep(0.2)

        if not pass_out and pass_idx == 0:
            assert last_err is not None
            raise RuntimeError(f"Gagal menerjemahkan batch ({chosen_model}): {_format_friendly_api_error(last_err, chosen_model)}")

        out_all.update(pass_out)
        remaining = [b for b in remaining if b.block_id not in out_all]

    return out_all


def translate_document(
    api_key: str,
    analysis: DocumentAnalysis,
    config: AppConfig,
    progress_cb: Optional[Callable[[int, int, str], None]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
    max_workers: Optional[int] = None,
    batch_fn: Optional[Callable[..., Dict[str, str]]] = None,
) -> None:
    """Menerjemahkan seluruh halaman & batch secara PARALEL (ThreadPoolExecutor) dengan checkpoint aman."""
    prov = (config.provider or "gemini").strip().lower()
    active_key = api_key.strip()
    active_model = config.openrouter_model if prov == "openrouter" else config.model_name
    gemini_client = _make_gemini_client(active_key, timeout_ms=45000) if (prov != "openrouter" and batch_fn is None) else None
    sys_instruction = _build_system_instruction(config)

    ckpt_path = _checkpoint_path_for(analysis.source_path, prov)
    ckpt_cache = _load_checkpoint(ckpt_path)
    ckpt_lock = threading.Lock()

    # Siapkan seluruh tugas batch lintas halaman terlebih dahulu (karena prev_tail dari teks sumber asli sudah tersedia)
    jobs: List[Tuple[int, int, List[TextBlockItem], str]] = []
    prev_tail = ""
    chunk_size = 14 if prov == "openrouter" else 16

    for p_idx, page_data in enumerate(analysis.pages, start=1):
        if cancel_check and cancel_check():
            raise ConversionCancelled("Konversi dibatalkan oleh pengguna.")

        translatable: List[TextBlockItem] = []
        for blk in page_data.blocks:
            if blk.skip_translation:
                continue
            quick = _apply_quick_rule_override(blk)
            if quick is not None:
                blk.translated_text = quick
                continue
            if blk.block_id in ckpt_cache and ckpt_cache[blk.block_id].strip():
                blk.translated_text = ckpt_cache[blk.block_id]
                continue
            translatable.append(blk)

        for c_idx, i in enumerate(range(0, len(translatable), chunk_size), start=1):
            jobs.append((p_idx, c_idx, translatable[i : i + chunk_size], prev_tail))

        body_blocks = [b for b in page_data.blocks if b.role == "body" and not b.skip_translation]
        if body_blocks:
            prev_tail = body_blocks[-1].original_text

    total_jobs = len(jobs)
    if total_jobs == 0:
        if progress_cb:
            progress_cb(1, 1, "Semua halaman sudah termuat dari checkpoint.")
        return

    workers = max_workers if max_workers is not None else (3 if prov == "openrouter" else 4)
    workers = max(1, min(workers, total_jobs))
    call_fn = batch_fn or _translate_batch

    if progress_cb:
        progress_cb(0, total_jobs, f"Menjalankan {total_jobs} batch secara paralel ({workers} worker) via {active_model}...")

    completed = 0

    def _run_job(job_idx: int, job: Tuple[int, int, List[TextBlockItem], str]) -> Tuple[int, int, List[TextBlockItem], Dict[str, str]]:
        p_idx, c_idx, chunk, p_tail = job
        res_map = call_fn(
            provider=prov,
            api_key=active_key,
            model_name=active_model,
            sys_instruction=sys_instruction,
            blocks=chunk,
            prev_tail_context=p_tail,
            gemini_client=gemini_client,
            status_cb=lambda msg: progress_cb(completed, total_jobs, msg) if progress_cb else None,
            cancel_check=cancel_check,
            worker_index=job_idx,
        )
        return p_idx, c_idx, chunk, res_map

    executor = ThreadPoolExecutor(max_workers=workers)
    try:
        future_to_job: Dict[Future, Tuple[int, int]] = {
            executor.submit(_run_job, idx, job): (job[0], job[1])
            for idx, job in enumerate(jobs)
        }
        pending = set(future_to_job.keys())

        while pending:
            if cancel_check and cancel_check():
                for f in pending:
                    f.cancel()
                raise ConversionCancelled("Konversi dibatalkan oleh pengguna.")

            done, pending = wait(pending, timeout=0.15, return_when=FIRST_COMPLETED)
            for fut in done:
                p_idx, c_idx, chunk, result_map = fut.result()
                with ckpt_lock:
                    for blk in chunk:
                        tr = result_map.get(blk.block_id, blk.original_text)
                        blk.translated_text = tr
                        ckpt_cache[blk.block_id] = tr
                    _save_checkpoint(ckpt_path, ckpt_cache)
                    completed += 1
                    cur_done = completed

                if progress_cb:
                    progress_cb(
                        cur_done,
                        total_jobs,
                        f"Selesai {cur_done}/{total_jobs} bagian paralel (hal {p_idx})...",
                    )
    finally:
        executor.shutdown(wait=False, cancel_futures=True)

    try:
        if ckpt_path.exists():
            ckpt_path.unlink()
    except Exception:
        pass

    if progress_cb:
        progress_cb(total_jobs, total_jobs, "Penerjemahan paralel selesai.")
