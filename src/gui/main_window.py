"""Antarmuka desktop Dark Mode bergaya iLovePDF yang simpel, responsif, dan bebas freeze."""

from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path
from typing import Dict, List, Optional

import pymupdf as fitz
from PySide6.QtCore import Qt, QThread, QTimer, Signal
from PySide6.QtGui import QCloseEvent, QDragEnterEvent, QDropEvent
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from ..config import (
    AVAILABLE_MODELS,
    AppConfig,
    DEFAULT_MODEL,
    DEFAULT_OPENROUTER_MODEL,
    OPENROUTER_FREE_MODELS,
)
from ..gemini_translator import (
    ConversionCancelled,
    test_provider_connection,
    translate_document,
)
from ..pdf_extractor import extract_document_layout
from ..pdf_rebuilder import rebuild_translated_pdf


DARK_STYLESHEET = """
QMainWindow, QDialog {
    background-color: #0f1117;
    color: #f1f5f9;
}
QWidget {
    color: #f1f5f9;
    font-family: "Segoe UI", Arial, sans-serif;
}
QFrame#dropZone {
    background-color: #161a23;
    border: 2px dashed #334155;
    border-radius: 16px;
}
QFrame#dropZone[dragging="true"] {
    background-color: #26161b;
    border: 2px dashed #ef4444;
}
QFrame#card {
    background-color: #161a23;
    border: 1px solid #262e3d;
    border-radius: 16px;
}
QPushButton#primaryBtn {
    background-color: #ef4444;
    color: #ffffff;
    border: none;
    border-radius: 10px;
    padding: 15px 34px;
    font-size: 15px;
    font-weight: 700;
}
QPushButton#primaryBtn:hover { background-color: #dc2626; }
QPushButton#primaryBtn:disabled { background-color: #7f1d1d; color: #cbd5e1; }
QPushButton#downloadBtn {
    background-color: #16a34a;
    color: #ffffff;
    border: none;
    border-radius: 10px;
    padding: 15px 38px;
    font-size: 15px;
    font-weight: 700;
}
QPushButton#downloadBtn:hover { background-color: #15803d; }
QPushButton#ghostBtn {
    background-color: #1e2433;
    color: #e2e8f0;
    border: 1px solid #334155;
    border-radius: 8px;
    padding: 8px 16px;
    font-size: 13px;
    font-weight: 600;
}
QPushButton#ghostBtn:hover { background-color: #293245; border-color: #475569; }
QPushButton#ghostBtn:disabled { color: #64748b; border-color: #1e293b; }
QLineEdit, QComboBox {
    background-color: #1e2433;
    color: #f8fafc;
    border: 1px solid #334155;
    border-radius: 8px;
    padding: 8px 10px;
    font-size: 13px;
}
QLineEdit:focus, QComboBox:focus {
    border-color: #ef4444;
}
QComboBox QAbstractItemView {
    background-color: #1e2433;
    color: #f8fafc;
    selection-background-color: #ef4444;
    selection-color: #ffffff;
    border: 1px solid #334155;
}
QProgressBar {
    border: none;
    border-radius: 6px;
    background-color: #262e3d;
    height: 10px;
}
QProgressBar::chunk {
    background-color: #ef4444;
    border-radius: 6px;
}
QMessageBox {
    background-color: #161a23;
}
QMessageBox QLabel {
    color: #f1f5f9;
}
QMessageBox QPushButton {
    background-color: #1e2433;
    color: #f1f5f9;
    border: 1px solid #334155;
    border-radius: 6px;
    padding: 6px 16px;
    min-width: 70px;
}
QMessageBox QPushButton:hover {
    background-color: #293245;
}
"""


# ---------------------------------------------------------------------------
# Background Workers (semua I/O & jaringan berjalan di QThread -> zero freeze)
# ---------------------------------------------------------------------------

class ApiTestWorker(QThread):
    finished_sig = Signal(bool, str)

    def __init__(self, provider: str, api_key: str, model_name: str) -> None:
        super().__init__()
        self.provider = provider
        self.api_key = api_key
        self.model_name = model_name

    def run(self) -> None:
        ok, msg = test_provider_connection(self.provider, self.api_key, self.model_name)
        self.finished_sig.emit(ok, msg)


class OneClickConvertWorker(QThread):
    progress_sig = Signal(int, str)
    finished_sig = Signal(str)
    cancelled_sig = Signal()
    error_sig = Signal(str)

    def __init__(self, source_pdf: str, config: AppConfig) -> None:
        super().__init__()
        self.source_pdf = source_pdf
        self.config = config
        self._cancel_requested = False

    def request_cancel(self) -> None:
        self._cancel_requested = True

    def _is_cancelled(self) -> bool:
        return self._cancel_requested or self.isInterruptionRequested()

    def run(self) -> None:
        try:
            api_key = self.config.active_api_key().strip()
            if not api_key:
                prov_name = "OpenRouter" if self.config.provider == "openrouter" else "Gemini"
                raise ValueError(f"API Key {prov_name} belum diatur. Klik tombol API Key di pojok kanan atas.")

            if self._is_cancelled():
                self.cancelled_sig.emit()
                return

            self.progress_sig.emit(4, "Memulai ekstraksi layout PDF...")
            analysis = extract_document_layout(
                self.source_pdf,
                keep_references_original=True,
                progress_cb=lambda cur, tot, msg: self.progress_sig.emit(
                    4 + int((cur / max(1, tot)) * 12), msg
                ),
            )

            def on_trans_progress(cur: int, tot: int, msg: str) -> None:
                pct = 16 + int((cur / max(1, tot)) * 72)
                self.progress_sig.emit(pct, msg)

            translate_document(
                api_key=api_key,
                analysis=analysis,
                config=self.config,
                progress_cb=on_trans_progress,
                cancel_check=self._is_cancelled,
            )

            self.progress_sig.emit(90, "Menyusun ulang PDF sesuai template & layout asli...")
            tmp_dir = Path(tempfile.gettempdir()) / "jurnaltrans_id"
            tmp_dir.mkdir(parents=True, exist_ok=True)
            src_stem = Path(self.source_pdf).stem
            temp_out = str(tmp_dir / f"{src_stem}_ID.pdf")

            rebuild_translated_pdf(
                analysis=analysis,
                output_path=temp_out,
                config=self.config,
                cancel_check=self._is_cancelled,
            )
            self.progress_sig.emit(100, "Selesai!")
            self.finished_sig.emit(temp_out)
        except ConversionCancelled:
            self.cancelled_sig.emit()
        except Exception as exc:
            if self._is_cancelled():
                self.cancelled_sig.emit()
            else:
                self.error_sig.emit(str(exc))


# ---------------------------------------------------------------------------
# Dialog API Key (Asinkron -> Tidak Pernah Freeze)
# ---------------------------------------------------------------------------

class SettingsDialog(QDialog):
    def __init__(self, config: AppConfig, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.config = config
        self._test_worker: Optional[ApiTestWorker] = None
        self._draft_keys: Dict[str, str] = {
            "gemini": config.gemini_api_key,
            "openrouter": config.openrouter_api_key,
        }
        self._draft_models: Dict[str, str] = {
            "gemini": config.model_name or DEFAULT_MODEL,
            "openrouter": config.openrouter_model or DEFAULT_OPENROUTER_MODEL,
        }
        self._current_prov = "openrouter" if config.provider == "openrouter" else "gemini"

        self.setWindowTitle("API Key")
        self.setFixedWidth(470)
        self.setStyleSheet(DARK_STYLESHEET)

        lay = QVBoxLayout(self)
        lay.setSpacing(11)
        lay.setContentsMargins(20, 20, 20, 20)

        lay.addWidget(QLabel("<b>Provider AI</b>"))
        self.provider_combo = QComboBox()
        self.provider_combo.addItem("Gemini API", "gemini")
        self.provider_combo.addItem("OpenRouter (Gratis :free / Multi-Model)", "openrouter")
        self.provider_combo.setCurrentIndex(1 if self._current_prov == "openrouter" else 0)
        self.provider_combo.currentIndexChanged.connect(self._on_provider_changed)
        lay.addWidget(self.provider_combo)

        self.key_lbl = QLabel("<b>API Key</b>")
        lay.addWidget(self.key_lbl)
        self.key_input = QLineEdit()
        self.key_input.setEchoMode(QLineEdit.PasswordEchoOnEdit)
        lay.addWidget(self.key_input)

        self.model_lbl = QLabel("<b>Model</b>")
        lay.addWidget(self.model_lbl)
        self.model_combo = QComboBox()
        self.model_combo.setEditable(True)
        lay.addWidget(self.model_combo)

        test_row = QHBoxLayout()
        self.test_btn = QPushButton("Uji Koneksi")
        self.test_btn.setObjectName("ghostBtn")
        self.test_btn.setCursor(Qt.PointingHandCursor)
        self.test_btn.clicked.connect(self._test_conn)
        test_row.addWidget(self.test_btn)

        self.test_lbl = QLabel("")
        self.test_lbl.setWordWrap(True)
        self.test_lbl.setStyleSheet("font-size:12px;color:#94a3b8;")
        test_row.addWidget(self.test_lbl, 1)
        lay.addLayout(test_row)

        btns = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        save_btn = btns.button(QDialogButtonBox.Save)
        cancel_btn = btns.button(QDialogButtonBox.Cancel)
        save_btn.setText("Simpan")
        save_btn.setObjectName("ghostBtn")
        cancel_btn.setText("Batal")
        cancel_btn.setObjectName("ghostBtn")
        btns.accepted.connect(self.accept)
        btns.rejected.connect(self.reject)
        lay.addWidget(btns)

        self._load_provider_fields(self._current_prov)

    def _save_current_draft(self) -> None:
        self._draft_keys[self._current_prov] = self.key_input.text().strip()
        self._draft_models[self._current_prov] = self.model_combo.currentText().strip()

    def _load_provider_fields(self, prov: str) -> None:
        self._current_prov = prov
        self.model_combo.clear()
        if prov == "openrouter":
            self.key_lbl.setText("<b>OpenRouter API Key</b>")
            self.key_input.setPlaceholderText("Tempel OpenRouter API Key (sk-or-v1-...) di sini")
            self.model_lbl.setText("<b>Model OpenRouter (bisa pilih atau ketik manual)</b>")
            self.model_combo.addItems(OPENROUTER_FREE_MODELS)
            self.model_combo.setCurrentText(self._draft_models["openrouter"] or DEFAULT_OPENROUTER_MODEL)
        else:
            self.key_lbl.setText("<b>Gemini API Key</b>")
            self.key_input.setPlaceholderText("Tempel Gemini API Key di sini")
            self.model_lbl.setText("<b>Model Gemini (bisa pilih atau ketik manual)</b>")
            self.model_combo.addItems(AVAILABLE_MODELS)
            self.model_combo.setCurrentText(self._draft_models["gemini"] or DEFAULT_MODEL)
        self.key_input.setText(self._draft_keys[prov])
        self.test_lbl.setText("")

    def _on_provider_changed(self) -> None:
        self._save_current_draft()
        new_prov = self.provider_combo.currentData()
        if new_prov in ("gemini", "openrouter") and new_prov != self._current_prov:
            self._load_provider_fields(new_prov)

    def _test_conn(self) -> None:
        if self._test_worker and self._test_worker.isRunning():
            return
        self._save_current_draft()
        self.test_btn.setEnabled(False)
        self.test_lbl.setStyleSheet("font-size:12px;color:#94a3b8;")
        self.test_lbl.setText("Menguji koneksi...")

        default_m = DEFAULT_OPENROUTER_MODEL if self._current_prov == "openrouter" else DEFAULT_MODEL
        worker = ApiTestWorker(
            self._current_prov,
            self.key_input.text().strip(),
            self.model_combo.currentText().strip() or default_m,
        )
        worker.finished_sig.connect(self._on_test_done)
        self._test_worker = worker
        worker.start()

    def _on_test_done(self, ok: bool, msg: str) -> None:
        self.test_btn.setEnabled(True)
        self.test_lbl.setStyleSheet("font-size:12px;color:#4ade80;" if ok else "font-size:12px;color:#f87171;")
        self.test_lbl.setText(msg)

    def closeEvent(self, event: QCloseEvent) -> None:
        if self._test_worker and self._test_worker.isRunning():
            self._test_worker.quit()
            self._test_worker.wait(500)
        super().closeEvent(event)

    def apply_to_config(self) -> None:
        self._save_current_draft()
        self.config.provider = self._current_prov
        self.config.gemini_api_key = self._draft_keys["gemini"]
        self.config.model_name = self._draft_models["gemini"] or DEFAULT_MODEL
        self.config.openrouter_api_key = self._draft_keys["openrouter"]
        self.config.openrouter_model = self._draft_models["openrouter"] or DEFAULT_OPENROUTER_MODEL
        self.config.save()


# ---------------------------------------------------------------------------
# Drop Zone Card (Drag & Drop PDF)
# ---------------------------------------------------------------------------

class DropZoneFrame(QFrame):
    file_dropped = Signal(str)

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setAcceptDrops(True)
        self.setObjectName("dropZone")

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            for url in event.mimeData().urls():
                if url.toLocalFile().lower().endswith(".pdf"):
                    event.acceptProposedAction()
                    self.setProperty("dragging", True)
                    self.style().unpolish(self)
                    self.style().polish(self)
                    return
        event.ignore()

    def dragLeaveEvent(self, event) -> None:
        self.setProperty("dragging", False)
        self.style().unpolish(self)
        self.style().polish(self)

    def dropEvent(self, event: QDropEvent) -> None:
        self.setProperty("dragging", False)
        self.style().unpolish(self)
        self.style().polish(self)
        for url in event.mimeData().urls():
            path = url.toLocalFile()
            if path.lower().endswith(".pdf"):
                self.file_dropped.emit(path)
                return


# ---------------------------------------------------------------------------
# Main Window — Dark Mode, Tanpa Logo, Ultra-Simpel
# ---------------------------------------------------------------------------

class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.config = AppConfig.load()
        self.source_pdf_path: str = ""
        self.result_temp_pdf: str = ""
        self._worker: Optional[OneClickConvertWorker] = None
        self._base_status_msg: str = ""
        self._elapsed_sec: int = 0
        self._elapsed_timer = QTimer(self)
        self._elapsed_timer.setInterval(1000)
        self._elapsed_timer.timeout.connect(self._tick_elapsed)

        self.setWindowTitle("Terjemahkan Jurnal PDF")
        self.resize(740, 500)
        self.setMinimumSize(620, 440)
        self.setStyleSheet(DARK_STYLESHEET)
        self._build_ui()

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        main_lay = QVBoxLayout(central)
        main_lay.setContentsMargins(28, 18, 28, 24)
        main_lay.setSpacing(14)

        # ---- Top Bar (Tanpa logo — hanya tombol "API Key" di pojok kanan) ----
        top_bar = QHBoxLayout()
        top_bar.addStretch()

        self.settings_btn = QPushButton("API Key")
        self.settings_btn.setObjectName("ghostBtn")
        self.settings_btn.setCursor(Qt.PointingHandCursor)
        self.settings_btn.clicked.connect(self._open_settings)
        top_bar.addWidget(self.settings_btn)
        main_lay.addLayout(top_bar)

        # ---- Stacked Views: 0=Upload, 1=Ready/Processing, 2=Done/Download ----
        self.stack = QStackedWidget()
        main_lay.addWidget(self.stack, 1)

        # === PAGE 0: UPLOAD ===
        page_upload = QWidget()
        p0_lay = QVBoxLayout(page_upload)
        p0_lay.setContentsMargins(0, 4, 0, 0)
        p0_lay.setSpacing(14)

        title0 = QLabel("Terjemahkan Jurnal PDF ke Bahasa Indonesia")
        title0.setAlignment(Qt.AlignCenter)
        title0.setStyleSheet("font-size:23px;font-weight:800;color:#f8fafc;")
        p0_lay.addWidget(title0)

        sub0 = QLabel("Layout asli, gambar, tabel, dan persamaan dipertahankan. Istilah teknis Inggris & variabel LaTeX tetap rapi.")
        sub0.setAlignment(Qt.AlignCenter)
        sub0.setWordWrap(True)
        sub0.setStyleSheet("font-size:13px;color:#94a3b8;")
        p0_lay.addWidget(sub0)

        self.drop_zone = DropZoneFrame()
        self.drop_zone.file_dropped.connect(self._on_file_selected)
        dz_lay = QVBoxLayout(self.drop_zone)
        dz_lay.setAlignment(Qt.AlignCenter)
        dz_lay.setSpacing(14)

        self.select_btn = QPushButton("Pilih file PDF")
        self.select_btn.setObjectName("primaryBtn")
        self.select_btn.setCursor(Qt.PointingHandCursor)
        self.select_btn.clicked.connect(self._browse_pdf)
        dz_lay.addWidget(self.select_btn, 0, Qt.AlignCenter)

        drop_hint = QLabel("atau tarik & letakkan file PDF di sini")
        drop_hint.setStyleSheet("font-size:13px;color:#94a3b8;")
        dz_lay.addWidget(drop_hint, 0, Qt.AlignCenter)

        p0_lay.addWidget(self.drop_zone, 1)
        self.stack.addWidget(page_upload)

        # === PAGE 1: READY / PROCESSING ===
        page_work = QWidget()
        p1_lay = QVBoxLayout(page_work)
        p1_lay.setAlignment(Qt.AlignCenter)

        card1 = QFrame()
        card1.setObjectName("card")
        card1.setFixedWidth(520)
        c1_lay = QVBoxLayout(card1)
        c1_lay.setContentsMargins(32, 32, 32, 32)
        c1_lay.setSpacing(14)
        c1_lay.setAlignment(Qt.AlignCenter)

        self.file_name_lbl = QLabel("jurnal.pdf")
        self.file_name_lbl.setAlignment(Qt.AlignCenter)
        self.file_name_lbl.setWordWrap(True)
        self.file_name_lbl.setStyleSheet("font-size:17px;font-weight:700;color:#f8fafc;")
        c1_lay.addWidget(self.file_name_lbl)

        self.file_meta_lbl = QLabel("0 halaman")
        self.file_meta_lbl.setAlignment(Qt.AlignCenter)
        self.file_meta_lbl.setStyleSheet("font-size:13px;color:#94a3b8;")
        c1_lay.addWidget(self.file_meta_lbl)

        self.convert_btn = QPushButton("Terjemahkan Sekarang")
        self.convert_btn.setObjectName("primaryBtn")
        self.convert_btn.setCursor(Qt.PointingHandCursor)
        self.convert_btn.clicked.connect(self._start_convert)
        c1_lay.addWidget(self.convert_btn, 0, Qt.AlignCenter)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(False)
        self.progress_bar.hide()
        c1_lay.addWidget(self.progress_bar)

        self.progress_lbl = QLabel("")
        self.progress_lbl.setAlignment(Qt.AlignCenter)
        self.progress_lbl.setWordWrap(True)
        self.progress_lbl.setStyleSheet("font-size:13px;color:#cbd5e1;")
        self.progress_lbl.hide()
        c1_lay.addWidget(self.progress_lbl)

        self.cancel_btn = QPushButton("Batalkan")
        self.cancel_btn.setObjectName("ghostBtn")
        self.cancel_btn.setCursor(Qt.PointingHandCursor)
        self.cancel_btn.clicked.connect(self._cancel_convert)
        self.cancel_btn.hide()
        c1_lay.addWidget(self.cancel_btn, 0, Qt.AlignCenter)

        self.change_file_btn = QPushButton("Ganti file PDF")
        self.change_file_btn.setObjectName("ghostBtn")
        self.change_file_btn.setCursor(Qt.PointingHandCursor)
        self.change_file_btn.clicked.connect(self._reset_to_upload)
        c1_lay.addWidget(self.change_file_btn, 0, Qt.AlignCenter)

        p1_lay.addWidget(card1, 0, Qt.AlignCenter)
        self.stack.addWidget(page_work)

        # === PAGE 2: DONE / DOWNLOAD ===
        page_done = QWidget()
        p2_lay = QVBoxLayout(page_done)
        p2_lay.setAlignment(Qt.AlignCenter)

        card2 = QFrame()
        card2.setObjectName("card")
        card2.setFixedWidth(520)
        c2_lay = QVBoxLayout(card2)
        c2_lay.setContentsMargins(32, 34, 32, 34)
        c2_lay.setSpacing(16)
        c2_lay.setAlignment(Qt.AlignCenter)

        done_title = QLabel("Jurnal PDF berhasil diterjemahkan")
        done_title.setAlignment(Qt.AlignCenter)
        done_title.setStyleSheet("font-size:20px;font-weight:800;color:#4ade80;")
        c2_lay.addWidget(done_title)

        self.done_sub_lbl = QLabel("Siap diunduh dengan layout asli terjaga.")
        self.done_sub_lbl.setAlignment(Qt.AlignCenter)
        self.done_sub_lbl.setWordWrap(True)
        self.done_sub_lbl.setStyleSheet("font-size:13px;color:#94a3b8;")
        c2_lay.addWidget(self.done_sub_lbl)

        self.download_btn = QPushButton("Unduh PDF Hasil")
        self.download_btn.setObjectName("downloadBtn")
        self.download_btn.setCursor(Qt.PointingHandCursor)
        self.download_btn.clicked.connect(self._download_result)
        c2_lay.addWidget(self.download_btn, 0, Qt.AlignCenter)

        bottom_row = QHBoxLayout()
        bottom_row.setSpacing(10)

        self.open_btn = QPushButton("Buka PDF")
        self.open_btn.setObjectName("ghostBtn")
        self.open_btn.setCursor(Qt.PointingHandCursor)
        self.open_btn.clicked.connect(self._open_temp_result)
        bottom_row.addWidget(self.open_btn)

        self.another_btn = QPushButton("Terjemahkan File Lain")
        self.another_btn.setObjectName("ghostBtn")
        self.another_btn.setCursor(Qt.PointingHandCursor)
        self.another_btn.clicked.connect(self._reset_to_upload)
        bottom_row.addWidget(self.another_btn)

        c2_lay.addLayout(bottom_row)
        p2_lay.addWidget(card2, 0, Qt.AlignCenter)
        self.stack.addWidget(page_done)

    # -----------------------------------------------------------------------
    # Handlers
    # -----------------------------------------------------------------------

    def _open_settings(self) -> bool:
        dlg = SettingsDialog(self.config, self)
        if dlg.exec() == QDialog.Accepted:
            dlg.apply_to_config()
            return True
        return False

    def _browse_pdf(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Pilih File Jurnal PDF", "", "PDF Files (*.pdf)")
        if path:
            self._on_file_selected(path)

    def _on_file_selected(self, path: str) -> None:
        try:
            with fitz.open(path) as doc:
                n_pages = len(doc)
            if n_pages == 0:
                raise ValueError("File PDF kosong (0 halaman).")
        except Exception as exc:
            QMessageBox.critical(self, "File Tidak Valid", f"Gagal membaca file PDF:\n{exc}")
            return

        self.source_pdf_path = path
        self.result_temp_pdf = ""
        p = Path(path)
        size_mb = p.stat().st_size / (1024 * 1024)
        self.file_name_lbl.setText(p.name)
        self.file_meta_lbl.setText(f"{n_pages} halaman  •  {size_mb:.2f} MB")

        self._show_ready_state()
        self.stack.setCurrentIndex(1)

    def _show_ready_state(self) -> None:
        self.convert_btn.show()
        self.convert_btn.setEnabled(True)
        self.change_file_btn.show()
        self.progress_bar.hide()
        self.progress_lbl.hide()
        self.cancel_btn.hide()
        self.cancel_btn.setEnabled(True)
        self.settings_btn.setEnabled(True)

    def _start_convert(self) -> None:
        if self._worker and self._worker.isRunning():
            return
        if not self.config.active_api_key().strip():
            prov_name = "OpenRouter" if self.config.provider == "openrouter" else "Gemini"
            QMessageBox.information(
                self,
                "API Key Belum Diisi",
                f"Silakan masukkan API Key {prov_name} Anda terlebih dahulu.",
            )
            if not self._open_settings() or not self.config.active_api_key().strip():
                return

        self.convert_btn.hide()
        self.change_file_btn.hide()
        self.settings_btn.setEnabled(False)
        self.progress_bar.setValue(4)
        self.progress_bar.show()
        self._base_status_msg = "Memulai konversi..."
        self._elapsed_sec = 0
        self.progress_lbl.setText(f"{self._base_status_msg} [00:00]")
        self.progress_lbl.show()
        self._elapsed_timer.start()
        self.cancel_btn.setEnabled(True)
        self.cancel_btn.show()

        worker = OneClickConvertWorker(self.source_pdf_path, self.config)
        worker.progress_sig.connect(self._on_progress)
        worker.finished_sig.connect(self._on_finished)
        worker.cancelled_sig.connect(self._on_cancelled)
        worker.error_sig.connect(self._on_error)
        self._worker = worker
        worker.start()

    def _cancel_convert(self) -> None:
        if self._worker and self._worker.isRunning():
            self.cancel_btn.setEnabled(False)
            self.progress_lbl.setText("Membatalkan proses...")
            self._worker.request_cancel()
            self._worker.requestInterruption()

    def _tick_elapsed(self) -> None:
        self._elapsed_sec += 1
        mm, ss = divmod(self._elapsed_sec, 60)
        self.progress_lbl.setText(f"{self._base_status_msg} [{mm:02d}:{ss:02d}]")

    def _on_progress(self, pct: int, msg: str) -> None:
        self.progress_bar.setValue(pct)
        self._base_status_msg = msg
        mm, ss = divmod(self._elapsed_sec, 60)
        self.progress_lbl.setText(f"{msg} [{mm:02d}:{ss:02d}]")

    def _on_finished(self, temp_out_path: str) -> None:
        self._elapsed_timer.stop()
        self.result_temp_pdf = temp_out_path
        self.settings_btn.setEnabled(True)
        self.done_sub_lbl.setText(f"{Path(self.source_pdf_path).stem}_ID.pdf")
        self.stack.setCurrentIndex(2)

    def _on_cancelled(self) -> None:
        self._elapsed_timer.stop()
        self._show_ready_state()

    def _on_error(self, err: str) -> None:
        self._elapsed_timer.stop()
        self._show_ready_state()
        QMessageBox.critical(self, "Gagal Memproses", err)

    def _download_result(self) -> None:
        if not self.result_temp_pdf or not os.path.exists(self.result_temp_pdf):
            return
        default_name = f"{Path(self.source_pdf_path).stem}_ID.pdf"
        initial_dir = self.config.last_output_dir or str(Path(self.source_pdf_path).parent)
        os.makedirs(initial_dir, exist_ok=True)
        save_path, _ = QFileDialog.getSaveFileName(
            self,
            "Simpan PDF Hasil Terjemahan",
            str(Path(initial_dir) / default_name),
            "PDF Files (*.pdf)",
        )
        if not save_path:
            return
        if not save_path.lower().endswith(".pdf"):
            save_path += ".pdf"
        try:
            shutil.copy2(self.result_temp_pdf, save_path)
            self.config.last_output_dir = str(Path(save_path).parent)
            self.config.save()
            QMessageBox.information(self, "Berhasil Diunduh", f"PDF tersimpan di:\n{save_path}")
        except Exception as exc:
            QMessageBox.critical(
                self,
                "Gagal Menyimpan",
                f"Tidak dapat menyimpan ke lokasi tersebut (pastikan file tidak sedang dibuka):\n{exc}",
            )

    def _open_temp_result(self) -> None:
        if self.result_temp_pdf and os.path.exists(self.result_temp_pdf):
            try:
                os.startfile(self.result_temp_pdf)
            except Exception as exc:
                QMessageBox.warning(self, "Gagal Membuka PDF", f"Tidak dapat membuka PDF secara otomatis:\n{exc}")

    def _reset_to_upload(self) -> None:
        self.source_pdf_path = ""
        self.result_temp_pdf = ""
        self.stack.setCurrentIndex(0)

    def closeEvent(self, event: QCloseEvent) -> None:
        if self._worker and self._worker.isRunning():
            self._worker.request_cancel()
            self._worker.requestInterruption()
            self._worker.wait(2500)
        super().closeEvent(event)
