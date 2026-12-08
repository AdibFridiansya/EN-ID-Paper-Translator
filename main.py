"""Entry point aplikasi desktop penerjemah jurnal PDF (Dark Mode)."""

import sys
from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import QApplication
from src.gui.main_window import MainWindow


def _apply_dark_palette(app: QApplication) -> None:
    palette = QPalette()
    palette.setColor(QPalette.Window, QColor("#0f1117"))
    palette.setColor(QPalette.WindowText, QColor("#f1f5f9"))
    palette.setColor(QPalette.Base, QColor("#1e2433"))
    palette.setColor(QPalette.AlternateBase, QColor("#161a23"))
    palette.setColor(QPalette.ToolTipBase, QColor("#161a23"))
    palette.setColor(QPalette.ToolTipText, QColor("#f1f5f9"))
    palette.setColor(QPalette.Text, QColor("#f1f5f9"))
    palette.setColor(QPalette.Button, QColor("#1e2433"))
    palette.setColor(QPalette.ButtonText, QColor("#f1f5f9"))
    palette.setColor(QPalette.Highlight, QColor("#ef4444"))
    palette.setColor(QPalette.HighlightedText, QColor("#ffffff"))
    app.setPalette(palette)


def main() -> None:
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    _apply_dark_palette(app)
    win = MainWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
