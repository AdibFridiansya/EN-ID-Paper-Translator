@echo off
cd /d E:\Jurnal
call E:\Jurnal\.venv\Scripts\activate.bat
pyinstaller --noconfirm --onefile --windowed --name JurnalTransID ^
  --distpath E:\Jurnal --workpath E:\Jurnal\build --specpath E:\Jurnal ^
  --exclude-module PySide6.QtWebEngineCore ^
  --exclude-module PySide6.QtWebEngineWidgets ^
  --exclude-module PySide6.QtMultimedia ^
  --exclude-module PySide6.QtQml ^
  --exclude-module PySide6.QtQuick ^
  --exclude-module PySide6.Qt3DCore ^
  --exclude-module PySide6.QtSql ^
  --exclude-module PySide6.QtSvg ^
  --exclude-module PySide6.QtPrintSupport ^
  --exclude-module PySide6.QtTest ^
  --exclude-module PySide6.QtXml ^
  --exclude-module PySide6.QtOpenGL ^
  --exclude-module PySide6.QtOpenGLWidgets ^
  --exclude-module onnxruntime ^
  --exclude-module pymupdf4llm ^
  --exclude-module pymupdf_layout ^
  --exclude-module tkinter ^
  E:\Jurnal\main.py
echo Build selesai: E:\Jurnal\JurnalTransID.exe
pause
