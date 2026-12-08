# EN-ID Paper Translator

Aplikasi desktop Windows (`.exe`) **Dark Mode** yang simpel (upload → unduh) untuk menerjemahkan jurnal ilmiah PDF berbahasa Inggris ke Bahasa Indonesia menggunakan **Google Gemini API** atau **OpenRouter** (termasuk model `:free`).

## Fitur Utama
- **Pertahankan Layout & Tipografi Asli**: Mendeteksi kolom, jenis & ukuran font, *bold/italic/small-caps*, *run-in heading*, perataan (*justify/center/left*), indentasi paragraf, serta jarak antarbaris sesuai template paper aslinya.
- **Penyelarasan Panjang Kalimat**: Panjang teks terjemahan diselaraskan agar mengisi halaman/kolom persis seperti aslinya tanpa ruang kosong berlebih di bawah halaman.
- **Gambar, Tabel, Persamaan & Referensi Tetap Asli**: Seluruh gambar/diagram, tabel, persamaan (*equations*), dan daftar referensi dipertahankan 100% original (hanya caption seperti `FIGURE X.` → `GAMBAR X.` dan `TABLE I.` → `TABEL I.` yang diterjemahkan).
- **Variabel Persamaan Berbasis LaTeX**: Variabel persamaan di dalam teks prosa diproses dengan notasi LaTeX inline (`$x_i$`, `$\Delta t$`, `$\Phi = 0^\circ$`) dan dirender menjadi tipografi matematika yang rapi di PDF.
- **Istilah Teknis Hybrid**: Kalimat akademis diterjemahkan ke Bahasa Indonesia baku sementara istilah teknis domain tetap dipertahankan dalam bahasa Inggris.

## Cara Pakai
1. Jalankan `JurnalTransID.exe` (atau `python main.py`).
2. Klik **API Key** di pojok kanan atas untuk menyimpan Gemini API Key (cukup sekali saja).
3. Klik **Pilih file PDF** (atau tarik & letakkan PDF ke kotak tengah).
4. Klik **Terjemahkan Sekarang**, lalu klik **Unduh PDF Hasil**.
