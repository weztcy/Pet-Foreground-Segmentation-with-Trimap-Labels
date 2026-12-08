# Pet Foreground Segmentation with Trimap Labels

Latih model segmentasi semantik biner yang memisahkan kucing atau anjing dari latar belakang. Hasil inferensi berupa mask foreground PNG berukuran sama dengan gambar asli dan overlay. Gunakan trimap sebagai supervisi dan metadata spesies atau ras untuk meninjau hasil. [Oxford-IIIT Pet Dataset](https://www.robots.ox.ac.uk/~vgg/data/pets/)

## 1. Persiapan dan keluaran

Jadikan folder tempat `TASK.md` berada sebagai root proyek. Kerjakan tahap 1–10 dan jalankan pipeline pada dataset lokal. Simpan `dataset/raw/` dan `dataset/manifests/` sebagai sumber baca-saja. Tulis data turunan, prediksi, dan catatan eksekusi pada jalur keluaran di bawah. Pakai path relatif, termasuk pada perintah, konfigurasi, dan laporan.

1. Inventarisasi versi Python, perangkat CPU/GPU, RAM/VRAM, dan ruang kosong. Gunakan **OpenCV** (`opencv-python`) sebagai fokus tech stack utama pada pipeline computer vision (pembacaan & audit gambar/mask, resize `cv2.INTER_NEAREST` dan padding `cv2.copyMakeBorder`, pemetaan ulang ke dimensi asli, pascaproses morfologi/kontur bila relevan, serta pembuatan overlay dan mask PNG `0/255`) yang dipadukan dengan backend training **PyTorch** U-Net ringan agar proses training tetap berjalan penuh. Pilih lingkungan Python yang kompatibel dan buat virtual environment. Simpan versi dependensi yang benar-benar dipakai di `requirements.txt`. Catat perangkat, versi framework, sumber bobot awal, dan seed. Gunakan seed 42 sebagai titik awal yang dapat diganti lewat konfigurasi.
2. Catat lisensi atau ketentuan sumber yang tersedia dan asal bobot pretrained di laporan. Kerjakan eksperimen lokal dan gunakan gambar lokal untuk uji serta visualisasi.

### Urutan eksekusi

Dari root proyek, pilih interpreter Python yang kompatibel dengan paket CPU atau GPU yang dipakai. Buat lingkungan virtual, pasang dependensi, lalu jalankan perintah berikut satu per satu. Lanjutkan setelah artefak tahap sebelumnya memenuhi pemeriksaan pada bagian terkait. Jadikan `run.py` dan `configs/project.yaml` jalur standar. Simpan path input, seed, parameter eksperimen, dan aturan evaluasi di konfigurasi agar dapat diperiksa ulang.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run.py audit --config configs/project.yaml
.\.venv\Scripts\python.exe run.py prepare --config configs/project.yaml
.\.venv\Scripts\python.exe run.py train --config configs/project.yaml --experiment baseline --run-id smoke-01 --smoke-test
.\.venv\Scripts\python.exe run.py train --config configs/project.yaml --experiment baseline --run-id baseline-01
.\.venv\Scripts\python.exe run.py train --config configs/project.yaml --experiment variant --run-id variant-01
.\.venv\Scripts\python.exe run.py evaluate --config configs/project.yaml --phase validation --runs baseline-01 variant-01
.\.venv\Scripts\python.exe run.py evaluate --config configs/project.yaml --phase holdout --protocol artifacts/evaluation/protocol.json
$gambarUji = 'dataset/raw/images/images/Abyssinian_100.jpg'
.\.venv\Scripts\python.exe run.py predict --protocol artifacts/evaluation/protocol.json --input $gambarUji --output artifacts/predictions/sample
.\.venv\Scripts\python.exe run.py visualize --protocol artifacts/evaluation/protocol.json
```

Perintah `evaluate --phase validation` menjalankan pembandingan di validation dan menghasilkan artefak pemilihan. Periksa hasilnya dan bekukan `protocol.json` sebelum menjalankan tahap holdout. Perintah holdout menggunakan checkpoint dan konfigurasi evaluasi dari protokol tersebut. Simpan perintah yang benar-benar dijalankan, termasuk versi interpreter dan perubahan perangkat atau parameter dari contoh di atas.

### Artefak per tahap

| Tahap | Artefak minimum dan isi |
| --- | --- |
| Persiapan | `run.py`, `configs/project.yaml`, dan `requirements.txt`. Konfigurasi mencakup path relatif, seed, split, preprocessing, eksperimen, evaluator, dan kriteria pemilihan. |
| Audit | `artifacts/data/audit.json` berisi jumlah sumber dan hasil validasi. `artifacts/data/issues.csv` memuat ID sampel, sumber, jenis masalah, keputusan, dan alasan. Simpan juga kasus yang diperbaiki dan kandidat duplikat yang ditinjau. |
| Persiapan data | `artifacts/data/splits.csv` berisi ID unik, path gambar dan anotasi, split, ID kelompok, metadata proyek yang tersedia, dan jumlah unit label valid. Simpan indeks atau anotasi hasil konversi di `artifacts/data/prepared/`. |
| Pelatihan | Dalam `artifacts/runs/<run_id>/`, simpan konfigurasi efektif, log, tabel metrik per epoch, checkpoint terbaik, dan checkpoint terakhir yang dapat dipakai untuk melanjutkan training. Simpan bukti smoke test pada run tersendiri. |
| Evaluasi | Simpan `artifacts/evaluation/protocol.json` dan keluaran di `artifacts/evaluation/<phase>/<split>/<experiment>/`. Setiap hasil mencantumkan ID run, identitas checkpoint, metrik ringkas pada `metrics.json`, tabel metrik per kelas atau irisan, dan prediksi yang bisa dirujuk melalui ID gambar. |
| Inferensi dan visualisasi | Simpan keluaran inferensi dan catatan pengujiannya di `artifacts/predictions/`. Simpan semua PNG yang disebut di bagian 8 di `visualizations/`. |
| Penyerahan | Simpan laporan hasil aktual di `final_report.md`. Sertakan kode sumber aplikasi Streamlit di `app/` dan satu PNG full-page untuk setiap halaman di `screenshots/`. |

## 2. Sumber data dan audit anotasi

- Pasangkan JPG dari `dataset/raw/images/images/` dengan PNG dari `dataset/raw/annotations/annotations/trimaps/` berdasarkan stem. Inventaris lokal mencatat 7.390 JPG dan 7.390 mask asli. Abaikan file AppleDouble berawalan `._`. Periksa signature file, dimensi, orientasi, stem ganda, serta pasangan yang hilang atau rusak.
- Baca mask sebagai indeks label. Pemetaan lokal memakai nilai `1` untuk foreground, `2` untuk background, dan `3` untuk area yang belum diklasifikasikan. Petakan ke ID `1`, `0`, dan `255` untuk training agar `255` dapat dipakai sebagai `ignore_index`. Simpan nilai sumber pada data asli. [README anotasi](dataset/raw/annotations/annotations/README)
- Catat himpunan nilai piksel yang muncul per mask, proporsi foreground dan ignore, serta contoh gambar tanpa cukup piksel valid. Uji transformasi geometris yang seragam antara gambar dan mask menggunakan **OpenCV** (`cv2.resize` dengan `cv2.INTER_NEAREST` untuk mask indeks dan `cv2.copyMakeBorder` untuk mengisi padding mask dengan ID ignore `255`).
- Baca `list.txt`, `trainval.txt`, dan `test.txt` di `dataset/raw/annotations/annotations/` untuk metadata spesies, ras, dan split. Audit distribusi kucing dan anjing serta 37 kategori ras. Tampilkan beberapa overlay dengan legenda tiga nilai trimap.

## 3. Pembagian data

1. Jadikan 3.669 entri `test.txt` sebagai holdout akhir. Bagi 3.680 entri `trainval.txt` menjadi train dan validation internal dengan rasio awal 80/20. Gunakan seed tetap, kelompok duplikat, dan stratifikasi ras sejauh memungkinkan.
2. Catat 41 pasangan di luar split resmi. Batasi benchmark pada pasangan yang menjadi anggota split resmi dan lolos audit. Simpan ID gambar, spesies, ras, split, dan status kecocokan pada indeks.
3. Pilih transformasi, loss, checkpoint, dan threshold mask dari validation. Pertahankan resolusi dan aturan evaluasi yang konsisten saat membandingkan model.

## 4. Pemeriksaan pipeline sebelum pelatihan

1. Gunakan aturan validasi yang sama untuk audit dan konversi. Pertahankan ID gambar yang stabil dan tautkan setiap koreksi atau eksklusi ke sumbernya. Periksa hash file lintas split dan nilai kemiripan kandidat dari metadata, urutan pengambilan, atau gambar. Masukkan gambar berkaitan ke kelompok yang sama saat membuat split internal. Jika kelompok menyentuh holdout yang keanggotaannya dikunci, pertahankan keanggotaan holdout dan keluarkan anggota terkait dari train dan validation.
2. Terapkan augmentasi hanya pada train. Gunakan transformasi deterministik pada validation dan holdout. Gunakan kembali preprocessing model pada CLI inferensi dan dokumentasikan resize, padding, normalisasi, dan pemetaan balik ke dimensi asli.

### Syarat sebelum pelatihan utama

1. Cocokkan ID pada indeks, label hasil konversi, dan `splits.csv`. Setiap gambar valid yang digunakan mempunyai satu ID dan satu split. Hitung ulang jumlah gambar, anotasi valid, negatif valid, dan sampel yang dikeluarkan. Jelaskan selisih terhadap inventaris awal dari daftar masalah.
2. Simpan kriteria pengelompokan, seed, dan hasil pemeriksaan duplikat lintas split. Ulangi `prepare` dengan konfigurasi yang sama dan periksa bahwa keanggotaan serta ID kelompok identik. Simpan SHA-256 `splits.csv` bersama konfigurasi run.
3. Jalankan smoke test pada sampel dari train dan validation. Lakukan minimal satu update optimizer, satu forward validation, pemuatan checkpoint dari proses baru, serta pembuatan satu keluaran inferensi. Periksa nilai loss, ID label, bentuk tensor, dan overlay pada ukuran asli. Lanjutkan pelatihan utama setelah pengecekan lulus.

### Uji khusus proyek

- Uji remap trimap pada mask yang mengandung ketiga nilai sumber. Lakukan resize dan padding pada pasangan potret serta lanskap. Pastikan pad berisi ID ignore dan overlay balik selaras pada ukuran asli. Uji sampel yang seluruhnya ignore agar dilewati atau dikeluarkan dengan status tercatat, serta pastikan loss dan gradien batch valid tetap finite.

## 5. Training dan perbandingan model

1. Gunakan U-Net PyTorch ringan dengan encoder pretrained dan dua kanal logit di atas pipeline gambar dan mask berbasis **OpenCV**. Mulai dari input 384 piksel dengan rasio aspek dipertahankan melalui `cv2.copyMakeBorder`. Gunakan loss cross-entropy dengan `ignore_index=255` sebagai baseline. Pastikan sampel atau batch yang seluruhnya ignore tidak menghasilkan loss yang tak terdefinisi.
2. Latih pembanding dengan menambahkan Dice loss foreground yang dibatasi ke piksel valid. Pertahankan encoder, split, inisialisasi pretrained, ukuran input, dan jadwal training sebanding. Simpan bobot relatif masing-masing komponen loss.
3. Cek model mampu menurunkan loss pada batch kecil sebelum melanjutkan. Pilih checkpoint berdasarkan rerata foreground IoU validation. Gunakan validation untuk memilih threshold probabilitas foreground, lalu simpan threshold bersama konfigurasi inferensi.

### Pelaksanaan dan pencatatan

- Rekam arsitektur, bobot awal, ukuran input, optimizer, learning rate, batch size, jumlah epoch atau update, aturan penghentian, augmentasi, seed, dan cara pemilihan checkpoint. Simpan checkpoint terbaik berdasarkan validation dan checkpoint terakhir yang dapat dilanjutkan, beserta log train dan validation per epoch.
- Jika perangkat kehabisan memori atau training terputus, lanjutkan dari checkpoint yang cocok atau sesuaikan batch size dan kapasitas model. Bila subset train diperlukan, pilih subset ber-seed yang mewakili irisan utama, rekam cakupannya, lalu jalankan ulang pembanding pada subset yang sama. Catat batasan perangkat dan eksperimen yang benar-benar selesai.

### Penguncian konfigurasi evaluasi

- Simpan anggaran eksperimen dan aturan pemilihan di konfigurasi sebelum pelatihan. Bandingkan eksperimen dengan split, evaluator, dan dukungan kelas yang sama. Untuk varian yang hanya mengubah inferensi, gunakan checkpoint yang sama dengan baseline.
- Gunakan validation untuk menyimpan tabel kandidat model atau pascaproses, metrik pemilihan, aturan jika skor seri, serta konfigurasi terpilih. Isi `artifacts/evaluation/protocol.json` dengan hash split, ID run, jalur dan SHA-256 checkpoint, split evaluasi, versi atau konfigurasi evaluator, parameter preprocessing dan pascaproses, serta konfigurasi untuk setiap pembanding akhir.
- Simpan satu hasil evaluasi per kombinasi fase, split, dan eksperimen. Jalankan ulang dengan protokol yang sama untuk memverifikasi hasil jika diperlukan. Catat kegagalan dan pemulihan pada log. Saat melanjutkan training, gunakan checkpoint terakhir yang cocok dengan konfigurasi dan split. Beri ID baru pada run dengan konfigurasi berbeda dan catat hubungan antar-run.

### Pemilihan model dan pascaproses

- Gunakan checkpoint validation terbaik dari tiap skema loss. Pakai threshold awal 0,50 ketika menghitung foreground IoU per epoch. Setelah checkpoint dipilih, uji threshold 0,30 hingga 0,70 dengan langkah 0,05 pada validation. Pilih threshold tiap run dan model akhir berdasarkan rerata IoU foreground per gambar pada piksel valid. Bila seri, pilih threshold yang paling dekat dengan 0,50, lalu pilih latensi yang lebih rendah jika memilih antara model.

## 6. Evaluasi test dan analisis kesalahan

1. Petakan prediksi ke dimensi asli sebelum mengukur hasil terhadap trimap. Gunakan piksel valid saja untuk IoU, Dice, precision, dan recall foreground. Definisikan bagaimana gambar dengan denominator nol ditangani dan laporkan jumlah gambar yang terdampak.
2. Laporkan rerata serta median IoU dan Dice per gambar, precision dan recall dengan skema agregasi yang dicatat, serta hasil per spesies. Jika membandingkan ras, tampilkan jumlah gambar tiap ras. Simpan metrik per gambar dan ringkasan test.
3. Tinjau contoh berhasil dan gagal pada bulu halus, hewan kecil, bagian tubuh yang tertutup, dan warna latar yang mirip. Bedakan area ignore dari area kesalahan pada visualisasi. Gunakan batas area valid saat membandingkan kualitas model.

### Rincian metrik dan pemeriksaan

- Evaluasi kedua skema loss pada gambar test yang sama. Hitung TP, FP, dan FN dari piksel valid pada dimensi asli. Gunakan `IoU = TP/(TP+FP+FN)` dan `Dice = 2TP/(2TP+FP+FN)`. Rata-ratakan hasil per gambar dengan bobot sama untuk IoU dan Dice. Laporkan precision dan recall dari total TP, FP, dan FN serta jumlah gambar valid pada tiap spesies. Gunakan `N/A` jika penyebut bernilai nol.
- Tampilkan nilai ignore secara eksplisit pada panel ground truth dan peta kesalahan. Pada trimap turunan, 255 menandai piksel ignore. Pada mask PNG hasil inferensi, 255 menandai foreground.

## 7. Inferensi dan verifikasi keluaran

Jalankan CLI dari proses baru dengan protokol yang memuat checkpoint dan konfigurasi terpilih. Uji satu gambar valid, satu folder, path yang tidak ditemukan, dan file rusak atau format yang tidak didukung. Pada folder dengan campuran input valid dan rusak, simpan hasil input valid serta status per file. Jaga file sumber dan beri nama keluaran yang unik untuk input yang berpotensi memiliki nama sama.

Catat tiap pengujian di `artifacts/predictions/verification.csv` dengan perintah, status, pesan kesalahan bila ada, dan jalur keluaran. Uji prediksi kosong dengan input yang sesuai atau threshold dari salinan protokol khusus pengujian. Gunakan protokol terpilih untuk menghasilkan contoh final. Hasil yang diharapkan untuk prediksi tanpa foreground adalah mask bernilai nol pada dimensi asli.

Simpan mask foreground biner dengan nilai `0` dan `255` pada resolusi asli, overlay PNG, dan ringkasan yang mencatat dimensi serta jumlah piksel foreground. Pada uji output, buang padding prediksi, kembalikan probabilitas ke ukuran asli, lalu terapkan threshold. Periksa keselarasan overlay pada gambar dengan rasio aspek berbeda.

## 8. Visualisasi PNG wajib

Simpan semua file berikut di `visualizations/`.

| File PNG | Isi |
| --- | --- |
| `01_species_and_split_coverage.png` | Jumlah gambar kucing dan anjing per split serta dukungan ras bila terbaca. |
| `02_mask_area_distribution.png` | Proporsi area foreground dan ignore per gambar. |
| `03_training_curves.png` | Loss train dan foreground IoU validation untuk dua skema loss. |
| `04_test_metrics_by_species.png` | IoU dan Dice kucing dan anjing dengan jumlah gambar. |
| `05_segmentation_examples.png` | Foto, trimap, prediksi mask, dan overlay untuk kasus berhasil serta gagal. Beri warna khusus untuk ignore. |

Buat ulang visualisasi lewat CLI dari metrik dan prediksi yang tersimpan. Ekspor PNG dengan judul, label sumbu, satuan, legenda, dan nama split yang jelas. Gunakan warna dan skala yang konsisten. Sertakan contoh berhasil dan gagal beserta ID gambar dan alasan pemilihannya. Buka semua PNG setelah ekspor dan cocokkan angka, dukungan sampel, dan judul panel dengan data pendukung. Catat temuan tiap PNG di `final_report.md`.

## 9. Aplikasi Streamlit wajib

Buat aplikasi Streamlit agar pengguna dapat mengunggah foto, membandingkan gambar dan mask, serta mengunduh mask. Tampilkan gambar asli, overlay, dan tombol unduh mask PNG. Ikuti langkah berikut.

1. Simpan sumber aplikasi di `app/`, atur dark mode pada semua halaman, dan gunakan checkpoint serta preprocessing CLI yang sudah lolos verifikasi.
2. Uji navigasi dan fitur utama dengan input valid, input tidak valid, hasil kosong, serta perubahan kontrol yang tersedia. Pastikan model dan hasil contoh dapat dimuat saat aplikasi dijalankan dari petunjuk dalam laporan.
3. Buat inventaris halaman. Buka setiap halaman secara bergantian, tampilkan data atau hasil yang representatif, lalu tunggu font, gambar, grafik, dan prediksi selesai dimuat. Ambil satu **screenshot PNG full-page untuk setiap halaman**, dari bagian paling atas sampai bagian paling bawah. Jika ada panel dengan scroll internal, perluas tampilan yang relevan supaya kontennya ikut tertangkap. Simpan dengan nama halaman yang jelas di `screenshots/`.
4. Buka setiap PNG dan cocokkan dengan inventaris halaman. Pastikan dark mode terlihat, seluruh bagian tercakup, serta teks, gambar, dan grafik utuh dan rapi. Ulangi tangkapan yang terpotong, menampilkan area kosong saat loading, atau berisi elemen tumpang tindih. Tautkan seluruh screenshot dan perintah untuk menjalankan aplikasi di laporan.

## 10. Laporan akhir dan verifikasi

Tulis `final_report.md` di folder ini dalam Bahasa Indonesia dengan H1 yang sama dengan judul proyek di atas. Susun isinya dalam urutan berikut.

1. **Ringkasan hasil.** Nyatakan tujuan, model terpilih, hasil utama pada split akhir, dan keterbatasan yang memengaruhi interpretasi.
2. **Data dan kualitas.** Jelaskan format, sumber, aturan label, unit prediksi, jumlah gambar dan anotasi per split, kebijakan eksklusi atau perbaikan, serta hasil pemeriksaan kebocoran.
3. **Metode dan eksperimen.** Jelaskan baseline, perubahan yang diuji, konfigurasi penting, kriteria pemilihan pada validation, perangkat, dan bukti eksekusi.
4. **Hasil dan analisis kesalahan.** Sajikan tabel validation dan test yang berlabel jelas, metrik per kelas atau irisan yang relevan beserta dukungannya, contoh kegagalan, dan batas generalisasi. Tandai metrik tak terdefinisi sebagai `N/A` dengan alasan.
5. **Reproduksi dan artefak.** Sertakan perintah aktual untuk instalasi, audit, persiapan data, train, evaluasi, inferensi, dan ekspor grafik. Tautkan file konfigurasi, manifest split, checkpoint, metrik, prediksi, dan PNG menggunakan jalur relatif. Sertakan petunjuk menjalankan aplikasi Streamlit dan tautan ke screenshot setiap halaman.

Sebelum menyatakan pekerjaan selesai, periksa setiap butir berikut menggunakan artefak yang disebutkan.

- [ ] Dependensi tercatat, konfigurasi dapat dibaca, dan perintah dari root proyek telah dijalankan dengan input yang didokumentasikan.
- [ ] Audit merekonsiliasi jumlah gambar dan anotasi. Manifest split dapat dibuat ulang, pemeriksaan kebocoran tercatat, dan hash split sama dengan yang dipakai run serta evaluator.
- [ ] Smoke test lulus. Baseline dan pembanding sesuai rancangan proyek telah dijalankan. Log, metrik per epoch, checkpoint terbaik, serta checkpoint terakhir tersedia untuk setiap model yang dilatih.
- [ ] Protokol berdasarkan validation tersedia. Checkpoint dan pengaturan yang tercatat dapat dimuat ulang. Semua holdout dan irisan wajib memiliki metrik, jumlah sampel, serta prediksi pada ruang koordinat asli.
- [ ] Uji CLI mencakup input tunggal, folder, kesalahan input, dan keluaran kosong yang dapat diuji. Hasil tertulis cocok dengan overlay atau mask.
- [ ] Semua PNG wajib dibuat ulang dari artefak tersimpan, telah dibuka, dan cocok dengan tabel, split, serta contoh yang dirujuk.
- [ ] Aplikasi Streamlit dapat dijalankan, dark mode berfungsi, dan setiap halaman memiliki PNG full-page yang sudah diperiksa.
- [ ] `final_report.md` melaporkan hasil aktual, batasan, log kegagalan yang berpengaruh, perintah reproduksi, dan tautan relatif yang telah diuji.

Jika suatu tahap gagal, simpan log, perbaiki penyebabnya, dan lanjutkan dari artefak terakhir yang valid. Untuk kendala yang masih menghalangi hasil wajib, tulis tahap, penyebab, upaya pemulihan, dan bukti yang sudah tersedia. Tandai butir yang terdampak sebagai belum selesai.
