# Pet Foreground Segmentation with Trimap Labels

## 1. Ringkasan hasil

Proyek ini melatih model segmentasi semantik biner berbasis **OpenCV** dan **PyTorch ResNet-34 U-Net** untuk memisahkan objek foreground kucing atau anjing dari latar belakang menggunakan supervisi trimap (`1=foreground`, `2=background`, `3=not classified/ignore`) pada **Oxford-IIIT Pet Dataset**. Seluruh komputasi computer vision berat (audit, persiapan data, *smoke test*, pelatihan, evaluasi *validation* & *holdout*, verifikasi CLI inferensi, dan ekspor grafik) dijalankan di cloud melalui **Google Colab GPU** (`NVIDIA RTX PRO 6000 Blackwell Server Edition`), sedangkan aplikasi antarmuka interaktif **Streamlit** dijalankan dan diverifikasi di lingkungan **local**.

Model terpilih berdasarkan kriteria validation (`val_mean_iou` tertinggi pada resolusi asli piksel valid) adalah **`variant-01`** (ResNet-34 U-Net dengan kombinasi loss `1.0 * CrossEntropyLoss(ignore_index=255) + 1.0 * ForegroundDiceLoss`) pada threshold probabilitas **`0.60`**. Pada split **holdout** akhir (`n = 3.668` gambar yang lolos audit dari `3.669` entri `test.txt`), `variant-01` mencapai **Mean Foreground IoU `0.9709`** (Median `0.9954`), **Mean Foreground Dice `0.9826`** (Median `0.9977`), **Micro Precision `0.9747`**, dan **Micro Recall `0.9855`** dengan latensi rata-rata **`4,16 ms/gambar`** pada GPU Colab.

**Keterbatasan utama yang memengaruhi interpretasi:**
- Sekitar 10%–12% area per gambar berupa pita batas *trimap ignore* (`ID=255`, median proporsi `10,9%` di train, `11,0%` di validation, dan `11,8%` di holdout) sehingga metrik evaluasi terfokus pada wilayah foreground dan background yang pasti, bukan pada tepi bulu semi-transparan di dalam pita ignore.
- Ditemukan anomali label *ground truth* bawaan dataset pada sebagian kecil sampel, antara lain `17` mask yang seluruh piksel validnya hanya berisi background (`{2}`, `fg_pixels=0`), serta label foreground/background yang terbalik pada contoh seperti `Persian_273`.
- Model dilatih pada gambar hewan peliharaan tunggal yang umumnya dominan di frame; pada foto dengan objek lain di latar (mis. burung pada `german_shorthaired_58`) atau hewan mengenakan pakaian (`Sphynx_94`), prediksi cenderung memasukkan objek menonjol tersebut sebagai foreground.

---

## 2. Data dan kualitas

### Sumber, lisensi, dan aturan label
- **Sumber dataset:** [Oxford-IIIT Pet Dataset](https://www.robots.ox.ac.uk/~vgg/data/pets/) (Parkhi et al., CVPR 2012), 37 kategori ras (25 ras kucing, 12 ras anjing). Ketentuan sumber pada [README anotasi](dataset/raw/annotations/annotations/README) menyatakan dataset tersedia untuk tujuan penelitian (*research purposes only*) dengan tetap menghormati ketentuan situs asal gambar.
- **Bobot pretrained:** `ResNet34_Weights.IMAGENET1K_V1` dari `torchvision` (lisensi kode `BSD-3-Clause`, bobot pretrained ImageNet-1K).
- **Pemetaan label trimap:**
  - Nilai sumber PNG mentah: `1` = foreground, `2` = background, `3` = *not classified*.
  - Nilai training hasil konversi (`outputs/artifacts/data/prepared/masks/*.png`): `1` = foreground, `0` = background, `255` = `ignore_index`.
  - Nilai keluaran inferensi biner PNG: `255` = foreground, `0` = background pada dimensi asli gambar.

### Audit inventaris dan rekonsiliasi jumlah sampel

| Kategori Audit | Jumlah | Keputusan / Keterangan |
| --- | ---: | --- |
| File `.jpg` valid secara nama di `dataset/raw/images/images/` | 7.390 | Dipasangkan berdasarkan *stem* dengan mask PNG |
| File `.png` valid secara nama di `dataset/raw/annotations/annotations/trimaps/` | 7.390 | Pasangan sempurna (`only_images=0`, `only_trimaps=0`) |
| File AppleDouble `._*` di `trimaps/` | 7.390 | Diabaikan sesuai spesifikasi (`0` di `images/`) |
| File non-JPG di `images/` (`.mat`: `Abyssinian_100/101/102.mat`) | 3 | Dikeluarkan (`excluded_non_image`) |
| Gambar gagal pemeriksaan *magic bytes* JPEG (`invalid_file_signature`) | 10 | Dikeluarkan (`3` dari `trainval`, `1` dari `holdout`, `6` dari luar split resmi) |
| Pasangan lolos dekode & dimensi cocok di luar split resmi (`trainval.txt` / `test.txt`) | 35 | Dikeluarkan dari benchmark (`excluded_from_benchmark`; `41 - 6 = 35`) |
| Gambar grayscale 1-kanal | 3 | Diperbaiki ke 3-kanal RGB (`repaired_to_rgb`) |
| Gambar dengan tag EXIF `orientation=0` | 5 | Dipertahankan urutan piksel mentah OpenCV karena cocok dengan dimensi trimap |
| Mask tanpa piksel foreground (`fg_pixels=0`, nilai hanya `{2}`) | 17 | Dipertahankan dengan penjagaan pembagi nol (`N/A` jika `TP+FP+FN=0`) |
| Duplikat lintas-split yang menyentuh `holdout` (`cross_split_duplicate_leakage`) | 21 | Anggota `holdout` dipertahankan; anggota terkait di `trainval` dikeluarkan |

### Pembagian data dan pemeriksaan kebocoran

Setelah mengeluarkan `10` gambar bertanda tangan JPEG tidak valid, `35` pasangan di luar split resmi, dan `21` sampel `trainval` yang termasuk kelompok duplikat SHA-256 / near-duplicate *dHash* (`hamming <= 2` dan `thumb_mae <= 0.045`) bersama sampel `holdout`, tersisa **7.324 sampel benchmark** pada [splits.csv](outputs/artifacts/data/splits.csv) (`SHA-256: 69ce292826198790b38be76df3c56fe45d9afc9fd22009267096e5093b467174`):

| Split | Total Gambar | Kucing (`Cat`) | Anjing (`Dog`) | Grup Unik | Overlap Grup Lintas Split |
| --- | ---: | ---: | ---: | ---: | ---: |
| `train` | 2.923 | 917 | 2.006 | 2.916 | 0 |
| `validation` | 733 | 264 | 469 | 729 | 0 |
| `holdout` | 3.668 | 1.182 | 2.486 | 3.662 | 0 |
| **Total Benchmark** | **7.324** | **2.363** | **4.961** | **7.307** | **0** |

Determinisme `prepare` diverifikasi di Google Colab dengan menjalankan perintah `prepare` dua kali berturut-turut dan menghasilkan `splits_sha256` yang identik. Uji transformasi geometris OpenCV pada gambar potret dan lanskap serta uji unit proyek (`self-test`) lulus seluruhnya.

![Cakupan Spesies dan Split](outputs/visualizations/01_species_and_split_coverage.png)

![Distribusi Area Mask](outputs/visualizations/02_mask_area_distribution.png)

---

## 3. Metode dan eksperimen

### Pipeline OpenCV dan Arsitektur
- **Preprocessing (`src/preprocessing.py`):** Pembacaan gambar & trimap menggunakan **OpenCV** (`cv2.imread`). Gambar dan mask diubah ukurannya mempertahankan rasio aspek ke kotak `384 × 384` (`cv2.INTER_AREA`/`cv2.INTER_LINEAR` untuk gambar, `cv2.INTER_NEAREST` untuk mask) dan diberi padding simetris via `cv2.copyMakeBorder` (nilai `[0, 0, 0]` pada gambar dan `255` pada mask agar area padding diabaikan oleh loss). Normalisasi mengikuti mean/std ImageNet.
- **Augmentasi (khusus `train`):** *Horizontal flip* (`p=0.5`), *affine scale-shift* (`p=0.30`, skala `0.90–1.10`, border mask `255`), dan *brightness/contrast jitter* (`p=0.35`, limit `±0.12`). Evaluasi `validation`, `holdout`, dan inferensi CLI memakai transformasi deterministik tanpa augmentasi.
- **Pemetaan balik ke resolusi asli:** Peta probabilitas foreground berukuran `384 × 384` dipotong padding-nya lalu di-resize kembali ke dimensi asli `(orig_w, orig_h)` menggunakan `cv2.resize(..., interpolation=cv2.INTER_LINEAR)` sebelum thresholding menjadi mask PNG `0/255`.
- **Model:** `ResNet34UNet` (`2` kanal logit output: background `0`, foreground `1`) dengan encoder `resnet34` pretrained `IMAGENET1K_V1` dan decoder U-Net 5 tahap (`[256, 128, 64, 32]`).
- **Jadwal training bersama:** Optimizer `AdamW` (`lr=3e-4`, `weight_decay=1e-4`), scheduler `CosineAnnealingLR` (`eta_min=1e-6`), `batch_size=16`, `12` epoch, AMP aktif (`float16` autocast pada CUDA), `seed=42`.

### Eksperimen dan Kriteria Pemilihan
1. **Smoke Test (`smoke-01`):** `2` epoch pada `16` sampel train & `8` sampel validation (`2,68 detik`). Terbukti mampu memuat ulang checkpoint `best.pt` pada proses terpisah serta menghasilkan mask `0/255` dan overlay pada ukuran asli `500 × 333` (`staffordshire_bull_terrier_128`).
2. **Baseline (`baseline-01`):** `CrossEntropyLoss(ignore_index=255)` dengan penjagaan jika seluruh batch bertipe ignore. Cek penurunan loss awal pada *tiny batch*: `0,7454 -> 0,6008`. Waktu training: `126,75 detik` (`best epoch = 12`).
3. **Variant (`variant-01`):** `1.0 * CrossEntropyLoss(ignore_index=255) + 1.0 * ForegroundDiceLoss` (Dice dihitung khusus pada piksel valid `mask != 255`). Cek penurunan loss awal: `1,4179 -> 1,1787`. Waktu training: `127,82 detik` (`best epoch = 10`).
4. **Kriteria pemilihan validation (`protocol.json`):** *Sweep* threshold `0,30` hingga `0,70` (langkah `0,05`) pada split `validation` di resolusi asli. Model dan threshold dipilih berdasarkan **Mean Foreground IoU** tertinggi (seri: threshold paling dekat `0,50`, lalu latensi lebih rendah).

### Perangkat Eksekusi
- **Cloud Compute (Google Colab):** Python `3.13.16`, PyTorch `2.14.1+cu130`, TorchVision `0.29.1+cu130`, OpenCV `4.14.0`, GPU **NVIDIA RTX PRO 6000 Blackwell Server Edition** (`94,97 GiB` VRAM, CUDA `13.0`), CPU `48` core, RAM `176,88 GB`.
- **Local App & Verification (Windows `.venv`):** Python `3.12.10`, PyTorch `2.15.0+cpu`, TorchVision `0.29.2+cpu`, OpenCV `5.1.0`, Streamlit `1.68.0`, Pandas `3.1.2`, scikit-learn `1.9.1`, Matplotlib `3.11.2`, PyYAML `6.0.4`.

---

## 4. Hasil dan analisis kesalahan

### Perbandingan pada Validation (n = 733 gambar, resolusi asli)

| Run ID | Eksperimen | Threshold Terpilih | Mean IoU | Median IoU | Mean Dice | Micro Precision | Micro Recall | Latensi (ms/gbr) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline-01` | `baseline` (CE) | 0,50 | 0,9680 | 0,9931 | 0,9810 | 0,8664 | 0,9860 | 4,44 |
| **`variant-01`** | **`variant` (CE + Dice)** | **0,60** | **0,9710** | **0,9923** | **0,9827** | **0,8674** | **0,9880** | **4,16** |

`variant-01` dipilih dan dibekukan dalam [protocol.json](outputs/artifacts/evaluation/protocol.json) karena memperoleh `val_mean_iou` lebih tinggi (`0,9710` vs `0,9680`) sekaligus latensi lebih rendah (`4,16 ms` vs `4,44 ms`).

![Kurva Training dan Validation](outputs/visualizations/03_training_curves.png)

### Perbandingan pada Holdout Akhir (n = 3.668 gambar, resolusi asli, piksel valid)

| Run ID | Eksperimen | Threshold | Zero-Denom | Mean IoU | Median IoU | Mean Dice | Median Dice | Micro Precision | Micro Recall | Latensi (ms/gbr) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline-01` | `baseline` (CE) | 0,50 | 0 | 0,9696 | 0,9952 | 0,9815 | 0,9976 | 0,9742 | 0,9862 | 4,22 |
| **`variant-01`** | **`variant` (CE + Dice)** | **0,60** | **0** | **0,9709** | **0,9954** | **0,9826** | **0,9977** | **0,9747** | **0,9855** | **4,16** |

*Catatan Zero-Denominator:* Meskipun terdapat sampel tanpa piksel foreground pada ground truth (`fg_pixels=0`), seluruh `3.668` gambar holdout memiliki penyebut `TP + FP + FN > 0` (karena prediksi mengandung piksel foreground, sehingga IoU dan Dice terdefinisi sebagai `0,0` dan `zero_iou_denom_count = 0`). Bila suatu sampel menghasilkan `TP = FP = FN = 0`, evaluator melaporkannya sebagai `N/A`.

### Metrik Holdout per Spesies

| Model | Spesies | Jumlah Gambar | Zero-Denom | Mean IoU | Median IoU | Mean Dice | Micro Precision | Micro Recall |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline-01` | `Cat` | 1.182 | 0 | 0,9619 | 0,9956 | 0,9757 | 0,9550 | 0,9831 |
| `baseline-01` | `Dog` | 2.486 | 0 | 0,9733 | 0,9950 | 0,9843 | 0,9851 | 0,9879 |
| **`variant-01`** | **`Cat`** | **1.182** | **0** | **0,9640** | **0,9956** | **0,9777** | **0,9568** | **0,9814** |
| **`variant-01`** | **`Dog`** | **2.486** | **0** | **0,9743** | **0,9952** | **0,9850** | **0,9848** | **0,9878** |

![Metrik Holdout per Spesies](outputs/visualizations/04_test_metrics_by_species.png)

### Ringkasan Metrik per Ras (37 Ras pada Holdout, `variant-01`)
Pada tabel lengkap [by_breed.csv](outputs/artifacts/evaluation/holdout/holdout/variant/by_breed.csv), performa terbaik dicapai pada ras anjing berbulu kontras dan berbadan besar seperti **`samoyed`** (`n=100`, Mean IoU `0,9892`, Mean Dice `0,9943`), **`leonberger`** (`n=100`, IoU `0,9868`), dan **`scottish_terrier`** (`n=99`, IoU `0,9853`). Sebaliknya, ras dengan rata-rata IoU terendah berada pada **`Sphynx`** (`n=100`, IoU `0,9320`, Dice `0,9598`), **`Persian`** (`n=100`, IoU `0,9383`, Dice `0,9509`), dan **`Abyssinian`** (`n=97`, IoU `0,9533`). Penurunan pada `Persian` dan `Sphynx` dipengaruhi langsung oleh kasus anomali label trimap serta kucing berbusana.

### Analisis Kesalahan Kualitatif

Pada `3.668` gambar holdout, **`3.416` gambar (`93,1%`)** mencapai IoU ≥ `0,90`, sedangkan `48` gambar berada pada rentang `0 < IoU < 0,70` dan `10` gambar bernilai `IoU = 0,0`. Tinjauan visual pada [05_segmentation_examples.png](outputs/visualizations/05_segmentation_examples.png) memisahkan tiga kelompok utama:
- **Kasus berhasil:** `Abyssinian_210` (IoU `1,000`), `american_bulldog_35` (IoU `1,000`, orientasi lanskap), dan `yorkshire_terrier_45` (IoU `1,000`, `ignore_ratio=0,2119` — batas bulu panjang ditangani secara tepat di pita ignore `255`).
- **Kegagalan model nyata:**
  - *Pakaian / oklusi parsial (`Sphynx_94`, IoU `0,2730`, `fg_ratio=0,0465`):* Anotasi trimap hanya menandai kepala dan kaki tanpa baju sebagai foreground, sedangkan model menandai seluruh tubuh kucing beserta sweternya sebagai foreground (FP pada area baju).
  - *Objek pengganggu / latar kompleks (`german_shorthaired_58`, IoU `0,3807`, `fg_ratio=0,0611`):* Model mendeteksi anjing dengan baik, tetapi turut menandai burung yang terbang di sudut kiri atas sebagai foreground (FP).
- **Anomali label ground truth (`Persian_273`, IoU `0,0000`):** Model mensegmentasi kucing Persia putih dengan sangat akurat, namun trimap ground truth dataset memiliki label foreground dan background yang terbalik.

![Contoh Segmentasi Berhasil dan Gagal](outputs/visualizations/05_segmentation_examples.png)

### Temuan Pemeriksaan Visualisasi PNG
Seluruh 5 PNG di `outputs/visualizations/` telah dibuka dan dicocokkan langsung dengan tabel `audit.json`, `prepare_summary.json`, `metrics_per_epoch.csv`, `by_species.csv`, dan `examples_metadata.json`. Selama peninjauan awal, `03_training_curves.png` diperbaiki batas sumbu-Y-nya agar label epoch terbaik tidak bersinggungan dengan tepi grafik, dan `05_segmentation_examples.png` ditingkatkan dari 4 menjadi 5 kolom terpisah agar panel mask `0/255` terpisah jelas dari overlay serta menampilkan kegagalan model nyata di samping anomali label dataset.

---

## 5. Reproduksi dan artefak

### Perintah Eksekusi Aktual

**1. Cloud Computer Vision Pipeline (Google Colab GPU):**
Seluruh tahap pelatihan dan evaluasi dijalankan melalui notebook Colab menggunakan [run.py](run.py) dan [configs/project.yaml](configs/project.yaml):

```bash
python run.py self-test --config configs/project.yaml
python run.py audit --config configs/project.yaml
python run.py prepare --config configs/project.yaml
python run.py train --config configs/project.yaml --experiment baseline --run-id smoke-01 --smoke-test
python run.py train --config configs/project.yaml --experiment baseline --run-id baseline-01
python run.py train --config configs/project.yaml --experiment variant --run-id variant-01
python run.py evaluate --config configs/project.yaml --phase validation --runs baseline-01 variant-01
python run.py evaluate --config configs/project.yaml --phase holdout --protocol outputs/artifacts/evaluation/protocol.json
python run.py predict --protocol outputs/artifacts/evaluation/protocol.json --input dataset/raw/images/images/Abyssinian_100.jpg --output outputs/artifacts/predictions/sample
python run.py verify-predict --protocol outputs/artifacts/evaluation/protocol.json
python run.py visualize --config configs/project.yaml --protocol outputs/artifacts/evaluation/protocol.json
```

**2. Lingkungan Lokal & Verifikasi Aplikasi Streamlit (Windows PowerShell, Python 3.12.10):**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run.py self-test --config configs/project.yaml
.\.venv\Scripts\python.exe run.py visualize --config configs/project.yaml --protocol outputs/artifacts/evaluation/protocol.json
.\.venv\Scripts\streamlit.exe run app/Home.py --server.port 8501
```

### Hasil Verifikasi CLI Inferensi ([verification.csv](outputs/artifacts/predictions/verification.csv))

| Kasus Uji | Status | Output / Perilaku Aktual |
| --- | --- | --- |
| `single_valid_image` (`Abyssinian_100.jpg`) | `ok` | Mask `0/255` (`394 × 500`, `62.629` px foreground) & overlay di [outputs/artifacts/predictions/sample](outputs/artifacts/predictions/sample/summary.json) |
| `folder_mixed_valid_corrupt_collision` | `ok` | `2` gambar valid (termasuk nama file kembar `pet_sample.jpg` -> nama unik `pet_sample_0da66f_mask.png`) tersimpan, `2` file rusak/`.txt` tercatat error di [test_folder/summary.json](outputs/artifacts/predictions/test_folder/summary.json) |
| `missing_input_path` | `expected_error` | Keluar bersih dengan kode error dan pesan `ERROR: Input path not found` |
| `single_corrupt_image` | `expected_error` | Keluar bersih dengan kode error dan pesan `ERROR: Corrupt or unreadable image file` |
| `empty_prediction_threshold_test` | `ok_empty_zero_mask` | Salinan protokol uji (`threshold=1.01`) menghasilkan mask bernilai nol penuh (`0` px foreground) pada ukuran asli `394 × 500` |

### Daftar Tautan Artefak Proyek
- **Konfigurasi & Dependensi:** [configs/project.yaml](configs/project.yaml), [requirements.txt](requirements.txt), [run.py](run.py)
- **Audit & Split Data:** [audit.json](outputs/artifacts/data/audit.json), [issues.csv](outputs/artifacts/data/issues.csv), [splits.csv](outputs/artifacts/data/splits.csv), [prepare_summary.json](outputs/artifacts/data/prepare_summary.json), [self_test.json](outputs/artifacts/data/self_test.json)
- **Run & Checkpoint:**
  - Smoke test: [smoke-01/run_meta.json](outputs/artifacts/runs/smoke-01/run_meta.json), [smoke-01/best.pt](outputs/artifacts/runs/smoke-01/best.pt)
  - Baseline (CE): [baseline-01/run_meta.json](outputs/artifacts/runs/baseline-01/run_meta.json), [baseline-01/metrics_per_epoch.csv](outputs/artifacts/runs/baseline-01/metrics_per_epoch.csv), [baseline-01/best.pt](outputs/artifacts/runs/baseline-01/best.pt), [baseline-01/last.pt](outputs/artifacts/runs/baseline-01/last.pt)
  - Variant (CE + Dice): [variant-01/run_meta.json](outputs/artifacts/runs/variant-01/run_meta.json), [variant-01/metrics_per_epoch.csv](outputs/artifacts/runs/variant-01/metrics_per_epoch.csv), [variant-01/best.pt](outputs/artifacts/runs/variant-01/best.pt), [variant-01/last.pt](outputs/artifacts/runs/variant-01/last.pt)
- **Evaluasi & Protokol:** [protocol.json](outputs/artifacts/evaluation/protocol.json), [validation/comparison.json](outputs/artifacts/evaluation/validation/comparison.json), [holdout/comparison.json](outputs/artifacts/evaluation/holdout/comparison.json), [variant/by_species.csv](outputs/artifacts/evaluation/holdout/holdout/variant/by_species.csv), [variant/by_breed.csv](outputs/artifacts/evaluation/holdout/holdout/variant/by_breed.csv)
- **Prediksi & Verifikasi CLI:** [verification.csv](outputs/artifacts/predictions/verification.csv), [Abyssinian_100_mask.png](outputs/artifacts/predictions/sample/Abyssinian_100_mask.png), [Abyssinian_100_overlay.png](outputs/artifacts/predictions/sample/Abyssinian_100_overlay.png)
- **Visualisasi PNG Wajib:**
  - [01_species_and_split_coverage.png](outputs/visualizations/01_species_and_split_coverage.png)
  - [02_mask_area_distribution.png](outputs/visualizations/02_mask_area_distribution.png)
  - [03_training_curves.png](outputs/visualizations/03_training_curves.png)
  - [04_test_metrics_by_species.png](outputs/visualizations/04_test_metrics_by_species.png)
  - [05_segmentation_examples.png](outputs/visualizations/05_segmentation_examples.png) ([examples_metadata.json](outputs/visualizations/examples_metadata.json))
- **Aplikasi Streamlit (Dark Mode) & Screenshot Full-Page:**
  - Sumber aplikasi: [app/Home.py](app/Home.py), [app/shared.py](app/shared.py), [app/views/segmentasi.py](app/views/segmentasi.py), [app/views/evaluasi.py](app/views/evaluasi.py), [app/views/audit_dan_contoh.py](app/views/audit_dan_contoh.py), [app/.streamlit/config.toml](app/.streamlit/config.toml)
  - Halaman 1 — *Segmentasi & Unggah Foto*: [outputs/screenshots/full page/screenshot 01.png](outputs/screenshots/full%20page/screenshot%2001.png)
  - Halaman 2 — *Evaluasi & Perbandingan Model*: [outputs/screenshots/full page/screenshot 02.png](outputs/screenshots/full%20page/screenshot%2002.png)
  - Halaman 3 — *Audit Dataset & Contoh Kasus*: [outputs/screenshots/full page/screenshot 03.png](outputs/screenshots/full%20page/screenshot%2003.png)
