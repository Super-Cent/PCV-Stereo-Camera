# Proyek 2 — Pengukuran Subjek dan Objek dengan Stereo Camera

Hanya memakai **OpenCV + NumPy** (`pip install opencv-python numpy`). Input = **video**.

## Struktur

| File | Fungsi |
|---|---|
| `capture.py` | Ambil pasangan gambar chessboard & rekam video stereo |
| `calibrate.py` | Kalibrasi kamera kiri, kanan, stereo, lalu rektifikasi → `hasil/kalibrasi.npz` |
| `rectify_check.py` | Bukti titik yang sama berada di baris yang sama (sebelum vs sesudah) |
| `tune.py` | Atur disparity dan ROI orang/objek secara interaktif |
| `measure.py` | Disparity → jarak → ukur tinggi orang & dimensi objek (cm) |
| `evaluate.py` | Bandingkan dengan ukuran manual (selisih & % error) |
| `common.py` | Fungsi bantu |

## Langkah kerja

### 0. Persiapan fisik
1. Cetak chessboard (mis. 10×7 kotak = **9×6 sudut dalam**), tempel di papan **rata**.
2. Ukur sisi satu kotak dengan penggaris (mis. 2,5 cm). Nilai ini menentukan satuan seluruh hasil (**cm**).
3. Jangan ubah fokus/zoom/resolusi/posisi antar-kamera setelah kalibrasi sampai video selesai direkam.

### 1. Kalibrasi
Setup yang digunakan: dua kamera terpisah, cam 1 di kiri dan cam 2 di kanan, masing-masing 640×480.

```powershell
python capture.py kalibrasi --cam 1 --cam-kanan 2 --lebar 640 --tinggi 480 --cols 9 --rows 6 --out calib_demo_valid
python calibrate.py --dir calib_demo_valid --cols 9 --rows 6 --square 2.5 --out hasil\kalibrasi_demo_valid.npz
```
- `--lebar` dan `--tinggi` adalah ukuran **setiap kamera** saat memakai `--cam` dan `--cam-kanan`. Video gabungan nantinya 1280×480.
- Jangan gunakan `--swap` jika cam 1 memang di kiri dan cam 2 di kanan.
- Ambil **20–30 pasangan**. Variasikan posisi dan kemiringan papan; seluruh pola harus tajam dan terlihat di kedua kamera. Tahan papan diam saat menekan Space.
- `--square 2.5` hanya benar jika sisi satu kotak memang 2,5 cm.
- Target: RMS tiap kamera < ~0,5 px, RMS stereo < ~0,7 px, dan selisih vertikal setelah rektifikasi sekitar ≤1 px. Cocokkan baseline dengan jarak fisik antar-lensa.

### 2. Rekam video
```powershell
python capture.py rekam --cam 1 --cam-kanan 2 --lebar 640 --tinggi 480 --out video\rekaman_demo_sendiri.avi
```
Gunakan resolusi dan susunan kamera yang sama dengan kalibrasi. Jangan pindahkan kamera atau ubah fokus/zoom. Tips rekaman:
- Berdiri **2–3 m** dari kamera, seluruh tubuh (kepala sampai kaki) terlihat; hindari tepi kiri frame (SGBM tidak punya disparity di sana).
- Pakai pakaian/latar **bertekstur** (kaos polos & dinding putih membuat disparity berlubang).
- Pegang objek di depan dada, **sisi terbesar menghadap kamera**, jangan terlalu cepat bergerak, jari menutupi sesedikit mungkin.
- Cahaya cukup & merata. Ukur manual dulu: tinggi badan, ukuran objek (p×l×t), dan jarak orang/objek ke kamera (meteran, dari bidang lensa).

### 3. Bukti rektifikasi
```bash
python rectify_check.py --video video\rekaman_demo_sendiri.avi --kalibrasi hasil\kalibrasi_demo_valid.npz --frame 30
```
Output: `hasil/rektifikasi_sebelum.png`, `hasil/rektifikasi_sesudah.png` (garis horizontal melewati titik yang sama di kiri & kanan) dan statistik selisih baris |y_kiri − y_kanan| sebelum vs sesudah. Setelah rektifikasi harus ≲ 1 px. Juga ada `hasil/preview_rektifikasi_kalibrasi.png` dari `calibrate.py`.

### 4. Pengukuran
Atur disparity dan ROI menggunakan `tune.py`. Tekan `O` untuk ROI orang, `B` untuk ROI objek, `F` untuk mengunci/mengikuti ROI, `G` untuk GrabCut, dan `S` untuk menyimpan pengaturan.

```powershell
python tune.py --video video\rekaman_demo_sendiri.avi --kalibrasi hasil\kalibrasi_demo_valid.npz --pengaturan hasil\pengaturan_demo_sendiri.json
```

Jalankan pengukuran memakai kalibrasi dan pengaturan yang sama:

```powershell
python measure.py --video video\rekaman_demo_sendiri.avi --kalibrasi hasil\kalibrasi_demo_valid.npz --pengaturan hasil\pengaturan_demo_sendiri.json --out hasil\ukur_demo_sendiri
```

| Opsi | Keterangan |
|---|---|
| `--num-disp 128` | Rentang disparity (kelipatan 16). Naikkan jika objek sangat dekat (disparity besar) |
| `--block 5` | Ukuran blok SGBM (ganjil); lebih besar = lebih halus, kurang detail |
| `--tol-objek 12` | Toleransi kedalaman objek (cm). Perkecil jika tangan/badan ikut tersegmentasi |
| `--tol-orang 45` | Toleransi kedalaman orang (cm) |
| `--grabcut` | Haluskan tepi objek |
| `--scale 0.5` | Hitung disparity di setengah resolusi (lebih cepat, kurang akurat) |
| `--zmin/--zmax` | Rentang jarak valid (cm) |

Hasil tersimpan di folder yang diberikan lewat `--out`, termasuk `hasil_pengukuran.mp4`, `pengukuran_per_frame.csv`, dan `ringkasan.csv`. Periksa bahwa CSV berisi pengukuran orang dan objek sebelum evaluasi.

### 5. Evaluasi
```powershell
python evaluate.py --ringkasan hasil\ukur_demo_sendiri\ringkasan.csv --out hasil\ukur_demo_sendiri\evaluasi.csv --gt tinggi_orang=170 objek_sisi_panjang=23.5 objek_sisi_pendek=16.5 jarak_orang=300 jarak_objek=250
```
Ganti nilai `--gt` dengan hasil pengukuran manual Anda.

## Hasil uji yang diperoleh

Uji mandiri pada 640×480 belum menghasilkan kalibrasi yang layak:

| File kalibrasi | RMS kiri | RMS kanan | RMS stereo | Selisih vertikal rata-rata | Baseline |
|---|---:|---:|---:|---:|---:|
| `hasil/kalibrasi_demo_ulang.npz` | 5,039 px | 5,054 px | 11,419 px | 1330,532 px | 271,35 cm |

Nilai tersebut jauh dari target, sehingga file ini **tidak digunakan untuk pengukuran**. Kalibrasi yang dipakai pada uji video berikutnya, `hasil/kalibrasi_teman.npz`, dihitung dari 25 pasangan foto chessboard milik teman. Hasilnya: RMS kiri 0,348 px, kanan 0,266 px, stereo 0,380 px, selisih vertikal rata-rata 0,298 px, dan baseline 10,71 cm. Sumber data kalibrasi ini perlu dicantumkan dan penggunaannya mendapat izin.

Pengukuran berikut memakai `rekaman_640x480_test.avi`, yaitu salinan video lama yang dipotong ke rasio 4:3 lalu diubah ukurannya—bukan rekaman native 640×480. Karena itu hasil di bawah adalah **uji coba, bukan hasil final**. Pengukuran orang tidak muncul di ringkasan.

| Besaran objek | Manual | Program (median) | Std | Sampel valid | Error relatif |
|---|---:|---:|---:|---:|---:|
| Jarak objek | 250 cm | 112,90 cm | 3,44 cm | 33/42 | 54,84% |
| Sisi panjang | 23,5 cm | 17,41 cm | 5,37 cm | 35/42 | 25,91% |
| Sisi pendek | 16,5 cm | 7,71 cm | 4,36 cm | 41/42 | 53,27% |
| Kedalaman objek | — | 17,97 cm | 4,94 cm | 36/42 | — |

Pengaturan tuning uji: `num_disp=128`, `block=5`, `scale=0,59`, GrabCut aktif. Rekaman native `video/rekaman_demo_sendiri.avi` berukuran total 1280×480 (640×480 per kamera) dan dapat dipakai setelah kalibrasi sendiri yang valid jika posisi kamera tidak berubah. Jangan menyimpulkan akurasi final dari video uji yang dipotong/di-resize.

## Cara kerja singkat (untuk laporan)

1. **Kalibrasi tunggal** (`calibrateCamera`): matriks intrinsik `K` & distorsi `D` tiap kamera.
2. **Kalibrasi stereo** (`stereoCalibrate`, `CALIB_FIX_INTRINSIC`): rotasi `R` & translasi `T` kanan terhadap kiri; baseline `B = ‖T‖`.
3. **Rektifikasi** (`stereoRectify` + `initUndistortRectifyMap` + `remap`): garis epipolar menjadi horizontal → pencarian korespondensi cukup 1 baris.
4. **Disparity** `d = xL − xR` dengan `StereoSGBM`.
5. **Jarak**: `Z = f·B / d`. Karena satuan kotak chessboard = cm, `Z`, `X`, `Y` (`reprojectImageTo3D` dengan matriks `Q`) langsung dalam **cm**.
6. **Segmentasi** tanpa deep learning: piksel dalam ROI yang kedalamannya dekat dengan kedalaman median target (orang & objek dipisah karena objek lebih dekat ke kamera), lalu morfologi + komponen terhubung terbesar. Lantai dibuang dengan RANSAC bidang (agar kaki tidak menyambung ke lantai). ROI diperbarui otomatis dari mask frame sebelumnya.
7. **Pengukuran**:
   - Tinggi orang = jarak 3D antara titik tertinggi (kepala) dan titik terendah (kaki) pada mask. Estimasi kedua `tinggi_orang_lantai` = jarak titik kepala ke bidang lantai.
   - Objek: `minAreaRect` pada mask → dua sisi terpanjang/terpendek diukur dalam 3D (`objek_sisi_panjang`, `objek_sisi_pendek`); `objek_kedalaman` = rentang kedalaman (persentil 5–95) permukaan yang terlihat kamera — **hanya sisi yang menghadap kamera**, bukan ketebalan sebenarnya.
   - Hasil akhir = **median** seluruh frame setelah membuang outlier (MAD).

> Petakan sendiri `sisi_panjang / sisi_pendek / kedalaman` ke panjang/lebar/tinggi fisik objek Anda sesuai orientasi saat dipegang (mis. botol berdiri: sisi panjang = tinggi).

## Perkiraan galat (bahas di laporan)

Kesalahan jarak akibat kesalahan disparity `Δd`: **`ΔZ ≈ Z²·Δd / (f·B)`**. Contoh `f=700 px, B=6 cm, Δd=0,5 px`: pada Z=250 cm → ΔZ ≈ 7,4 cm (≈3%); pada Z=150 cm → ≈2,7 cm. Maka makin dekat & makin besar baseline → makin akurat. Sumber galat lain: kalibrasi (sedikit/ kurang variasi pose, papan tidak rata), disparity berlubang di area polos, tepi mask (oklusi), tangan ikut terukur sebagai objek, orang tidak berdiri tegak/kaki tidak terlihat, sepatu terpotong oleh `--lantai-tol`, serta pengukuran manual yang tidak presisi.

## Kerangka laporan
1. Tujuan & dasar teori (model pinhole, epipolar, disparity–kedalaman)
2. Setup (kamera, resolusi, chessboard, objek, jarak rekam)
3. Hasil kalibrasi (K, D, R, T, baseline, RMS) + preview rektifikasi
4. Bukti rektifikasi (gambar sebelum/sesudah + statistik)
5. Disparity & jarak (peta disparity, jarak orang/objek)
6. Hasil pengukuran (screenshot + tabel)
7. Evaluasi (tabel manual vs program, % error) & analisis galat
8. Kesimpulan & saran

## Troubleshooting
- **Chessboard tidak terdeteksi**: cek `--cols/--rows` = jumlah *sudut dalam*, bukan jumlah kotak; kurangi silau.
- **`T[0]` positif / hasil kedalaman terbalik**: kiri-kanan tertukar → `--swap` (di `capture.py`, `calibrate` data ulang, dan `measure.py`).
- **Ukuran gambar berbeda dengan kalibrasi**: rekam ulang dengan resolusi yang sama.
- **Disparity banyak lubang**: tambah cahaya/tekstur, kecilkan `--block` (mis. 3) atau besarkan `--num-disp`.
- **Mask orang ikut lantai/dinding**: perkecil `--tol-orang`; **mask objek ikut tangan**: perkecil `--tol-objek` dan/atau pakai `--grabcut`.
- **Lambat**: `--scale 0.5` dan/atau `--skip 2`.
