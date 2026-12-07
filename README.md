# Proyek 2 — Pengukuran Subjek dan Objek dengan Stereo Camera

Hanya memakai **OpenCV + NumPy** (`pip install opencv-python numpy`). Input = **video**.

## Struktur

| File | Fungsi |
|---|---|
| `capture.py` | Ambil pasangan gambar chessboard & rekam video stereo |
| `calibrate.py` | Kalibrasi kamera kiri, kanan, stereo, lalu rektifikasi → `hasil/kalibrasi.npz` |
| `rectify_check.py` | Bukti titik yang sama berada di baris yang sama (sebelum vs sesudah) |
| `measure.py` | Disparity → jarak → ukur tinggi orang & dimensi objek (cm) |
| `evaluate.py` | Bandingkan dengan ukuran manual (selisih & % error) |
| `common.py` | Fungsi bantu |

## Langkah kerja

### 0. Persiapan fisik
1. Cetak chessboard (mis. 10×7 kotak = **9×6 sudut dalam**), tempel di papan **rata**.
2. Ukur sisi satu kotak dengan penggaris (mis. 2,5 cm). Nilai ini menentukan satuan seluruh hasil (**cm**).
3. Jangan ubah fokus/zoom/resolusi/posisi antar-kamera setelah kalibrasi sampai video selesai direkam.

### 1. Kalibrasi
```bash
python capture.py kalibrasi --cam 0 --lebar 2560 --tinggi 720 --cols 9 --rows 6
python calibrate.py --dir calib_images --cols 9 --rows 6 --square 2.5
```
- `--lebar` adalah lebar **total** stream (kiri+kanan). Stereo kamera 2×1280×720 → 2560×720.
- Jika kamera dikenali sebagai dua perangkat: `--cam 0 --cam-right 1`. Jika kiri/kanan terbalik: `--swap`.
- Ambil **20–30 pasangan**: papan di tengah, tepi, dekat, jauh, miring ke kiri/kanan/atas/bawah. Papan harus terlihat utuh di kedua kamera.
- Target: RMS tiap kamera < ~0,5 px, RMS stereo < ~0,7 px. Pasangan dengan error > 1 px otomatis dibuang (`--max-err`).
- Program menampilkan **baseline (cm)**; cocokkan dengan jarak fisik antar-lensa (sanity check).

### 2. Rekam video
```bash
python capture.py rekam --cam 0 --lebar 2560 --tinggi 720 --out video/rekaman.avi
```
Resolusi **harus sama** dengan saat kalibrasi. Tips rekaman:
- Berdiri **2–3 m** dari kamera, seluruh tubuh (kepala sampai kaki) terlihat; hindari tepi kiri frame (SGBM tidak punya disparity di sana).
- Pakai pakaian/latar **bertekstur** (kaos polos & dinding putih membuat disparity berlubang).
- Pegang objek di depan dada, **sisi terbesar menghadap kamera**, jangan terlalu cepat bergerak, jari menutupi sesedikit mungkin.
- Cahaya cukup & merata. Ukur manual dulu: tinggi badan, ukuran objek (p×l×t), dan jarak orang/objek ke kamera (meteran, dari bidang lensa).

### 3. Bukti rektifikasi
```bash
python rectify_check.py --video video/rekaman.avi --frame 30
```
Output: `hasil/rektifikasi_sebelum.png`, `hasil/rektifikasi_sesudah.png` (garis horizontal melewati titik yang sama di kiri & kanan) dan statistik selisih baris |y_kiri − y_kanan| sebelum vs sesudah. Setelah rektifikasi harus ≲ 1 px. Juga ada `hasil/preview_rektifikasi_kalibrasi.png` dari `calibrate.py`.

### 4. Pengukuran
```bash
python measure.py --video video/rekaman.avi
```
Di frame pertama, **gambar kotak** mengelilingi orang (kepala–kaki), lalu kotak mengelilingi objek. Opsi penting:

| Opsi | Keterangan |
|---|---|
| `--num-disp 128` | Rentang disparity (kelipatan 16). Naikkan jika objek sangat dekat (disparity besar) |
| `--block 5` | Ukuran blok SGBM (ganjil); lebih besar = lebih halus, kurang detail |
| `--tol-objek 12` | Toleransi kedalaman objek (cm). Perkecil jika tangan/badan ikut tersegmentasi |
| `--tol-orang 45` | Toleransi kedalaman orang (cm) |
| `--grabcut` | Haluskan tepi objek |
| `--scale 0.5` | Hitung disparity di setengah resolusi (lebih cepat, kurang akurat) |
| `--zmin/--zmax` | Rentang jarak valid (cm) |

Output di `hasil/`: `hasil_pengukuran.mp4`, `contoh_pengukuran.png`, `contoh_disparity.png`, `contoh_epipolar.png`, `pengukuran_per_frame.csv`, `ringkasan.csv`.

### 5. Evaluasi
```bash
python evaluate.py --gt tinggi_orang=170 jarak_orang=250 jarak_objek=215 \
    objek_sisi_panjang=24 objek_sisi_pendek=7 objek_kedalaman=7
```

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
