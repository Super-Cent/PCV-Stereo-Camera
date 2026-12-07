"""Bukti rektifikasi: titik yang sama harus berada di baris (y) yang sama.

Langkah:
 1. Ambil satu frame dari video.
 2. Cocokkan fitur ORB kiri-kanan pada gambar MENTAH (sebelum rektifikasi).
 3. Pilih pasangan yang benar secara geometris (RANSAC matriks fundamental,
    independen dari hasil kalibrasi kita).
 4. Hitung selisih baris |yL - yR| SEBELUM dan SESUDAH rektifikasi, dan gambar garis.

Contoh:
  python rectify_check.py --video video/rekaman.avi --frame 30
"""
import argparse
import os
import cv2
import numpy as np
from common import muat_kalibrasi, baca_pasangan, rektifikasi


def gambar_titik(L, R, pl, pr, jumlah=14, seed=1):
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(pl), min(jumlah, len(pl)), replace=False)
    idx = idx[np.argsort(pl[idx, 1])]
    kanvas = np.hstack([L, R]).copy()
    w = L.shape[1]
    for k, i in enumerate(idx):
        warna = tuple(int(c) for c in cv2.cvtColor(
            np.uint8([[[(k * 37) % 180, 255, 255]]]), cv2.COLOR_HSV2BGR)[0, 0])
        xl, yl = int(pl[i, 0]), int(pl[i, 1])
        xr, yr = int(pr[i, 0]) + w, int(pr[i, 1])
        cv2.line(kanvas, (0, yl), (kanvas.shape[1], yl), warna, 1)
        cv2.circle(kanvas, (xl, yl), 6, warna, 2)
        cv2.circle(kanvas, (xr, yr), 6, warna, 2)
    return kanvas


def statistik(nama, dy):
    print(f"{nama:10s}: rata-rata {dy.mean():6.2f} px | median {np.median(dy):6.2f} px | "
          f"{(dy < 1).mean() * 100:5.1f}% titik selisih < 1 px | "
          f"{(dy < 2).mean() * 100:5.1f}% < 2 px")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kalibrasi", default="hasil/kalibrasi.npz")
    ap.add_argument("--video", required=True)
    ap.add_argument("--frame", type=int, default=30)
    ap.add_argument("--swap", action="store_true")
    ap.add_argument("--out", default="hasil")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    C = muat_kalibrasi(a.kalibrasi)

    L = R = None
    for idx, l, r in baca_pasangan(video=a.video, swap=a.swap):
        if idx >= a.frame:
            L, R = l, r
            break
    assert L is not None, "Frame tidak ditemukan."

    gl = cv2.cvtColor(L, cv2.COLOR_BGR2GRAY)
    gr = cv2.cvtColor(R, cv2.COLOR_BGR2GRAY)
    orb = cv2.ORB_create(4000)
    k1, d1 = orb.detectAndCompute(gl, None)
    k2, d2 = orb.detectAndCompute(gr, None)
    knn = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(d1, d2, k=2)
    bagus = [m[0] for m in knn if len(m) == 2 and m[0].distance < 0.75 * m[1].distance]
    p1 = np.float32([k1[m.queryIdx].pt for m in bagus])
    p2 = np.float32([k2[m.trainIdx].pt for m in bagus])
    _, inl = cv2.findFundamentalMat(p1, p2, cv2.FM_RANSAC, 1.0, 0.99)
    inl = inl.ravel() == 1
    p1, p2 = p1[inl], p2[inl]
    print(f"Pasangan titik yang valid secara geometris: {len(p1)}")
    if len(p1) < 20:
        print("Terlalu sedikit titik; pilih frame lain yang lebih bertekstur.")

    r1 = cv2.undistortPoints(p1.reshape(-1, 1, 2), C["K1"], C["D1"], R=C["R1"], P=C["P1"]).reshape(-1, 2)
    r2 = cv2.undistortPoints(p2.reshape(-1, 1, 2), C["K2"], C["D2"], R=C["R2"], P=C["P2"]).reshape(-1, 2)
    statistik("SEBELUM", np.abs(p1[:, 1] - p2[:, 1]))
    statistik("SESUDAH", np.abs(r1[:, 1] - r2[:, 1]))

    Lr, Rr = rektifikasi(L, R, C)
    cv2.imwrite(os.path.join(a.out, "rektifikasi_sebelum.png"), gambar_titik(L, R, p1, p2))
    cv2.imwrite(os.path.join(a.out, "rektifikasi_sesudah.png"), gambar_titik(Lr, Rr, r1, r2))
    print("Gambar disimpan di", a.out, "(rektifikasi_sebelum.png, rektifikasi_sesudah.png)")


if __name__ == "__main__":
    main()
