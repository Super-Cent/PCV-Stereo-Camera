"""Kalibrasi kamera kiri, kamera kanan, kalibrasi stereo, dan rektifikasi.

Contoh:
  python calibrate.py --dir calib_images --cols 9 --rows 6 --square 2.5

--square = panjang sisi satu kotak chessboard dalam SENTIMETER (ukur dengan penggaris!).
Karena itu seluruh hasil 3D (X, Y, Z, baseline) otomatis bersatuan cm.
"""
import argparse
import glob
import os
import cv2
import numpy as np
from common import garis_epipolar


def kalibrasi_tunggal(objpts, imgpts, size):
    rms, K, D, rv, tv = cv2.calibrateCamera(objpts, imgpts, size, None, None)
    errs = []
    for o, i, r, t in zip(objpts, imgpts, rv, tv):
        p, _ = cv2.projectPoints(o, r, t, K, D)
        d = p.reshape(-1, 2) - i.reshape(-1, 2)
        errs.append(float(np.sqrt(np.mean(np.sum(d ** 2, axis=1)))))
    return rms, K, D, errs


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default="calib_images")
    ap.add_argument("--cols", type=int, default=9)
    ap.add_argument("--rows", type=int, default=6)
    ap.add_argument("--square", type=float, required=True, help="sisi kotak (cm)")
    ap.add_argument("--max-err", type=float, default=1.0,
                    help="buang pasangan dengan reproj. error > nilai ini (piksel)")
    ap.add_argument("--out", default="hasil/kalibrasi.npz")
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)

    pola = (a.cols, a.rows)
    objp = np.zeros((a.rows * a.cols, 3), np.float32)
    objp[:, :2] = np.mgrid[0:a.cols, 0:a.rows].T.reshape(-1, 2) * a.square

    fl = sorted(glob.glob(os.path.join(a.dir, "left_*.png")))
    fr = sorted(glob.glob(os.path.join(a.dir, "right_*.png")))
    assert len(fl) == len(fr) and len(fl) > 0, "Gambar kiri/kanan tidak ditemukan / tidak sama banyak"

    flags = cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE
    krit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.001)
    objpts, ptsL, ptsR, nama = [], [], [], []
    size = None
    for pl, pr in zip(fl, fr):
        gl = cv2.imread(pl, cv2.IMREAD_GRAYSCALE)
        gr = cv2.imread(pr, cv2.IMREAD_GRAYSCALE)
        size = (gl.shape[1], gl.shape[0])
        okL, cL = cv2.findChessboardCorners(gl, pola, flags)
        okR, cR = cv2.findChessboardCorners(gr, pola, flags)
        if okL and okR:
            cL = cv2.cornerSubPix(gl, cL, (11, 11), (-1, -1), krit)
            cR = cv2.cornerSubPix(gr, cR, (11, 11), (-1, -1), krit)
            objpts.append(objp); ptsL.append(cL); ptsR.append(cR); nama.append(os.path.basename(pl))
        else:
            print("Dilewati (chessboard tidak terdeteksi):", os.path.basename(pl))
    print(f"Pasangan valid: {len(objpts)} dari {len(fl)}  | ukuran gambar {size}")
    assert len(objpts) >= 10, "Minimal 10 pasangan valid (ideal 20-30)."

    # ---- kalibrasi tiap kamera, buang pasangan dengan error besar ----
    while True:
        rmsL, K1, D1, eL = kalibrasi_tunggal(objpts, ptsL, size)
        rmsR, K2, D2, eR = kalibrasi_tunggal(objpts, ptsR, size)
        buruk = [i for i in range(len(eL)) if max(eL[i], eR[i]) > a.max_err]
        if not buruk or len(objpts) - len(buruk) < 10:
            break
        for i in sorted(buruk, reverse=True):
            print(f"Dibuang (error L={eL[i]:.2f}px R={eR[i]:.2f}px): {nama[i]}")
            for lst in (objpts, ptsL, ptsR, nama):
                lst.pop(i)
    print(f"\n[Kamera KIRI ] RMS reproyeksi = {rmsL:.4f} px\n{K1}\nD={D1.ravel()}")
    print(f"\n[Kamera KANAN] RMS reproyeksi = {rmsR:.4f} px\n{K2}\nD={D2.ravel()}")

    # ---- kalibrasi stereo (intrinsik dikunci, cari R, T) ----
    krit_s = (cv2.TERM_CRITERIA_MAX_ITER + cv2.TERM_CRITERIA_EPS, 200, 1e-6)
    rms_s, _, _, _, _, R, T, E, F = cv2.stereoCalibrate(
        objpts, ptsL, ptsR, K1, D1, K2, D2, size,
        criteria=krit_s, flags=cv2.CALIB_FIX_INTRINSIC)
    baseline = float(np.linalg.norm(T))
    print(f"\n[STEREO] RMS = {rms_s:.4f} px")
    print("R =\n", R, "\nT (cm) =", T.ravel(), f"\nBaseline = {baseline:.2f} cm")
    if T[0, 0] > 0:
        print("PERINGATAN: T[0] positif -> kemungkinan kiri/kanan tertukar. Ulangi dengan --swap.")
    if abs(T[1, 0]) > 0.1 * baseline or abs(T[2, 0]) > 0.1 * baseline:
        print("PERINGATAN: T tidak dominan horizontal. Cek posisi kamera / kualitas data kalibrasi.")

    # ---- rektifikasi ----
    R1, R2, P1, P2, Q, roi1, roi2 = cv2.stereoRectify(
        K1, D1, K2, D2, size, R, T, flags=cv2.CALIB_ZERO_DISPARITY, alpha=0)
    mapLx, mapLy = cv2.initUndistortRectifyMap(K1, D1, R1, P1, size, cv2.CV_32FC1)
    mapRx, mapRy = cv2.initUndistortRectifyMap(K2, D2, R2, P2, size, cv2.CV_32FC1)
    print(f"\nFokus terrektifikasi f = {P1[0, 0]:.1f} px, f*B = {P1[0, 0] * baseline:.1f} px.cm")

    # ---- bukti: selisih baris (y) titik sudut chessboard setelah rektifikasi ----
    dy = []
    for cl, cr in zip(ptsL, ptsR):
        ul = cv2.undistortPoints(cl, K1, D1, R=R1, P=P1).reshape(-1, 2)
        ur = cv2.undistortPoints(cr, K2, D2, R=R2, P=P2).reshape(-1, 2)
        dy.append(np.abs(ul[:, 1] - ur[:, 1]))
    dy = np.concatenate(dy)
    print(f"Selisih baris titik sudut chessboard setelah rektifikasi: "
          f"rata-rata {dy.mean():.3f} px, maks {dy.max():.3f} px")

    np.savez(a.out, K1=K1, D1=D1, K2=K2, D2=D2, R=R, T=T, E=E, F=F, R1=R1, R2=R2,
             P1=P1, P2=P2, Q=Q, mapLx=mapLx, mapLy=mapLy, mapRx=mapRx, mapRy=mapRy,
             image_size=np.array(size), baseline=baseline,
             rms_kiri=rmsL, rms_kanan=rmsR, rms_stereo=rms_s, dy_rata2=float(dy.mean()))
    print("Kalibrasi disimpan ke", a.out)

    # pratinjau rektifikasi pada gambar kalibrasi pertama
    L0 = cv2.imread(fl[0]); R0 = cv2.imread(fr[0])
    Lr = cv2.remap(L0, mapLx, mapLy, cv2.INTER_LINEAR)
    Rr = cv2.remap(R0, mapRx, mapRy, cv2.INTER_LINEAR)
    cv2.imwrite(os.path.join(os.path.dirname(a.out) or ".", "preview_rektifikasi_kalibrasi.png"),
                garis_epipolar(Lr, Rr))


if __name__ == "__main__":
    main()
