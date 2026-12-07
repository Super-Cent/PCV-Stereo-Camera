"""Pengambilan data dari stereo camera.

Mode 'kalibrasi' : simpan pasangan gambar chessboard (tekan SPASI saat papan terdeteksi).
Mode 'rekam'     : rekam video stereo side-by-side (SPASI = mulai/berhenti rekam).

Contoh:
  python capture.py kalibrasi --cam 0 --lebar 2560 --tinggi 720 --cols 9 --rows 6
  python capture.py rekam     --cam 0 --lebar 2560 --tinggi 720 --out video/rekaman.avi

Jika stereo camera tampil sebagai DUA kamera terpisah: tambahkan --cam-kanan 1
Jika gambar kiri/kanan tertukar: tambahkan --swap
"""
import argparse
import os
import cv2
import numpy as np
from common import split_sbs


def buka(args):
    cap = cv2.VideoCapture(args.cam)
    cap2 = cv2.VideoCapture(args.cam_kanan) if args.cam_kanan is not None else None
    for c in (cap, cap2):
        if c is not None:
            c.set(cv2.CAP_PROP_FRAME_WIDTH, args.lebar)
            c.set(cv2.CAP_PROP_FRAME_HEIGHT, args.tinggi)
    if not cap.isOpened():
        raise IOError("Kamera tidak bisa dibuka.")
    return cap, cap2


def ambil(cap, cap2, swap):
    ok, f = cap.read()
    if not ok:
        return None, None
    if cap2 is not None:
        ok2, f2 = cap2.read()
        if not ok2:
            return None, None
        return (f2, f) if swap else (f, f2)
    return split_sbs(f, swap)


def mode_kalibrasi(args):
    os.makedirs(args.out, exist_ok=True)
    cap, cap2 = buka(args)
    ukuran = (args.cols, args.rows)
    n = len([f for f in os.listdir(args.out) if f.startswith("left_")])
    print("SPASI = simpan pasangan (jika terdeteksi di KEDUA kamera) | Q = selesai")
    print("Target: 20-30 pasangan, papan di berbagai posisi, jarak & kemiringan.")
    frame_no = 0
    while True:
        L, R = ambil(cap, cap2, args.swap)
        if L is None:
            break
        frame_no += 1
        tampil_ok = False
        if frame_no % 3 == 0 or True:
            gl = cv2.cvtColor(L, cv2.COLOR_BGR2GRAY)
            gr = cv2.cvtColor(R, cv2.COLOR_BGR2GRAY)
            fl = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_FAST_CHECK
            okL, cL = cv2.findChessboardCorners(gl, ukuran, fl)
            okR, cR = cv2.findChessboardCorners(gr, ukuran, fl)
            tampil_ok = okL and okR
        vis_l, vis_r = L.copy(), R.copy()
        if okL:
            cv2.drawChessboardCorners(vis_l, ukuran, cL, okL)
        if okR:
            cv2.drawChessboardCorners(vis_r, ukuran, cR, okR)
        vis = np.hstack([vis_l, vis_r])
        warna = (0, 200, 0) if tampil_ok else (0, 0, 255)
        cv2.putText(vis, f"Tersimpan: {n}  Terdeteksi kedua kamera: {tampil_ok}",
                    (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, warna, 2)
        s = min(1.0, 1500 / vis.shape[1])
        cv2.imshow("Kalibrasi (SPASI simpan, Q keluar)", cv2.resize(vis, None, fx=s, fy=s))
        k = cv2.waitKey(1) & 0xFF
        if k == ord("q"):
            break
        if k == ord(" "):
            if tampil_ok:
                cv2.imwrite(os.path.join(args.out, f"left_{n:02d}.png"), L)
                cv2.imwrite(os.path.join(args.out, f"right_{n:02d}.png"), R)
                n += 1
                print(f"Tersimpan pasangan ke-{n}")
            else:
                print("Chessboard belum terdeteksi di kedua kamera.")
    cap.release()
    cv2.destroyAllWindows()


def mode_rekam(args):
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    cap, cap2 = buka(args)
    writer = None
    print("SPASI = mulai/berhenti rekam | Q = keluar")
    while True:
        L, R = ambil(cap, cap2, args.swap)
        if L is None:
            break
        gabung = np.hstack([L, R])
        vis = gabung.copy()
        if writer is not None:
            writer.write(gabung)
            cv2.circle(vis, (40, 40), 15, (0, 0, 255), -1)
        s = min(1.0, 1500 / vis.shape[1])
        cv2.imshow("Rekam (SPASI mulai/stop, Q keluar)", cv2.resize(vis, None, fx=s, fy=s))
        k = cv2.waitKey(1) & 0xFF
        if k == ord("q"):
            break
        if k == ord(" "):
            if writer is None:
                fourcc = cv2.VideoWriter_fourcc(*"MJPG")
                writer = cv2.VideoWriter(args.out, fourcc, args.fps,
                                         (gabung.shape[1], gabung.shape[0]))
                print("Mulai merekam ->", args.out)
            else:
                writer.release()
                writer = None
                print("Rekaman selesai.")
    if writer is not None:
        writer.release()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["kalibrasi", "rekam"])
    ap.add_argument("--cam", type=int, default=0)
    ap.add_argument("--cam-kanan", type=int, default=None)
    ap.add_argument("--lebar", type=int, default=2560, help="lebar total frame stream")
    ap.add_argument("--tinggi", type=int, default=720)
    ap.add_argument("--swap", action="store_true", help="tukar kiri-kanan")
    ap.add_argument("--cols", type=int, default=9, help="jumlah sudut DALAM horizontal")
    ap.add_argument("--rows", type=int, default=6, help="jumlah sudut DALAM vertikal")
    ap.add_argument("--fps", type=float, default=20)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.out is None:
        a.out = "calib_images" if a.mode == "kalibrasi" else "video/rekaman.avi"
    mode_kalibrasi(a) if a.mode == "kalibrasi" else mode_rekam(a)
