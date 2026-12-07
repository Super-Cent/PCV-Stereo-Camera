"""Tampilkan dua kamera (mis. cam 1 dan cam 2) berdampingan dalam satu window.

Contoh:
  python preview_dua_kamera.py                 -> cam 1 (kiri) dan cam 2 (kanan)
  python preview_dua_kamera.py --a 0 --b 1
  python preview_dua_kamera.py --dshow         -> pakai backend DirectShow (Windows)

Tombol: Q = keluar | T = tukar posisi kiri-kanan
"""
import argparse
import cv2
import numpy as np


def buka(idx, w, h, dshow):
    cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW) if dshow else cv2.VideoCapture(idx)
    if cap.isOpened():
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
    return cap


def baca(cap, idx, ukuran):
    ok, f = (cap.read() if cap.isOpened() else (False, None))
    if not ok:
        f = np.zeros((ukuran[1], ukuran[0], 3), np.uint8)
        cv2.putText(f, f"cam {idx}: tidak ada gambar", (20, ukuran[1] // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
    return f


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", type=int, default=1, help="nomor kamera pertama (kiri layar)")
    ap.add_argument("--b", type=int, default=2, help="nomor kamera kedua (kanan layar)")
    ap.add_argument("--lebar", type=int, default=1280, help="lebar tiap kamera")
    ap.add_argument("--tinggi", type=int, default=720)
    ap.add_argument("--dshow", action="store_true", help="backend DirectShow (Windows)")
    a = ap.parse_args()

    ids = [a.a, a.b]
    caps = [buka(i, a.lebar, a.tinggi, a.dshow) for i in ids]
    for i, c in zip(ids, caps):
        if c.isOpened():
            print(f"cam {i}: terbuka, ukuran {int(c.get(cv2.CAP_PROP_FRAME_WIDTH))}x"
                  f"{int(c.get(cv2.CAP_PROP_FRAME_HEIGHT))}")
        else:
            print(f"cam {i}: GAGAL dibuka")

    ukuran = (640, 360)          # ukuran tampilan tiap kamera
    print("Q = keluar | T = tukar kiri-kanan")
    while True:
        tiles = []
        for i, c in zip(ids, caps):
            f = baca(c, i, ukuran)
            asli = f"{f.shape[1]}x{f.shape[0]}"
            f = cv2.resize(f, ukuran)
            cv2.putText(f, f"cam {i}  ({asli})", (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                        0.9, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(f, f"cam {i}  ({asli})", (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                        0.9, (0, 255, 255), 2, cv2.LINE_AA)
            tiles.append(f)
        cv2.imshow("Pratinjau dua kamera (Q keluar, T tukar)", np.hstack(tiles))
        k = cv2.waitKey(1) & 0xFF
        if k == ord("q"):
            break
        if k == ord("t"):
            ids.reverse(); caps.reverse()
    for c in caps:
        c.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
