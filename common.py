"""Fungsi bantu bersama untuk seluruh program (hanya OpenCV + NumPy)."""
import cv2
import numpy as np


def split_sbs(frame, swap=False):
    """Pisahkan frame side-by-side [kiri | kanan] menjadi dua gambar."""
    w = frame.shape[1] // 2
    kiri, kanan = frame[:, :w], frame[:, w:2 * w]
    if swap:
        kiri, kanan = kanan, kiri
    return kiri.copy(), kanan.copy()


def baca_pasangan(video=None, kiri=None, kanan=None, swap=False, skip=1):
    """Generator (indeks, gambar_kiri, gambar_kanan).

    - video : satu file video side-by-side (kiri|kanan), ATAU
    - kiri & kanan : dua file video terpisah.
    """
    cap = cv2.VideoCapture(video if video else kiri)
    cap2 = None if video else cv2.VideoCapture(kanan)
    if not cap.isOpened() or (cap2 is not None and not cap2.isOpened()):
        raise IOError("Video tidak bisa dibuka. Periksa path-nya.")
    idx = 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if cap2 is not None:
            ok2, f2 = cap2.read()
            if not ok2:
                break
            L, R = (f2, f) if swap else (f, f2)
        else:
            L, R = split_sbs(f, swap)
        if idx % skip == 0:
            yield idx, L, R
        idx += 1
    cap.release()
    if cap2 is not None:
        cap2.release()


def muat_kalibrasi(path):
    d = np.load(path)
    return {k: d[k] for k in d.files}


def rektifikasi(L, R, C):
    """Terapkan peta rektifikasi hasil kalibrasi ke pasangan gambar."""
    w, h = [int(v) for v in C["image_size"]]
    if (L.shape[1], L.shape[0]) != (w, h):
        raise ValueError(
            f"Ukuran gambar {L.shape[1]}x{L.shape[0]} berbeda dengan ukuran "
            f"saat kalibrasi {w}x{h}. Rekam & kalibrasi dengan resolusi sama.")
    Lr = cv2.remap(L, C["mapLx"], C["mapLy"], cv2.INTER_LINEAR)
    Rr = cv2.remap(R, C["mapRx"], C["mapRy"], cv2.INTER_LINEAR)
    return Lr, Rr


def garis_epipolar(L, R, step=40):
    """Gabungkan kiri|kanan lalu gambar garis horizontal tiap `step` piksel."""
    kanvas = np.hstack([L, R])
    if kanvas.ndim == 2:
        kanvas = cv2.cvtColor(kanvas, cv2.COLOR_GRAY2BGR)
    for y in range(step // 2, kanvas.shape[0], step):
        cv2.line(kanvas, (0, y), (kanvas.shape[1], y), (0, 255, 0), 1)
    return kanvas
