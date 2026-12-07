"""Tuning interaktif: atur disparity dengan SLIDER dan tetapkan kotak (ROI) orang & objek.

Hasilnya disimpan ke hasil/pengaturan.json, lalu dipakai oleh measure.py:
    python measure.py --video video/rekaman.avi --pengaturan hasil/pengaturan.json

Cara pakai:
    python tune.py --video video/rekaman.avi

Tombol keyboard (klik jendela dulu):
    O = gambar kotak ORANG      B = gambar kotak OBJEK
    F = ROI tetap ON/OFF        G = GrabCut ON/OFF
    S = simpan pengaturan       Q / ESC = keluar
Slider "Frame" untuk memilih frame mana yang dilihat.
"""
import argparse
import json
import os
import cv2
import numpy as np
from common import muat_kalibrasi, rektifikasi, split_sbs
from measure import (buat_matcher, hitung_disparity, cari_lantai, segmentasi,
                     perhalus_grabcut, ukur_orang, ukur_objek, warna_disparity,
                     tint, teks, klip_roi)

WIN = "Tuning disparity"
DEFAULT = dict(num_disp=128, block=5, uniq=10, speckle_win=100, speckle_range=2,
               disp12=1, prefilter=63, scale=1.0, zmin=40, zmax=600,
               tol_orang=45, tol_objek=12, lantai_tol=4)


class Sumber:
    """Baca pasangan frame pada indeks tertentu (bisa loncat-loncat)."""

    def __init__(self, video, kiri, kanan, swap):
        self.swap = swap
        self.cap = cv2.VideoCapture(video if video else kiri)
        self.cap2 = None if video else cv2.VideoCapture(kanan)
        if not self.cap.isOpened() or (self.cap2 is not None and not self.cap2.isOpened()):
            raise IOError("Video tidak bisa dibuka.")
        self.n = max(1, int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT)))

    def ambil(self, i):
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, f = self.cap.read()
        if not ok:
            return None
        if self.cap2 is None:
            return split_sbs(f, self.swap)
        self.cap2.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok2, f2 = self.cap2.read()
        if not ok2:
            return None
        return (f2, f) if self.swap else (f, f2)


# ---------------------------------------------------------------------------
def proses(Lr, Rr, C, p, roi_o, roi_b, grabcut, cache, frame):
    """Hitung disparity (di-cache) + segmentasi + ukur. Return (gambar, teks_info)."""
    P, Q = C["P1"], C["Q"]
    H, W = Lr.shape[:2]
    kunci = (frame, p["num_disp"], p["block"], p["uniq"], p["speckle_win"],
             p["speckle_range"], p["disp12"], p["prefilter"], p["scale"])
    if cache.get("k") != kunci:
        gl = cv2.cvtColor(Lr, cv2.COLOR_BGR2GRAY)
        gr = cv2.cvtColor(Rr, cv2.COLOR_BGR2GRAY)
        m = buat_matcher(p["num_disp"], p["block"], p["scale"], p["uniq"],
                         p["speckle_win"], p["speckle_range"], p["disp12"], p["prefilter"])
        disp = hitung_disparity(m, gl, gr, p["scale"])
        cache.update(k=kunci, disp=disp, P3=cv2.reprojectImageTo3D(disp, Q),
                     nd=m.getNumDisparities() / p["scale"])
    disp, P3 = cache["disp"], cache["P3"]
    Z = P3[..., 2]
    valid = (disp > 0.5) & np.isfinite(Z) & (Z > p["zmin"]) & (Z < p["zmax"])

    rng = np.random.default_rng(0)
    lantai = cari_lantai(P3, valid, rng) if p["lantai_tol"] > 0 else None
    valid_p = valid.copy()
    if lantai is not None:
        s_map = np.tensordot(P3, lantai[0].astype(np.float32), axes=([2], [0])) - lantai[1]
        valid_p &= s_map > p["lantai_tol"]

    m_obj = m_org = ho = hb = None
    if roi_b is not None:
        m_obj = segmentasi(Z, valid, roi_b, p["tol_objek"], 150, 7)
        if m_obj is not None and grabcut:
            m_obj = perhalus_grabcut(Lr, m_obj, roi_b)
        if m_obj is not None:
            valid_p &= ~(cv2.dilate(m_obj.astype(np.uint8), np.ones((25, 25), np.uint8)) > 0)
    if roi_o is not None:
        m_org = segmentasi(Z, valid_p, roi_o, p["tol_orang"], 2000, 15)
    if m_org is not None:
        ho = ukur_orang(m_org, valid, Z, P, lantai)
    if m_obj is not None:
        hb = ukur_objek(m_obj, valid, Z, P)

    vis = Lr.copy()
    tint(vis, m_org, (0, 200, 0))
    tint(vis, m_obj, (0, 140, 255))
    for roi, warna, nama in ((roi_o, (255, 255, 0), "ORANG"), (roi_b, (255, 0, 255), "OBJEK")):
        if roi is not None:
            x, y, w, h = klip_roi(roi, W, H)
            cv2.rectangle(vis, (x, y), (x + w, y + h), warna, 2)
            vf = valid[y:y + h, x:x + w].mean() * 100
            teks(vis, f"{nama}: disparity valid {vf:.0f}%", (x, max(20, y - 8)), warna, 0.6)
    baris = []
    if ho:
        cv2.line(vis, ho["titik_atas"], ho["titik_bawah"], (0, 0, 255), 2)
        baris.append(f"Orang: tinggi {ho['tinggi_orang']:.1f} cm | jarak {ho['jarak_orang']:.0f} cm")
    elif roi_o is not None:
        baris.append("Orang: TIDAK terdeteksi (naikkan TolOrang / cek disparity)")
    if hb:
        cv2.polylines(vis, [hb["box"]], True, (0, 140, 255), 2)
        baris.append(f"Objek: {hb['objek_sisi_panjang']:.1f} x {hb['objek_sisi_pendek']:.1f} x "
                     f"{hb['objek_kedalaman']:.1f} cm | jarak {hb['jarak_objek']:.0f} cm")
    elif roi_b is not None:
        baris.append("Objek: TIDAK terdeteksi (naikkan TolObjek / cek disparity)")
    baris.append(f"Lantai: {'terdeteksi' if lantai is not None else 'tidak ditemukan'} | "
                 f"valid total {valid.mean() * 100:.0f}%")
    for i, b in enumerate(baris):
        teks(vis, b, (10, 28 + 28 * i), (255, 255, 255), 0.7)

    dvis = warna_disparity(disp, valid, cache["nd"])
    return np.hstack([vis, dvis])


# ---------------------------------------------------------------------------
def buat_slider(p, n_frame):
    nop = lambda v: None
    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    spec = [("Frame", 0, n_frame - 1),
            ("NumDisp x16", p["num_disp"] // 16, 24),
            ("Block", (p["block"] - 3) // 2, 8),
            ("Uniq", p["uniq"], 30),
            ("SpeckleWin", p["speckle_win"], 300),
            ("SpeckleRange", p["speckle_range"], 8),
            ("Disp12", p["disp12"], 10),
            ("PreFilter", p["prefilter"], 63),
            ("Skala %", int(p["scale"] * 100), 100),
            ("Zmin cm", int(p["zmin"]), 300),
            ("Zmax cm", int(p["zmax"]), 1000),
            ("TolOrang", int(p["tol_orang"]), 150),
            ("TolObjek", int(p["tol_objek"]), 60),
            ("LantaiTol", int(p["lantai_tol"]), 15)]
    for nama, awal, mx in spec:
        cv2.createTrackbar(nama, WIN, int(min(max(awal, 0), mx)), max(1, mx), nop)


def baca_slider():
    g = lambda n: cv2.getTrackbarPos(n, WIN)
    zmin = g("Zmin cm")
    return dict(num_disp=max(1, g("NumDisp x16")) * 16, block=2 * g("Block") + 3,
                uniq=g("Uniq"), speckle_win=g("SpeckleWin"), speckle_range=g("SpeckleRange"),
                disp12=g("Disp12"), prefilter=max(1, g("PreFilter")),
                scale=max(30, g("Skala %")) / 100.0, zmin=zmin,
                zmax=max(g("Zmax cm"), zmin + 20), tol_orang=max(5, g("TolOrang")),
                tol_objek=max(2, g("TolObjek")), lantai_tol=g("LantaiTol"))


def pilih_roi(img, judul):
    s = min(1.0, 1400 / img.shape[1], 800 / img.shape[0])
    tampil = cv2.resize(img, None, fx=s, fy=s) if s < 1 else img.copy()
    teks(tampil, judul + "  (ENTER = OK, C = batal)", (10, 28), (0, 255, 255), 0.7)
    r = cv2.selectROI("Pilih ROI", tampil, False)
    cv2.destroyWindow("Pilih ROI")
    if r[2] == 0 or r[3] == 0:
        return None
    return tuple(int(v / s) for v in r)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kalibrasi", default="hasil/kalibrasi.npz")
    ap.add_argument("--video")
    ap.add_argument("--kiri"); ap.add_argument("--kanan")
    ap.add_argument("--swap", action="store_true")
    ap.add_argument("--pengaturan", default="hasil/pengaturan.json",
                    help="file JSON untuk dimuat (jika ada) dan disimpan")
    a = ap.parse_args()
    assert a.video or (a.kiri and a.kanan), "Beri --video ATAU --kiri dan --kanan"

    C = muat_kalibrasi(a.kalibrasi)
    sumber = Sumber(a.video, a.kiri, a.kanan, a.swap)

    p = dict(DEFAULT)
    roi_o = roi_b = None
    grabcut = roi_tetap = False
    if os.path.exists(a.pengaturan):
        with open(a.pengaturan, encoding="utf-8") as f:
            cfg = json.load(f)
        p.update({k: cfg[k] for k in DEFAULT if k in cfg})
        roi_o = tuple(cfg["roi_orang"]) if cfg.get("roi_orang") else None
        roi_b = tuple(cfg["roi_objek"]) if cfg.get("roi_objek") else None
        grabcut, roi_tetap = bool(cfg.get("grabcut")), bool(cfg.get("roi_tetap"))
        print("Pengaturan lama dimuat dari", a.pengaturan)

    buat_slider(p, sumber.n)
    cache, pasangan, frame_lama = {}, None, -1
    terakhir, gambar = None, None
    print(__doc__)

    while True:
        fr = min(cv2.getTrackbarPos("Frame", WIN), sumber.n - 1)
        if fr != frame_lama:
            hasil = sumber.ambil(fr)
            if hasil is None:
                print("Frame", fr, "tidak bisa dibaca")
                cv2.setTrackbarPos("Frame", WIN, max(0, frame_lama))
                fr = frame_lama if frame_lama >= 0 else 0
                if frame_lama < 0:
                    break
            else:
                pasangan = rektifikasi(hasil[0], hasil[1], C)
                frame_lama = fr
        p = baca_slider()
        sig = (fr, tuple(sorted(p.items())), roi_o, roi_b, grabcut)
        if sig != terakhir:
            try:
                gambar = proses(pasangan[0], pasangan[1], C, p, roi_o, roi_b, grabcut, cache, fr)
            except cv2.error as e:
                gambar = np.zeros((360, 1280, 3), np.uint8)
                teks(gambar, "Parameter tidak valid: " + str(e)[:80], (10, 40), (0, 0, 255))
            status = (f"[O]rang [B]jek | ROI tetap: {'ON' if roi_tetap else 'OFF'} [F] | "
                      f"GrabCut: {'ON' if grabcut else 'OFF'} [G] | [S]impan | [Q]uit")
            teks(gambar, status, (10, gambar.shape[0] - 12), (0, 255, 255), 0.6)
            terakhir = sig
        s = min(1.0, 1500 / gambar.shape[1])
        cv2.imshow(WIN, cv2.resize(gambar, None, fx=s, fy=s) if s < 1 else gambar)
        k = cv2.waitKey(30) & 0xFF
        if k in (ord("q"), 27):
            break
        elif k == ord("o"):
            r = pilih_roi(pasangan[0], "Gambar kotak ORANG (kepala sampai kaki)")
            roi_o = r or roi_o
        elif k == ord("b"):
            r = pilih_roi(pasangan[0], "Gambar kotak OBJEK")
            roi_b = r or roi_b
        elif k == ord("f"):
            roi_tetap = not roi_tetap
            terakhir = None
        elif k == ord("g"):
            grabcut = not grabcut
        elif k == ord("s"):
            cfg = dict(p)
            cfg.update(grabcut=grabcut, roi_tetap=roi_tetap,
                       roi_orang=list(roi_o) if roi_o else None,
                       roi_objek=list(roi_b) if roi_b else None)
            os.makedirs(os.path.dirname(a.pengaturan) or ".", exist_ok=True)
            with open(a.pengaturan, "w", encoding="utf-8") as f:
                json.dump(cfg, f, indent=2)
            print("Tersimpan ->", a.pengaturan)
            print("Jalankan: python measure.py --video <video> --pengaturan", a.pengaturan)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
