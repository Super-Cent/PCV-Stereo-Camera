"""Pengukuran tinggi orang dan ukuran objek yang dipegang dari video stereo.

Alur per frame:
  rektifikasi -> disparity (StereoSGBM) -> peta 3D (cm) -> segmentasi berbasis
  kedalaman (orang & objek) -> pengukuran dalam cm -> rekap statistik.

Contoh:
  python measure.py --video video/rekaman.avi
  python measure.py --video video/rekaman.avi --grabcut --tol-objek 10 --num-disp 160

Pada frame pertama Anda diminta menggambar kotak (ROI):
  1) kotak sekeliling ORANG (kepala sampai kaki), 2) kotak sekeliling OBJEK.
  (ENTER/SPASI = konfirmasi). Tanpa layar: pakai --no-display --roi-orang x,y,w,h --roi-objek x,y,w,h
"""
import argparse
import csv
import json
import os
import cv2
import numpy as np
from common import muat_kalibrasi, baca_pasangan, rektifikasi, garis_epipolar


# --------------------------------------------------------------------------
# Disparity & 3D
# --------------------------------------------------------------------------
def buat_matcher(num_disp, block, scale, uniq=10, speckle_win=100, speckle_range=2,
                 disp12=1, prefilter=63):
    nd = max(16, int(np.ceil(num_disp * scale / 16.0)) * 16)
    block = max(1, block | 1)
    return cv2.StereoSGBM_create(
        minDisparity=0, numDisparities=nd, blockSize=block,
        P1=8 * block * block, P2=32 * block * block,
        disp12MaxDiff=disp12, uniquenessRatio=uniq, speckleWindowSize=speckle_win,
        speckleRange=speckle_range, preFilterCap=prefilter,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)


def hitung_disparity(matcher, gl, gr, scale):
    h, w = gl.shape
    if scale != 1.0:
        gl = cv2.resize(gl, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        gr = cv2.resize(gr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    d = matcher.compute(gl, gr).astype(np.float32) / 16.0   # SGBM: fixed-point x16
    if scale != 1.0:
        d = cv2.resize(d, (w, h), interpolation=cv2.INTER_NEAREST) / scale
    return d


def cari_lantai(P3, valid, rng, iters=300, tol=3.0):
    """RANSAC bidang lantai dari separuh bawah gambar. Return (normal_atas, d) atau None.
    Jarak bertanda titik p ke lantai: s = n.p - d  (positif = di atas lantai)."""
    sub = valid.copy()
    sub[: valid.shape[0] // 2] = False
    pts = P3[sub].astype(np.float64)
    if len(pts) < 500:
        return None
    if len(pts) > 5000:
        pts = pts[rng.choice(len(pts), 5000, replace=False)]
    terbaik, jml = None, 0
    for _ in range(iters):
        p0, p1, p2 = pts[rng.choice(len(pts), 3, replace=False)]
        n = np.cross(p1 - p0, p2 - p0)
        nn = np.linalg.norm(n)
        if nn < 1e-6:
            continue
        n /= nn
        if abs(n[1]) < 0.8:          # lantai: normal kira-kira sejajar sumbu Y kamera
            continue
        c = int((np.abs(pts @ n - n @ p0) < tol).sum())
        if c > jml:
            jml, terbaik = c, (n, n @ p0)
    if terbaik is None or jml < 0.15 * len(pts):
        return None
    n, d = terbaik
    inl = pts[np.abs(pts @ n - d) < tol]
    c = inl.mean(0)
    n = np.linalg.svd(inl - c)[2][2]
    if n[1] > 0:                     # Y kamera menunjuk ke bawah -> normal "atas" harus Y negatif
        n = -n
    return n, float(n @ c)


# --------------------------------------------------------------------------
# Segmentasi berbasis kedalaman
# --------------------------------------------------------------------------
def klip_roi(roi, W, H):
    x, y, w, h = [int(v) for v in roi]
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(W, x + w), min(H, y + h)
    return x0, y0, max(1, x1 - x0), max(1, y1 - y0)


def komponen_terbesar(m):
    n, lab, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    if n <= 1:
        return np.zeros_like(m, bool)
    return lab == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))


def isi_lubang(m):
    cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = np.zeros(m.shape, np.uint8)
    cv2.drawContours(out, cs, -1, 1, thickness=cv2.FILLED)
    return out.astype(bool)


def segmentasi(Z, valid, roi, tol, min_area, kernel_close):
    """Piksel di dalam ROI yang kedalamannya dekat dengan kedalaman median bagian tengah ROI."""
    H, W = valid.shape
    x, y, w, h = klip_roi(roi, W, H)
    cx0, cx1 = x + w // 4, x + w - w // 4
    cy0, cy1 = y + h // 4, y + h - h // 4
    zc = Z[cy0:cy1, cx0:cx1][valid[cy0:cy1, cx0:cx1]]
    if zc.size < 30:
        return None
    z_ref = float(np.median(zc))
    m = np.zeros((H, W), bool)
    m[y:y + h, x:x + w] = valid[y:y + h, x:x + w] & (np.abs(Z[y:y + h, x:x + w] - z_ref) < tol)
    m8 = m.astype(np.uint8) * 255
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_close, kernel_close))
    m8 = cv2.morphologyEx(m8, cv2.MORPH_CLOSE, k)
    m8 = cv2.morphologyEx(m8, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    m = isi_lubang(komponen_terbesar(m8 > 0))
    return m if m.sum() >= min_area else None


def perhalus_grabcut(img, mask, roi):
    """Haluskan tepi objek dengan GrabCut (inisialisasi dari mask kedalaman)."""
    H, W = mask.shape
    x, y, w, h = klip_roi(roi, W, H)
    ms = mask[y:y + h, x:x + w]
    er = cv2.erode(ms.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    if ms.sum() < 100 or er.sum() < 20:
        return mask
    gc = np.full(ms.shape, cv2.GC_PR_BGD, np.uint8)
    gc[ms] = cv2.GC_PR_FGD
    gc[er] = cv2.GC_FGD
    try:
        cv2.grabCut(img[y:y + h, x:x + w], gc, None, np.zeros((1, 65)), np.zeros((1, 65)),
                    3, cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        return mask
    hasil = (gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD)
    batas = cv2.dilate(ms.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
    out = np.zeros_like(mask)
    out[y:y + h, x:x + w] = hasil & batas
    out = komponen_terbesar(out)
    return out if out.sum() > 0.3 * mask.sum() else mask


def roi_dari_mask(mask, margin, W, H):
    ys, xs = np.nonzero(mask)
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    mx, my = int((x1 - x0) * margin), int((y1 - y0) * margin)
    return klip_roi((x0 - mx, y0 - my, x1 - x0 + 2 * mx, y1 - y0 + 2 * my), W, H)


# --------------------------------------------------------------------------
# Pengukuran (semua dalam cm karena satuan kotak chessboard = cm)
# --------------------------------------------------------------------------
def z_lokal(mask, valid, Z, u, v, r):
    """Kedalaman median piksel valid di sekitar (u,v); jendela diperbesar bila perlu."""
    H, W = mask.shape
    u, v = int(round(u)), int(round(v))
    for k in (1, 2, 4):
        rr = int(r * k)
        x0, x1, y0, y1 = max(0, u - rr), min(W, u + rr + 1), max(0, v - rr), min(H, v + rr + 1)
        sel = mask[y0:y1, x0:x1] & valid[y0:y1, x0:x1]
        if sel.sum() >= 8:
            return float(np.median(Z[y0:y1, x0:x1][sel]))
    sel = mask & valid
    return float(np.median(Z[sel])) if sel.any() else None


def titik3d(u, v, z, P):
    """Proyeksi balik piksel (u,v) pada kedalaman z ke koordinat kamera (cm)."""
    return np.array([(u - P[0, 2]) * z / P[0, 0], (v - P[1, 2]) * z / P[1, 1], z])


def ukur_orang(mask, valid, Z, P, lantai):
    ys, xs = np.nonzero(mask)
    y_atas, y_bawah = int(ys.min()), int(ys.max())
    h_px = y_bawah - y_atas
    if h_px < 50:
        return None
    u_atas = xs[ys <= y_atas + 2].mean()
    u_bawah = xs[ys >= y_bawah - 2].mean()
    r = max(6, int(0.04 * h_px))
    z_a = z_lokal(mask, valid, Z, u_atas, y_atas + r // 2, r)
    z_b = z_lokal(mask, valid, Z, u_bawah, y_bawah - r // 2, r)
    if z_a is None or z_b is None:
        return None
    A = titik3d(u_atas, y_atas, z_a, P)
    B = titik3d(u_bawah, y_bawah, z_b, P)
    out = {"jarak_orang": float(np.median(Z[mask & valid])),
           "tinggi_orang": float(np.linalg.norm(A - B)),
           "titik_atas": (int(u_atas), y_atas), "titik_bawah": (int(u_bawah), y_bawah)}
    if lantai is not None:   # estimasi kedua: jarak kepala ke bidang lantai
        out["tinggi_orang_lantai"] = float(lantai[0] @ A - lantai[1])
    return out


def ukur_objek(mask, valid, Z, P):
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(cs, key=cv2.contourArea)
    rect = cv2.minAreaRect(c)
    box = cv2.boxPoints(rect)                      # 4 sudut berurutan
    r = max(5, int(0.12 * min(rect[1])))
    sisi = []
    for i in range(2):
        # panjang sisi (i+1)->(i+2) = jarak antara titik tengah sisi yang berhadapan
        a = (box[i] + box[(i + 1) % 4]) / 2
        b = (box[(i + 2) % 4] + box[(i + 3) % 4]) / 2
        za = z_lokal(mask, valid, Z, a[0], a[1], r)
        zb = z_lokal(mask, valid, Z, b[0], b[1], r)
        if za is None or zb is None:
            return None
        sisi.append(float(np.linalg.norm(titik3d(a[0], a[1], za, P) - titik3d(b[0], b[1], zb, P))))
    zs = Z[mask & valid]
    if zs.size < 30:
        return None
    return {"jarak_objek": float(np.median(zs)),
            "objek_sisi_panjang": max(sisi), "objek_sisi_pendek": min(sisi),
            "objek_kedalaman": float(np.percentile(zs, 95) - np.percentile(zs, 5)),
            "box": box.astype(int)}


def ringkas(vals):
    a = np.array([v for v in vals if v is not None], float)
    if a.size == 0:
        return None
    med = np.median(a)
    mad = max(np.median(np.abs(a - med)) * 1.4826, 0.5)
    b = a[np.abs(a - med) <= 3 * mad]
    return {"median": float(np.median(b)), "rata2": float(b.mean()), "std": float(b.std()),
            "n": int(b.size), "n_total": int(a.size)}


# --------------------------------------------------------------------------
# Tampilan
# --------------------------------------------------------------------------
def warna_disparity(d, valid, nd):
    v = np.clip(d / max(nd, 1) * 255, 0, 255).astype(np.uint8)
    cm = cv2.applyColorMap(v, cv2.COLORMAP_JET)
    cm[~valid] = 0
    return cm


def tint(img, mask, bgr, a=0.45):
    if mask is None:
        return
    img[mask] = (img[mask] * (1 - a) + np.array(bgr) * a).astype(np.uint8)


def teks(img, s, org, warna=(255, 255, 255), skala=0.7):
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, skala, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, skala, warna, 1, cv2.LINE_AA)


def parse_roi(s):
    return tuple(int(v) for v in s.split(","))


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kalibrasi", default="hasil/kalibrasi.npz")
    ap.add_argument("--video")
    ap.add_argument("--kiri"); ap.add_argument("--kanan")
    ap.add_argument("--swap", action="store_true")
    ap.add_argument("--out", default="hasil")
    ap.add_argument("--num-disp", type=int, default=128, help="rentang disparity (kelipatan 16)")
    ap.add_argument("--block", type=int, default=5, help="ukuran blok SGBM (ganjil)")
    ap.add_argument("--scale", type=float, default=1.0, help="skala perhitungan disparity (<1 = lebih cepat)")
    ap.add_argument("--uniq", type=int, default=10, help="uniquenessRatio SGBM")
    ap.add_argument("--speckle-win", type=int, default=100)
    ap.add_argument("--speckle-range", type=int, default=2)
    ap.add_argument("--disp12", type=int, default=1)
    ap.add_argument("--prefilter", type=int, default=63)
    ap.add_argument("--pengaturan", help="file JSON dari tune.py (parameter + ROI)")
    ap.add_argument("--roi-tetap", action="store_true",
                    help="kotak ROI tetap (tidak mengikuti mask tiap frame)")
    ap.add_argument("--zmin", type=float, default=40, help="jarak valid minimum (cm)")
    ap.add_argument("--zmax", type=float, default=600, help="jarak valid maksimum (cm)")
    ap.add_argument("--tol-orang", type=float, default=45, help="toleransi kedalaman orang (cm)")
    ap.add_argument("--tol-objek", type=float, default=12, help="toleransi kedalaman objek (cm)")
    ap.add_argument("--lantai-tol", type=float, default=4, help="titik < nilai ini di atas lantai dibuang (cm)")
    ap.add_argument("--grabcut", action="store_true", help="haluskan tepi objek dengan GrabCut")
    ap.add_argument("--skip", type=int, default=1, help="proses tiap n frame")
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--roi-orang"); ap.add_argument("--roi-objek")
    ap.add_argument("--no-display", action="store_true")
    a = ap.parse_args()
    assert a.video or (a.kiri and a.kanan), "Beri --video ATAU --kiri dan --kanan"
    os.makedirs(a.out, exist_ok=True)

    C = muat_kalibrasi(a.kalibrasi)
    P, Q = C["P1"], C["Q"]
    roi_o = parse_roi(a.roi_orang) if a.roi_orang else None
    roi_b = parse_roi(a.roi_objek) if a.roi_objek else None
    if a.pengaturan:
        with open(a.pengaturan, encoding="utf-8") as f:
            cfg = json.load(f)
        for k, v in cfg.items():
            if k not in ("roi_orang", "roi_objek") and hasattr(a, k):
                setattr(a, k, v)
        if roi_o is None and cfg.get("roi_orang"):
            roi_o = tuple(cfg["roi_orang"])
        if roi_b is None and cfg.get("roi_objek"):
            roi_b = tuple(cfg["roi_objek"])
        print("Pengaturan dimuat dari", a.pengaturan)

    matcher = buat_matcher(a.num_disp, a.block, a.scale, a.uniq, a.speckle_win,
                           a.speckle_range, a.disp12, a.prefilter)
    rng = np.random.default_rng(0)
    baris, writer = [], None
    contoh_disimpan, paused = False, False

    for idx, L, R in baca_pasangan(a.video, a.kiri, a.kanan, a.swap, a.skip):
        if a.max_frames and len(baris) >= a.max_frames:
            break
        Lr, Rr = rektifikasi(L, R, C)
        H, W = Lr.shape[:2]
        gl = cv2.cvtColor(Lr, cv2.COLOR_BGR2GRAY)
        gr = cv2.cvtColor(Rr, cv2.COLOR_BGR2GRAY)

        # --- ROI awal ---
        if roi_o is None or roi_b is None:
            assert not a.no_display, "Dengan --no-display wajib beri --roi-orang dan --roi-objek"
            roi_o = cv2.selectROI("Pilih ORANG (kepala sampai kaki)", Lr, False)
            cv2.destroyAllWindows()
            roi_b = cv2.selectROI("Pilih OBJEK yang dipegang", Lr, False)
            cv2.destroyAllWindows()

        # --- disparity -> 3D (cm) ---
        disp = hitung_disparity(matcher, gl, gr, a.scale)
        P3 = cv2.reprojectImageTo3D(disp, Q)
        Z = P3[..., 2]
        valid = (disp > 0.5) & np.isfinite(Z) & (Z > a.zmin) & (Z < a.zmax)

        lantai = cari_lantai(P3, valid, rng)
        valid_p = valid.copy()
        if lantai is not None:
            s_map = np.tensordot(P3, lantai[0].astype(np.float32), axes=([2], [0])) - lantai[1]
            valid_p &= s_map > a.lantai_tol

        # --- objek dulu (agar bisa dikeluarkan dari mask orang) ---
        m_obj = segmentasi(Z, valid, roi_b, a.tol_objek, 150, 7)
        if m_obj is not None and a.grabcut:
            m_obj = perhalus_grabcut(Lr, m_obj, roi_b)
        if m_obj is not None:
            valid_p &= ~(cv2.dilate(m_obj.astype(np.uint8), np.ones((25, 25), np.uint8)) > 0)
            if not a.roi_tetap:
                roi_b = roi_dari_mask(m_obj, 0.25, W, H)
        m_org = segmentasi(Z, valid_p, roi_o, a.tol_orang, 2000, 15)
        if m_org is not None:
            if not a.roi_tetap:
                roi_o = roi_dari_mask(m_org, 0.10, W, H)

        ho = ukur_orang(m_org, valid, Z, P, lantai) if m_org is not None else None
        hb = ukur_objek(m_obj, valid, Z, P) if m_obj is not None else None

        row = {"frame": idx}
        for src in (ho, hb):
            if src:
                row.update({k: v for k, v in src.items() if isinstance(v, float)})
        baris.append(row)

        # --- visualisasi ---
        vis = Lr.copy()
        tint(vis, m_org, (0, 200, 0)); tint(vis, m_obj, (0, 140, 255))
        y = 28
        teks(vis, f"frame {idx}", (10, y)); y += 28
        if ho:
            cv2.circle(vis, ho["titik_atas"], 6, (0, 0, 255), -1)
            cv2.circle(vis, ho["titik_bawah"], 6, (0, 0, 255), -1)
            cv2.line(vis, ho["titik_atas"], ho["titik_bawah"], (0, 0, 255), 2)
            teks(vis, f"Orang: tinggi {ho['tinggi_orang']:.1f} cm | jarak {ho['jarak_orang']:.0f} cm", (10, y), (0, 255, 0)); y += 28
        if hb:
            cv2.polylines(vis, [hb["box"]], True, (0, 140, 255), 2)
            teks(vis, f"Objek: {hb['objek_sisi_panjang']:.1f} x {hb['objek_sisi_pendek']:.1f} x "
                      f"{hb['objek_kedalaman']:.1f} cm | jarak {hb['jarak_objek']:.0f} cm", (10, y), (0, 180, 255))
        dvis = warna_disparity(disp, valid, matcher.getNumDisparities() / a.scale)
        gabung = np.hstack([vis, dvis])

        if not contoh_disimpan and ho and hb:
            cv2.imwrite(os.path.join(a.out, "contoh_pengukuran.png"), vis)
            cv2.imwrite(os.path.join(a.out, "contoh_disparity.png"), dvis)
            cv2.imwrite(os.path.join(a.out, "contoh_epipolar.png"), garis_epipolar(Lr, Rr))
            contoh_disimpan = True
        if writer is None:
            writer = cv2.VideoWriter(os.path.join(a.out, "hasil_pengukuran.mp4"),
                                     cv2.VideoWriter_fourcc(*"mp4v"), 15,
                                     (gabung.shape[1], gabung.shape[0]))
        writer.write(gabung)

        if not a.no_display:
            s = min(1.0, 1500 / gabung.shape[1])
            cv2.imshow("Hasil (Q keluar, SPASI jeda)", cv2.resize(gabung, None, fx=s, fy=s))
            k = cv2.waitKey(0 if paused else 1) & 0xFF
            if k == ord("q"):
                break
            if k == ord(" "):
                paused = not paused
        elif len(baris) % 10 == 0:
            print(f"frame {idx} diproses...")

    if writer:
        writer.release()
    cv2.destroyAllWindows()

    # --- simpan per-frame & ringkasan ---
    kunci = ["jarak_orang", "tinggi_orang", "tinggi_orang_lantai", "jarak_objek",
             "objek_sisi_panjang", "objek_sisi_pendek", "objek_kedalaman"]
    with open(os.path.join(a.out, "pengukuran_per_frame.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=["frame"] + kunci, extrasaction="ignore")
        wr.writeheader(); wr.writerows(baris)
    print("\n=== RINGKASAN (cm) — median setelah buang outlier ===")
    with open(os.path.join(a.out, "ringkasan.csv"), "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["nama", "median", "rata2", "std", "n", "n_total"])
        for k in kunci:
            r = ringkas([b.get(k) for b in baris])
            if r:
                wr.writerow([k, f"{r['median']:.2f}", f"{r['rata2']:.2f}", f"{r['std']:.2f}", r["n"], r["n_total"]])
                print(f"{k:22s} median {r['median']:7.2f} | rata2 {r['rata2']:7.2f} | std {r['std']:5.2f} | n {r['n']}/{r['n_total']}")
    print("Hasil disimpan di folder", a.out)


if __name__ == "__main__":
    main()
