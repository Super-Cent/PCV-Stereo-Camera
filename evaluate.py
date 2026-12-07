"""Bandingkan hasil program dengan ukuran asli (manual, pakai meteran/penggaris).

Nama besaran yang bisa dibandingkan:
  tinggi_orang  tinggi_orang_lantai  jarak_orang  jarak_objek
  objek_sisi_panjang  objek_sisi_pendek  objek_kedalaman

Contoh:
  python evaluate.py --gt tinggi_orang=170 jarak_orang=250 objek_sisi_panjang=24 \
                           objek_sisi_pendek=7 objek_kedalaman=7 jarak_objek=215
"""
import argparse
import csv
import os


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ringkasan", default="hasil/ringkasan.csv")
    ap.add_argument("--gt", nargs="+", required=True, help="nama=nilai_cm ...")
    ap.add_argument("--out", default="hasil/evaluasi.csv")
    a = ap.parse_args()

    gt = {k: float(v) for k, v in (s.split("=") for s in a.gt)}
    with open(a.ringkasan) as f:
        hasil = {r["nama"]: r for r in csv.DictReader(f)}

    baris = []
    print(f"{'Besaran':24s}{'Manual':>9s}{'Program':>9s}{'Selisih':>9s}{'Error %':>9s}{'Std':>7s}")
    for nama, nilai in gt.items():
        if nama not in hasil:
            print(f"{nama:24s} (tidak ada di ringkasan)")
            continue
        p = float(hasil[nama]["median"])
        std = float(hasil[nama]["std"])
        sel = p - nilai
        err = abs(sel) / nilai * 100
        baris.append([nama, nilai, f"{p:.2f}", f"{sel:+.2f}", f"{err:.2f}", f"{std:.2f}"])
        print(f"{nama:24s}{nilai:9.1f}{p:9.1f}{sel:+9.1f}{err:9.2f}{std:7.2f}")
    if baris:
        errs = [float(b[4]) for b in baris]
        print(f"\nRata-rata error relatif: {sum(errs) / len(errs):.2f}%")
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        with open(a.out, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["besaran", "manual_cm", "program_cm", "selisih_cm", "error_persen", "std_cm"])
            w.writerows(baris)
        print("Disimpan ke", a.out)


if __name__ == "__main__":
    main()
