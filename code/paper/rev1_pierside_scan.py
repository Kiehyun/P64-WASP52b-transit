# -*- coding: utf-8 -*-
"""아카이브 원본 LIGHT 프레임 헤더 스캔: 필터별 취득 장수, 자오선 반전(PIERSIDE) 시각, 하늘 배경(있으면)."""
import glob, os, csv, time
from astropy.io import fits
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # <repo>/code
from paths import output_dir  # noqa: E402
# data root from ASTRO_DATA_DIR / 데이터 루트는 환경변수 ASTRO_DATA_DIR
B = os.path.join(os.environ.get("ASTRO_DATA_DIR", "."), "C3-EXO", "WASP-52b") + os.sep
OUT = str(output_dir("rev1_analysis") / "raw_frame_headers.csv")
rows = []
for d in ["WASP-52b_LIGHT_-_2024-08-30_-_GSON300_STF-8300M_-_1bin", "WASP-52b_LIGHT_-_2024-09-27_-_GSON300_STF-8300M_-_1bin"]:
    files = sorted(glob.glob(os.path.join(B + d, "reduced", "*LIGHT*.fit"))); ngood = len(os.listdir(os.path.join(B + d, "Good_fits"))) if os.path.isdir(os.path.join(B + d, "Good_fits")) else -1; nbad = len(os.listdir(os.path.join(B + d, "Bad_fits"))) if os.path.isdir(os.path.join(B + d, "Bad_fits")) else -1; print(d[16:26], "Good_fits:", ngood, "Bad_fits:", nbad, flush=True)
    t0 = time.time()
    for f in files:
        try:
            h = fits.getheader(f)
            rows.append(dict(night=d[16:26], file=os.path.basename(f), date_obs=h.get("DATE-OBS"), filt=h.get("FILTER"),
                             exptime=h.get("EXPTIME"), pierside=h.get("PIERSIDE", h.get("PIER-SIDE", h.get("SIDEOFPIER"))),
                             airmass=h.get("AIRMASS"), sky=h.get("SKYLEVEL", h.get("SKYADU", h.get("BACKGRND")))))
        except Exception as e:
            rows.append(dict(night=d[16:26], file=os.path.basename(f), date_obs="ERR", filt=str(e)[:40]))
    print(d[16:26], "files:", len(files), f"({time.time()-t0:.0f}s)", flush=True)
with open(OUT, "w", newline="", encoding="utf-8") as fo:
    w = csv.DictWriter(fo, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
# 요약
from collections import Counter
for night in sorted({r["night"] for r in rows}):
    rr = [r for r in rows if r["night"] == night and r["date_obs"] != "ERR"]
    print(f"== {night}: 취득 프레임 필터별 {Counter(r['filt'] for r in rr)}  pierside 값 {Counter(str(r['pierside']) for r in rr)}")
    rr.sort(key=lambda r: r["date_obs"] or "")
    prev = None
    for r in rr:
        if prev is not None and r["pierside"] != prev["pierside"]:
            print(f"   반전: {prev['date_obs']} ({prev['pierside']}) -> {r['date_obs']} ({r['pierside']})")
        prev = r
    print("   sky header 예:", rr[0].get("sky"), "| airmass 예:", rr[0].get("airmass"))
print("saved", OUT)
