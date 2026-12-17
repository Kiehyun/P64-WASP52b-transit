# -*- coding: utf-8 -*-
"""2024-08 GSON300/STF-8300M 1bin 플랫 원본 54장의 헤더·레벨 통계 + 두 관측 폴더 마스터 플랫 헤더."""
import glob, os, sys, time
import numpy as np
from astropy.io import fits

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # <repo>/code
from paths import output_dir  # noqa: E402
# data root from ASTRO_DATA_DIR / 데이터 루트는 환경변수 ASTRO_DATA_DIR
F = os.path.join(os.environ.get("ASTRO_DATA_DIR", "."), "A3_CCD_obs_raw", "STF-8300M_1bin", "Cal_GSON300", "-_FLAT_-_2024-08_-_GSON300_STF-8300M_-_1bin")
OUT = str(output_dir("rev1_analysis") / "flat_stats_2024-08_GSON300_STF8300M.csv")
rows = []
t0 = time.time()
files = sorted(glob.glob(os.path.join(F, "*.fit")))
print("files:", len(files), flush=True)
for i, f in enumerate(files, 1):
    try:
        with fits.open(f, memmap=False) as h:
            hd = h[0].header; d = h[0].data.astype(np.float32)
        sub = d[200:-200, 200:-200]
        rows.append((os.path.basename(f), hd.get("FILTER"), hd.get("DATE-OBS"), hd.get("EXPTIME", hd.get("EXPOSURE")),
                     float(np.median(sub)), float(np.mean(sub)), float(sub.max()), hd.get("CCD-TEMP"), hd.get("IMAGETYP")))
    except Exception as e:
        rows.append((os.path.basename(f), "ERR", str(e)[:60], None, None, None, None, None, None))
    if i % 10 == 0:
        print(f"  {i}/{len(files)} ({time.time()-t0:.0f}s)", flush=True)
with open(OUT, "w", encoding="utf-8") as fo:
    fo.write("file,filter,date_obs,exptime,median,mean,max,ccdtemp,imagetyp\n")
    for r in rows:
        fo.write(",".join("" if v is None else str(v) for v in r) + "\n")
print("saved:", OUT)
# 요약: 필터·촬영일별 장수, 노출, 중앙값 범위
from collections import defaultdict
g = defaultdict(list)
for r in rows:
    if r[1] == "ERR": continue
    g[(r[1], (r[2] or "")[:10])].append(r)
for k in sorted(g):
    v = g[k]; ex = sorted({round(float(x[3]), 3) for x in v if x[3] is not None}); med = [x[4] for x in v]
    print(f"{k[0]:>2} {k[1]}  n={len(v):2d}  exptime={ex}  median ADU {min(med):,.0f}–{max(med):,.0f}")
