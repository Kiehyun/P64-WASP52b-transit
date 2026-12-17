# -*- coding: utf-8 -*-
"""
rev1_aperture_scan_fit.py — rev1_aperture_scan.py 가 저장한 원시 측광(npz)에서
앙상블을 다시 구성해 반경별 적합을 재수행한다(재측광 없음).

1차 시도의 플럭스 합 앙상블은 "전 프레임 유한" 조건이 지나치게 엄격해
2024-09-27(대기질량 1.14~3.31)에서 비교성이 3~9개로 붕괴했다. 여기서는
02_02 와 같은 취지의 강건한 방식으로 교체한다:

  * 비교성 채택: 해당 케이스에서 유한·양수 커버리지 >= 90% 인 selected 비교성
  * 프레임 앙상블: 각 비교성을 자신의 중앙값으로 정규화한 뒤 프레임별 중앙값
  * 상대 광도곡선: (타깃/타깃 중앙값) / 앙상블,  프레임당 비교성 >= 5 요구

출력: output/rev1_analysis/rev1_aperture_scan_{epoch}.csv (덮어씀)
      images/fig_wasp52b_aperture_scan.pdf/png (덮어씀)
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import rev1_definitive_fit as base
from rev1_aperture_scan import RADII, NOMINAL, fit_case

MIN_COVER = 0.90
MIN_COMP_PER_FRAME = 5


def build_rel(fk, band=None):
    """fk: (n_frames, n_stars) 한 케이스의 플럭스. 반환 rel(n_use), frame_mask, ncomp.

    앙상블 = 각 비교성을 자신의 중앙값으로 정규화한 뒤 프레임별 중앙값.
    (MAD 역수 가중 평균도 시험했으나, 정규화 곡선의 산포가 공통 투과율 추세에
    지배되어 가중이 무력화되고 중앙값보다 산포가 커졌다 — 중앙값을 채택.)
    """
    tgt = fk[:, 0]
    comps = fk[:, 1:]
    frame_ok = np.isfinite(tgt) & (tgt > 0)
    good = comps[frame_ok]
    cover = np.mean(np.isfinite(good) & (good > 0), axis=0)
    keep = cover >= MIN_COVER
    if keep.sum() < 3:
        return None, None, int(keep.sum())
    sub = comps[:, keep]
    med = np.nanmedian(np.where(sub > 0, sub, np.nan), axis=0)
    norm = sub / med
    with np.errstate(invalid="ignore"):
        norm[~(norm > 0)] = np.nan
    ens = np.nanmedian(norm, axis=1)
    n_present = np.sum(np.isfinite(norm), axis=1)
    frame_ok &= np.isfinite(ens) & (ens > 0) & (n_present >= MIN_COMP_PER_FRAME)
    rel = (tgt / np.nanmedian(tgt[frame_ok])) / ens
    # 2026-08-27 정정: 밴드별(R/V) 중앙값으로 각각 정규화(정본 적합 load_epoch 와 동일한 처리).
    # 교차 시계열의 밴드 간 영점차가 점당 산포·beta 를 왜곡하지 않도록 한다.
    if band is not None:
        band = np.asarray(band)
        for b in np.unique(band[frame_ok]):
            sel = frame_ok & (band == b)
            m = np.nanmedian(rel[sel])
            if np.isfinite(m) and m > 0:
                rel[sel] = rel[sel] / m
    return rel[frame_ok], frame_ok, int(keep.sum())


def main():
    results = {}
    for date, cfg in base.EPOCHS.items():
        print(f"===== {date} =====")
        df, t, flux, ferr, am = base.load_epoch(cfg["folder"])
        z = np.load(base.stored(f"aperture_scan_raw_{date}.npz"))
        fluxes, radii = z["fluxes"], list(z["radii"])
        rows = []
        for k in range(fluxes.shape[2]):
            rel, fmask, ncomp = build_rel(fluxes[:, :, k], band=df["filter"].to_numpy(str))
            if rel is None or fmask.sum() < 30:
                print(f"  case {k}: 사용 불가 (ncomp={ncomp})")
                continue
            params, errors, stats = fit_case(t[fmask], rel, am[fmask], cfg["tmid_guess"])
            label = f"{radii[k]:.1f}" if k < len(radii) else "var1.5fwhm"
            rows.append(dict(case=label,
                             r_px=(radii[k] if k < len(radii) else np.nan),
                             n_frames=int(fmask.sum()), n_comp=ncomp,
                             rprs=params["rprs"], rprs_err=errors["rprs"],
                             tmid=params["tmid"],
                             tmid_err_min=errors["tmid"] * 1440,
                             rms=stats["rms"], delta_bic=stats["delta_bic"]))
            print(f"  case {label:>10}: ncomp={ncomp:3d} nfr={int(fmask.sum()):3d} "
                  f"Rp/Rs={params['rprs']:.4f}±{errors['rprs']:.4f} "
                  f"rms={stats['rms']:.4f} dBIC={stats['delta_bic']:.1f}")
        res = pd.DataFrame(rows)
        res.to_csv(base.OUT / f"rev1_aperture_scan_{date}.csv", index=False)
        results[date] = res

    # 그림은 rev1_aperture_scan_plot.py 와 동일 정책으로 생성:
    # 상단 Rp/Rs 행 = 두 회차 공통 y-범위, 하단 RMS 행 = 밤별 독립 y-범위.
    import rev1_aperture_scan_plot as plotmod
    plotmod.main()
    print("saved ->", base.OUT)


if __name__ == "__main__":
    main()
