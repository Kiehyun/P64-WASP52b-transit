# -*- coding: utf-8 -*-
r"""
rev1_aperture_scan.py — 심사위원 2-2 대응: 고정 조리개 "크기 스캔" + 가변 조리개 재현.

데이터 루트(ASTRO_DATA_DIR)의 reduced/ 프레임에서 타깃과 02_02 가 선별한 안정 비교성(selected)을
직접 재측광한다. 프레임당 1회 읽기로 모든 반경을 동시에 측광:

  * 고정 반경 격자(8~30 px, 채택값 17.9/20.8 px 포함)
  * 가변 조리개 r(t)=max(2 px, 1.5*FWHM(t)) — 초기(비통제) 처리의 재현

각 반경에 대해 플럭스 합 앙상블 상대광도곡선을 만들고 02_03 과 동일한 사전분포로
트랜짓을 적합해 Rp/Rs(r), Tmid(r), 잔차 RMS(r), ΔBIC(r)를 얻는다.
결과: output/rev1_analysis/rev1_aperture_scan_{epoch}.csv + output/figures/fig_wasp52b_aperture_scan.pdf

방법 주석: 하늘은 02_02 와 같은 규칙의 환형(고정 조리개: r_in=max(r+6,1.33r),
r_out=r_in+max(10,0.6r); 가변: r_in=max(r+2,4*FWHM), r_out=max(r_in+3,6*FWHM))에서
sigma-클리핑 중앙값으로 추정. 앙상블은 모든 사용 프레임에서 유한한 비교성의 플럭스 합.
"""
import json
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from astropy.io import fits
from astropy.wcs import WCS
from astropy.stats import SigmaClip
from photutils.aperture import CircularAperture, CircularAnnulus, ApertureStats, aperture_photometry
from photutils.centroids import centroid_com

import warnings
warnings.filterwarnings("ignore")

import rev1_definitive_fit as base

TARGET_RADEC = (348.4948, 8.7613)
RADII = {
    "2024-08-30": [8.0, 10.0, 12.0, 15.0, 17.9, 21.0, 25.0, 30.0],
    "2024-09-27": [8.0, 10.0, 12.0, 15.0, 18.0, 20.8, 25.0, 30.0],
}
NOMINAL = {"2024-08-30": 17.9, "2024-09-27": 20.8}
SC = SigmaClip(sigma=3.0, maxiters=5)


def annuli_fixed(r):
    r_in = max(r + 6.0, 1.33 * r)
    return r_in, r_in + max(10.0, 0.6 * r)


def annuli_var(r, fwhm):
    r_in = max(r + 2.0, 4.0 * fwhm)
    return r_in, max(r_in + 3.0, 6.0 * fwhm)


def measure_epoch(date, cfg):
    folder = cfg["folder"]
    df, t, flux, ferr, am = base.load_epoch(folder)   # 적합에 쓰인 프레임 목록/시각/airmass
    fwhm_arr = df["qc_median_fwhm"].astype(float).to_numpy()
    ARCHIVE = base.archive_dir()
    sel = pd.read_csv(ARCHIVE / folder / "Phot_PS1" / "comparison_star_selection.csv")
    sel = sel[sel["selected"].astype(bool)]
    coords = np.array([[float(s.split("_")[0]), float(s.split("_")[1])]
                       for s in sel["comp_id"].astype(str)])
    radec = np.vstack([[TARGET_RADEC], coords])       # 0번 = 타깃
    nstar = len(radec)
    radii = RADII[date]
    ncase = len(radii) + 1                            # 마지막 = 가변 조리개
    nfr = len(df)
    fluxes = np.full((nfr, nstar, ncase), np.nan)

    t0 = time.time()
    for i, row in enumerate(df.itertuples()):
        path = ARCHIVE / folder / "reduced" / row.filename
        try:
            with fits.open(path, memmap=False) as hdul:
                data = hdul[0].data.astype(float)
                w = WCS(hdul[0].header)
        except Exception as e:
            print(f"  [skip] {row.filename}: {e!r}")
            continue
        ny, nx = data.shape
        px, py = w.wcs_world2pix(radec[:, 0], radec[:, 1], 0)
        ok = np.isfinite(px) & np.isfinite(py) & (px > 40) & (px < nx - 40) & (py > 40) & (py < ny - 40)
        xs, ys = px.copy(), py.copy()
        # 센트로이드 보정(15x15 컷아웃, 국지 중앙값 하늘 제거 후 무게중심)
        for j in np.where(ok)[0]:
            x0, y0 = int(round(xs[j])), int(round(ys[j]))
            cut = data[y0 - 7:y0 + 8, x0 - 7:x0 + 8]
            if cut.shape != (15, 15):
                ok[j] = False
                continue
            cxy = centroid_com(cut - np.median(cut))
            if np.isfinite(cxy).all() and 0 <= cxy[0] < 15 and 0 <= cxy[1] < 15:
                xs[j] = x0 - 7 + cxy[0]
                ys[j] = y0 - 7 + cxy[1]
        pos = np.column_stack([xs[ok], ys[ok]])
        idx = np.where(ok)[0]
        fw = fwhm_arr[i]
        cases = [(r,) + annuli_fixed(r) for r in radii]
        rv = max(2.0, 1.5 * fw)
        cases.append((rv,) + annuli_var(rv, fw))
        for k, (r_ap, r_in, r_out) in enumerate(cases):
            ap = CircularAperture(pos, r=r_ap)
            an = CircularAnnulus(pos, r_in=r_in, r_out=r_out)
            sky = ApertureStats(data, an, sigma_clip=SC).median
            phot = aperture_photometry(data, ap)
            f = phot["aperture_sum"].data - sky * ap.area
            fluxes[i, idx, k] = f
        if i % 40 == 0:
            print(f"  {date} frame {i+1}/{nfr} ({time.time()-t0:.0f}s)")

    np.savez_compressed(base.OUT / f"aperture_scan_raw_{date}.npz",
                        fluxes=fluxes, radii=np.array(radii))
    return df, t, am, fluxes, radii


def fit_case(t, rel, am, tmid_guess):
    rel = rel / np.nanmedian(rel)
    # 1차 LM 으로 잔차 산포 추정 → 균일 오차로 MCMC
    err = np.full_like(rel, max(np.nanstd(rel), 1e-4))
    chain, names, build_p, _ = base.fit_epoch(t, rel, err, am, tmid_guess,
                                              nwalkers=16, nsteps=2500, nburn=1000)
    params, errors, model, resid, stats = base.summarize(chain, names, build_p,
                                                         t, rel, err, am)
    # 잔차 기반 오차로 1회 재적합(오차 자기일관)
    err2 = np.full_like(rel, max(float(np.std(resid)), 1e-4))
    chain, names, build_p, _ = base.fit_epoch(t, rel, err2, am, tmid_guess,
                                              nwalkers=16, nsteps=2500, nburn=1000)
    params, errors, model, resid, stats = base.summarize(chain, names, build_p,
                                                         t, rel, err2, am)
    return params, errors, stats


def main():
    results = {}
    for date, cfg in base.EPOCHS.items():
        print(f"===== {date} =====")
        df, t, am, fluxes, radii = measure_epoch(date, cfg)
        nfr, nstar, ncase = fluxes.shape
        rows = []
        for k in range(ncase):
            fk = fluxes[:, :, k]
            good_frame = np.isfinite(fk[:, 0])
            comp_ok = np.all(np.isfinite(fk[good_frame, 1:]) & (fk[good_frame, 1:] > 0), axis=0)
            ncomp = int(comp_ok.sum())
            if ncomp < 3 or good_frame.sum() < 30:
                continue
            rel = fk[good_frame, 0] / np.nansum(fk[good_frame, 1:][:, comp_ok], axis=1)
            params, errors, stats = fit_case(t[good_frame], rel, am[good_frame],
                                             cfg["tmid_guess"])
            label = f"{radii[k]:.1f}" if k < len(radii) else "var1.5fwhm"
            rows.append(dict(case=label,
                             r_px=(radii[k] if k < len(radii) else np.nan),
                             n_frames=int(good_frame.sum()), n_comp=ncomp,
                             rprs=params["rprs"], rprs_err=errors["rprs"],
                             tmid=params["tmid"],
                             tmid_err_min=errors["tmid"] * 1440,
                             rms=stats["rms"], delta_bic=stats["delta_bic"]))
            print(f"  case {label:>10}: ncomp={ncomp:3d} Rp/Rs={params['rprs']:.4f}"
                  f"±{errors['rprs']:.4f} rms={stats['rms']:.4f} dBIC={stats['delta_bic']:.1f}")
        res = pd.DataFrame(rows)
        res.to_csv(base.OUT / f"rev1_aperture_scan_{date}.csv", index=False)
        results[date] = res

    # ---- 그림: Rp/Rs vs r + RMS vs r (단색) ----
    fig, axes = plt.subplots(2, 2, figsize=(9, 6), sharex="col")
    for c, (date, res) in enumerate(results.items()):
        fx = res[np.isfinite(res["r_px"])]
        ax = axes[0, c]
        ax.errorbar(fx["r_px"], fx["rprs"], yerr=fx["rprs_err"], fmt="o-",
                    color="k", ms=4, lw=1, capsize=2)
        ax.axhline(0.1646, color="0.4", ls="--", lw=1)
        ax.text(0.98, 0.05, "literature 0.1646", transform=ax.transAxes,
                ha="right", va="bottom", fontsize=8, color="0.35")
        ax.axvline(NOMINAL[date], color="0.6", ls=":", lw=1)
        ax.set_title(f"UT {date}", fontsize=10)
        if c == 0:
            ax.set_ylabel(r"$R_{\rm p}/R_{\rm s}$")
        ax = axes[1, c]
        ax.plot(fx["r_px"], fx["rms"], "s-", color="k", ms=4, lw=1)
        ax.axvline(NOMINAL[date], color="0.6", ls=":", lw=1)
        ax.set_xlabel("fixed aperture radius (px)")
        if c == 0:
            ax.set_ylabel("per-point residual RMS")
        ax.text(NOMINAL[date], ax.get_ylim()[1], " adopted", fontsize=8,
                va="top", color="0.35")
    fig.tight_layout()
    fig.savefig(base.IMAGES / "fig_wasp52b_aperture_scan.pdf")
    fig.savefig(base.IMAGES / "fig_wasp52b_aperture_scan.png", dpi=150)
    print("saved figure + CSVs ->", base.OUT)


if __name__ == "__main__":
    main()
