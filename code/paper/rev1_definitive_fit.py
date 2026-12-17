# -*- coding: utf-8 -*-
"""
rev1_definitive_fit.py — 1차 심사 대응: 정본(band-combined) 트랜짓 적합 + 수렴 진단.

02_03_exoplanet_transit_fit_EXOTIC.py 의 밴드 결합 적합을 논문 데이터 사본
(results/WASP-52b/...)에 대해 동일 로직으로 재현하되,

  * 체인을 워커 단위로 보존해 수렴 진단(split-R^hat, 자기상관시간, ESS, 시드 안정성)
  * 긴 체인(nwalkers=32, nburn=5000, nsteps=15000)으로 정본 사후분포 산출
  * 자유변수(rprs, tmid, a1, a2) 코너플롯 + 상관계수 행렬        [심사위원1-4]
  * 잔차 비닝으로 적색잡음 계수 beta 재산출(Pont+2006/Winn+2008)  [심사위원1-3, 2-4]
  * ΔBIC, O-C(발견 에페메리스 대비), beta 팽창 오차 병기
  * 관측 통계(시상 min/max/std, 필터 교차 순서, SNR/피크 중앙값)  [심사위원1-1,9]

실행:
  python code/paper/rev1_definitive_fit.py --quick
    → 02_03 기본 설정(16 walkers × 2000 steps)으로 2026-08-03 아카이브 결과 재현 검증
  ... rev1_definitive_fit.py
    → 정본 long-chain 적합 + 진단 + 그림 (결과: output/rev1_analysis/, output/figures/)
"""
import sys
import json
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from astropy.time import Time
from astropy.coordinates import SkyCoord, EarthLocation, AltAz
import astropy.units as u
from scipy.optimize import least_squares

HERE = Path(__file__).resolve()
CODE = HERE.parents[1]                     # <repo>/code
sys.path.insert(0, str(CODE))
from paths import RESULTS_DIR, OUTPUT_DIR  # noqa: E402
from _transit_model import transit_model, null_fit_chi2  # noqa: E402

# Public repository layout / 공개 저장소 배치:
#   DATA = results/WASP-52b/<epoch folder>/   light curves of 02_02 and fit tables of 02_03 (read only)
#   RES  = results/rev1_analysis/             stored results of the paper (chains, scans, JSON)
#   OUT  = output/rev1_analysis/              everything a re-run writes (git-ignored)
#   IMAGES = output/figures/                  figures a re-run writes
DATA = RESULTS_DIR / "WASP-52b"
RES = RESULTS_DIR / "rev1_analysis"
OUT = OUTPUT_DIR / "rev1_analysis"
IMAGES = OUTPUT_DIR / "figures"
OUT.mkdir(parents=True, exist_ok=True)
IMAGES.mkdir(parents=True, exist_ok=True)


def stored(name):
    """A file written by a re-run (output/) if present, else the stored paper version (results/).
    재실행 산출물(output/)이 있으면 그것을, 없으면 논문에 쓴 저장본(results/)을 돌려준다."""
    p = OUT / name
    return p if p.exists() else RES / name


def archive_dir():
    """Data root of the reduced frames (needed only by the aperture scan): ASTRO_DATA_DIR.
    보정 프레임이 있는 데이터 루트(조리개 스캔에만 필요). 환경변수 ASTRO_DATA_DIR."""
    import os
    root = os.environ.get("ASTRO_DATA_DIR")
    if not root:
        raise SystemExit("Set ASTRO_DATA_DIR to the data root that holds C3-EXO/WASP-52b/<epoch>/reduced/ "
                         "(환경변수 ASTRO_DATA_DIR 에 데이터 루트를 지정하세요)")
    return Path(root) / "C3-EXO" / "WASP-52b"

# 02_02/02_03 과 동일한 관측지(P64) 좌표
LOCATION = EarthLocation(lon=127.005 * u.deg, lat=37.308889 * u.deg, height=101 * u.m)
# WASP-52 (J2000). 아카이브 transit_points.csv 의 airmass 와 교차검증한다.
TARGET_COORD = SkyCoord(ra=348.4948 * u.deg, dec=8.7613 * u.deg)

# 발견 에페메리스 (Hebrard et al. 2013), HJD_UTC -> BJD_TDB 변환(+64.4 s)은 논문 §3
P_LIT = 1.7497798
T0_TDB = 2455793.68218
RPRS_LIT = 0.1646

EPOCHS = {
    "2024-08-30": dict(
        folder="WASP-52b_LIGHT_-_2024-08-30_-_GSON300_STF-8300M_-_1bin",
        tmid_guess=2460553.08663, E=2720,
        expected=dict(rprs=0.16768266709189167, tmid=2460553.0839352654),
    ),
    "2024-09-27": dict(
        folder="WASP-52b_LIGHT_-_2024-09-27_-_GSON300_STF-8300M_-_1bin",
        tmid_guess=2460581.08313, E=2736,
        expected=dict(rprs=0.20179744541276723, tmid=2460581.0697992016),
    ),
}

# 02_03 이 NASA Exoplanet Archive 에서 받아 stats CSV 에 기록해 둔 값(두 에폭 공통)
PRIOR_FIXED = dict(per=1.74978117, ars=7.38, inc=85.35, ecc=0.0, omega=0.0,
                   rprs=0.1646,
                   u1=0.5240242017566547, u2=0.18416815925236754)
RPRS_HI = 0.5
TMID_BOUND = 0.06
PIX_SCALE = 0.93  # arcsec/px: 5.4 um / 1200 mm; 그림 1의 시야폭(52'x40', 3358x2536px)과 일치


# ---------------------------------------------------------------------------
# _transit_model._run_mcmc 와 동일한 rng 소비 순서를 유지하되 워커 구조를 보존한 버전
# ---------------------------------------------------------------------------
def run_mcmc_chain(log_prob, p0, nwalkers, nsteps, nburn, rng_seed=42, a=2.0):
    p0 = np.asarray(p0, dtype=float)
    nw, ndim = p0.shape
    rng = np.random.default_rng(rng_seed)
    lp = np.array([log_prob(x) for x in p0])
    good = np.isfinite(lp)
    if not good.all():
        src = np.where(good)[0]
        for i in np.where(~good)[0]:
            j = src[rng.integers(len(src))] if len(src) else 0
            p0[i] = p0[j] + 1e-4 * rng.standard_normal(ndim)
            lp[i] = log_prob(p0[i])
    chain = np.empty((nsteps, nw, ndim))
    total = nburn + nsteps
    for step in range(total):
        for k in range(nw):
            j = rng.integers(nw - 1)
            if j >= k:
                j += 1
            zz = ((a - 1.0) * rng.random() + 1.0) ** 2 / a
            q = p0[j] + zz * (p0[k] - p0[j])
            lq = log_prob(q)
            if np.log(rng.random() + 1e-300) < (ndim - 1) * np.log(zz) + lq - lp[k]:
                p0[k] = q
                lp[k] = lq
        if step >= nburn:
            chain[step - nburn] = p0
    return chain  # (nsteps, nw, ndim)


def load_epoch(folder):
    """02_03 fit_transit() 의 데이터 준비 절차를 그대로 재현."""
    df = pd.read_csv(DATA / folder / "Phot_PS1" / "WASP-52b_lightcurve_ensemble.csv")
    df = df[df["qc_good"].astype(bool)]
    df = df.dropna(subset=["bjd_tdb", "rel_flux", "rel_flux_err"])
    df = df.sort_values("bjd_tdb").reset_index(drop=True)
    t = df["bjd_tdb"].to_numpy(float)
    # 2026-08-27 정정: 밴드별(R/V) 중앙값으로 각각 정규화한 뒤 결합한다.
    # 02_02 의 rel_flux 는 밴드마다 영점이 달라(8/30 약 7%, 9/27 약 14% 차) 전체 중앙값 하나로
    # 정규화하면 교차 시계열에 ±3.5%/±7% 의 교대 영점차가 남아 점당 RMS·chi2 를 부풀리고
    # beta<1 의 인공물을 만든다(rev1_bandnorm_quickfit.py 로 확인). 두 밴드는 프레임마다 교대로
    # 트랜짓을 같은 비율로 표집하므로 밴드별 중앙값의 비는 트랜짓에 영향받지 않는다.
    if "filter" in df.columns and df["filter"].nunique() > 1:
        med_b = df.groupby("filter")["rel_flux"].transform("median").to_numpy(float)
    else:
        med_b = np.full(len(df), float(np.nanmedian(df["rel_flux"])))
    flux = df["rel_flux"].to_numpy(float) / med_b
    ferr = df["rel_flux_err"].to_numpy(float) / med_b
    times = Time(t, format="jd", scale="tdb", location=LOCATION)
    am = TARGET_COORD.transform_to(AltAz(obstime=times, location=LOCATION)).secz.value
    return df, t, flux, ferr, np.asarray(am, float)


def crosscheck_airmass(folder, t, am):
    """아카이브의 02_03 산출 transit_points.csv 와 airmass 비교(좌표 검증)."""
    import os
    if not os.environ.get("ASTRO_DATA_DIR"):
        return "skip (ASTRO_DATA_DIR not set)"
    try:
        p = archive_dir() / folder / "logs" / "WASP-52b_transit_points.csv"
        ref = pd.read_csv(p)
    except Exception as e:
        return f"skip ({e.__class__.__name__})"
    ref = ref.sort_values("bjd_tdb")
    if len(ref) != len(t):
        return f"n mismatch ({len(ref)} vs {len(t)})"
    d = np.max(np.abs(ref["airmass"].to_numpy(float) - am))
    return f"max|d_airmass|={d:.2e} (N={len(t)})"


def fit_epoch(t, flux, ferr, am, tmid_guess, nwalkers, nsteps, nburn, seed=42, ld=None):
    """02_03/lc_fitter(mode='ns') 와 동일한 LM 초기화 + MCMC. 체인 보존.
    ld=(u1,u2) 를 주면 밴드별 주연감광 계수로 적합(밴드별 재적합용)."""
    fixed = dict(PRIOR_FIXED)
    if ld is not None:
        fixed["u1"], fixed["u2"] = ld
    fixed["tmid"] = tmid_guess
    fixed["a1"] = float(np.nanmedian(flux)) if np.isfinite(np.nanmedian(flux)) else 1.0
    fixed["a2"] = 0.0
    med = fixed["a1"] if fixed["a1"] > 0 else 1.0
    free_names = ["rprs", "tmid", "a1", "a2"]
    lo_hi = dict(rprs=[0.0, RPRS_HI],
                 tmid=[tmid_guess - TMID_BOUND, tmid_guess + TMID_BOUND],
                 a1=[0.5 * med, 1.5 * med], a2=[-1.0, 1.0])
    lo = np.array([lo_hi[n][0] for n in free_names])
    hi = np.array([lo_hi[n][1] for n in free_names])

    def build_p(theta):
        p = dict(fixed)
        p.update({n: v for n, v in zip(free_names, theta)})
        return p

    x0 = np.array([min(max(fixed[n], lo[i]), hi[i]) for i, n in enumerate(free_names)])

    def resid(theta):
        return (transit_model(t, am, build_p(theta)) - flux) / ferr

    try:
        sol = least_squares(resid, x0, bounds=(lo, hi), method="trf", max_nfev=2000)
        x0 = sol.x
    except Exception:
        pass

    def log_prob(theta):
        if np.any(theta < lo) or np.any(theta > hi):
            return -np.inf
        m = transit_model(t, am, build_p(theta))
        if not np.all(np.isfinite(m)):
            return -np.inf
        return -0.5 * np.sum(((m - flux) / ferr) ** 2)

    rng = np.random.default_rng(0)
    span = np.maximum((hi - lo) * 1e-3, 1e-6)
    p0 = x0[None, :] + span[None, :] * rng.standard_normal((nwalkers, len(free_names)))
    p0 = np.clip(p0, lo, hi)
    chain = run_mcmc_chain(log_prob, p0, nwalkers, nsteps, nburn, rng_seed=seed)
    return chain, free_names, build_p, log_prob


def summarize(chain, free_names, build_p, t, flux, ferr, am):
    flat = chain.reshape(-1, chain.shape[-1])
    q = np.percentile(flat, [16, 50, 84], axis=0)
    params = {n: float(q[1, i]) for i, n in enumerate(free_names)}
    errors = {n: float((q[2, i] - q[0, i]) / 2.0) for i, n in enumerate(free_names)}
    p_all = build_p([params[n] for n in free_names])
    model = transit_model(t, am, p_all)
    resid = flux - model
    chi2_tr = float(np.sum((resid / ferr) ** 2))
    chi2_null, k_null = null_fit_chi2(t, flux, ferr, am)
    n = len(flux)
    dbic = (chi2_null + k_null * np.log(n)) - (chi2_tr + len(free_names) * np.log(n))
    return params, errors, model, resid, dict(
        chi2_transit=chi2_tr, chi2_null=float(chi2_null), n=n,
        delta_bic=float(dbic), rms=float(np.sqrt(np.mean(resid ** 2))))


def split_rhat(chain):
    """워커별 체인을 반으로 갈라 만든 2*nw 시퀀스의 Gelman-Rubin R^hat (파라미터별)."""
    nsteps, nw, ndim = chain.shape
    half = nsteps // 2
    seqs = np.concatenate([chain[:half], chain[half:2 * half]], axis=1)  # (half, 2nw, ndim)
    m, nlen = seqs.shape[1], seqs.shape[0]
    means = seqs.mean(axis=0)                      # (2nw, ndim)
    vars_ = seqs.var(axis=0, ddof=1)               # (2nw, ndim)
    B = nlen * means.var(axis=0, ddof=1)
    W = vars_.mean(axis=0)
    var_post = (nlen - 1) / nlen * W + B / nlen
    return np.sqrt(var_post / W)


def autocorr_time(chain, c=5.0):
    """워커 평균 자기상관으로 적분 자기상관시간 tau 추정 (emcee 방식 간이판)."""
    nsteps, nw, ndim = chain.shape
    taus = []
    for d in range(ndim):
        x = chain[:, :, d] - chain[:, :, d].mean(axis=0, keepdims=True)
        acf = np.zeros(nsteps)
        for w in range(nw):
            f = np.correlate(x[:, w], x[:, w], mode="full")[nsteps - 1:]
            acf += f / f[0]
        acf /= nw
        tau = 1.0 + 2.0 * np.cumsum(acf[1:])
        win = np.arange(1, nsteps)
        idx = np.where(win >= c * tau)[0]
        taus.append(float(tau[idx[0]]) if len(idx) else float(tau[-1]))
    return np.array(taus)


def rednoise_beta(t, resid, bin_minutes=(5, 10, 15, 20, 25, 30)):
    """Pont+2006/Winn+2008 방식: 비닝 잔차 RMS 대 백색잡음 기대값의 비."""
    s1 = float(np.std(resid, ddof=1))
    rows = []
    for bm in bin_minutes:
        w = bm / 60.0 / 24.0
        idx = np.floor((t - t.min()) / w).astype(int)
        means, ns = [], []
        for i in np.unique(idx):
            sel = idx == i
            if sel.sum() >= 2:
                means.append(resid[sel].mean())
                ns.append(sel.sum())
        if len(means) < 3:
            rows.append((bm, np.nan, np.nan, np.nan))
            continue
        M, nbar = len(means), float(np.mean(ns))
        sN = float(np.std(means, ddof=1))
        sN_exp = s1 / np.sqrt(nbar) * np.sqrt(M / max(M - 1.0, 1.0))
        rows.append((bm, sN, sN_exp, sN / sN_exp))
    return pd.DataFrame(rows, columns=["bin_min", "rms_binned", "rms_expected", "beta"])


def corner_plot(chain, free_names, tref, label, path_stem):
    """자유변수 4개 코너플롯 + 상단 삼각에 상관계수 표기(단색, 논문용)."""
    flat = chain.reshape(-1, chain.shape[-1]).copy()
    it = free_names.index("tmid")
    flat[:, it] = (flat[:, it] - tref) * 24.0 * 60.0  # 분 단위 offset
    labels = {"rprs": r"$R_{\rm p}/R_{\rm s}$",
              "tmid": rf"$T_{{\rm mid}}-{tref:.0f}$" + "\n(min)",
              "a1": r"$a_1$", "a2": r"$a_2$"}
    corr = np.corrcoef(flat, rowvar=False)
    nd = len(free_names)
    fig, axes = plt.subplots(nd, nd, figsize=(2.1 * nd, 2.1 * nd))
    for i in range(nd):
        for j in range(nd):
            ax = axes[i, j]
            if j > i:
                ax.axis("off")
                ax.text(0.5, 0.5, rf"$\rho={corr[i, j]:+.2f}$",
                        transform=ax.transAxes, ha="center", va="center", fontsize=11)
                continue
            if i == j:
                ax.hist(flat[:, i], bins=50, color="0.55", histtype="stepfilled")
                for qq in np.percentile(flat[:, i], [16, 50, 84]):
                    ax.axvline(qq, color="k", ls="--", lw=0.7)
                ax.set_yticks([])
            else:
                h, xe, ye = np.histogram2d(flat[:, j], flat[:, i], bins=45)
                hs = np.sort(h.ravel())[::-1]
                cs = np.cumsum(hs) / hs.sum()
                lv = sorted({hs[np.searchsorted(cs, f)] for f in (0.393, 0.865, 0.989)})
                xc, yc = 0.5 * (xe[:-1] + xe[1:]), 0.5 * (ye[:-1] + ye[1:])
                ax.hist2d(flat[:, j], flat[:, i], bins=45, cmap="Greys")
                if len(lv) >= 2:
                    ax.contour(xc, yc, h.T, levels=lv, colors="k", linewidths=0.6)
            if i == nd - 1:
                ax.set_xlabel(labels[free_names[j]], fontsize=9)
                ax.tick_params(axis="x", labelsize=7, rotation=45)
            else:
                ax.set_xticklabels([])
            if j == 0 and i > 0:
                ax.set_ylabel(labels[free_names[i]], fontsize=9)
                ax.tick_params(axis="y", labelsize=7)
            else:
                ax.set_yticklabels([])
            ax.tick_params(labelsize=7)
    fig.suptitle(label, y=0.995, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(f"{path_stem}.pdf")
    fig.savefig(f"{path_stem}.png", dpi=150)
    plt.close(fig)
    return corr


def obs_stats(df):
    """관측 통계: 시상(px/arcsec), 필터 교차, SNR/피크. [심사위원1-1,6,9]"""
    out = {}
    fw = df["qc_median_fwhm"].astype(float)
    out["fwhm_px"] = dict(median=float(fw.median()), min=float(fw.min()),
                          max=float(fw.max()), std=float(fw.std(ddof=1)))
    out["fwhm_arcsec"] = {k: round(v * PIX_SCALE, 2) for k, v in out["fwhm_px"].items()}
    d = df.sort_values("bjd_tdb")
    filt = d["filter"].astype(str).str.strip().tolist()
    trans = sum(1 for a, b in zip(filt[:-1], filt[1:]) if a != b)
    out["filter_sequence"] = dict(n_frames=len(filt), n_switches=trans,
                                  frac_alternating=round(trans / max(len(filt) - 1, 1), 3))
    for b in sorted(set(filt)):
        s = d[d["filter"].astype(str).str.strip() == b]
        out[f"band_{b}"] = dict(
            n=len(s), snr_med=float(s["target_snr"].median()),
            peak_med=float(s["target_peak_adu"].median()),
            peak_max=float(s["target_peak_adu"].max()),
            ncomp_med=float(s["n_comp"].median()))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true",
                    help="02_03 기본 설정으로 아카이브(2026-08-03) 결과 재현 검증만")
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    results = {}
    for date, cfg in EPOCHS.items():
        df, t, flux, ferr, am = load_epoch(cfg["folder"])
        print(f"\n===== {date}: N={len(t)} =====")
        print("airmass cross-check:", crosscheck_airmass(cfg["folder"], t, am))
        print("obs stats:", json.dumps(obs_stats(df), ensure_ascii=False))

        if args.quick:
            chain, names, build_p, _ = fit_epoch(t, flux, ferr, am, cfg["tmid_guess"],
                                                 nwalkers=16, nsteps=2000, nburn=1000)
            params, errors, model, resid, stats = summarize(chain, names, build_p,
                                                            t, flux, ferr, am)
            exp = cfg["expected"]
            print(f"quick: rprs={params['rprs']:.5f}±{errors['rprs']:.5f} "
                  f"(archive {exp['rprs']:.5f}, d={params['rprs']-exp['rprs']:+.5f})")
            print(f"       tmid={params['tmid']:.5f} "
                  f"(archive {exp['tmid']:.5f}, d={(params['tmid']-exp['tmid'])*1440:+.2f} min)")
            print(f"       dBIC={stats['delta_bic']:.1f} rms={stats['rms']:.5f}")
            continue

        # ---- 정본 long-chain ----
        chain, names, build_p, _ = fit_epoch(t, flux, ferr, am, cfg["tmid_guess"],
                                             nwalkers=32, nsteps=15000, nburn=5000)
        params, errors, model, resid, stats = summarize(chain, names, build_p,
                                                        t, flux, ferr, am)
        rhat = split_rhat(chain)
        tau = autocorr_time(chain)
        ess = chain.shape[0] * chain.shape[1] / tau

        # 시드 안정성(독립 시드 2개, 중간 길이)
        seed_meds = {}
        for sd in (7, 123):
            ch2, *_ = fit_epoch(t, flux, ferr, am, cfg["tmid_guess"],
                                nwalkers=32, nsteps=5000, nburn=2000, seed=sd)
            fl2 = ch2.reshape(-1, ch2.shape[-1])
            seed_meds[sd] = {n: float(np.median(fl2[:, i])) for i, n in enumerate(names)}

        beta_df = rednoise_beta(t, resid)
        b1520 = beta_df[beta_df["bin_min"].isin([15, 20])]["beta"].mean()

        corr = corner_plot(chain, names, cfg["tmid_guess"],
                           f"WASP-52b UT {date} (band-combined)",
                           str(IMAGES / f"fig_wasp52b_corner_{date.replace('-', '')}"))

        # 체인 저장 + 02_03 형식 stats CSV 를 논문 데이터 사본에 기록(그림 재생성용)
        flat = chain.reshape(-1, chain.shape[-1])
        np.savez_compressed(OUT / f"chain_{date}.npz", chain=flat, names=names)
        qs = np.percentile(flat, [16, 50, 84], axis=0)
        rows = []
        full = dict(PRIOR_FIXED)
        full.update(params)
        order = ["per", "ars", "inc", "ecc", "omega", "rprs", "tmid", "u1", "u2", "a1", "a2"]
        for k in order:
            i = names.index(k) if k in names else None
            rows.append(dict(parameter=k, value=full[k],
                             error=(errors[k] if k in errors else 0.0),
                             q_lo=(qs[0, i] if i is not None else None),
                             q_hi=(qs[2, i] if i is not None else None)))
        k_tr, k_null = 4, 2
        ln_n = np.log(stats["n"])
        rows += [dict(parameter=p, value=v, error=0.0, q_lo=None, q_hi=None) for p, v in [
            ("chi2_transit", stats["chi2_transit"]), ("chi2_null", stats["chi2_null"]),
            ("n_fit", stats["n"]), ("k_transit", k_tr), ("k_null", k_null),
            ("delta_chi2", stats["chi2_null"] - stats["chi2_transit"]),
            ("delta_bic", stats["delta_bic"]),
            ("detected_dbic10", int(stats["delta_bic"] > 10))]]
        stats_df = pd.DataFrame(rows)
        # public version: written to output/rev1_analysis/<folder>/ instead of over results/
        # 공개판: results/ 를 덮어쓰지 않고 output/rev1_analysis/<folder>/ 에 쓴다
        for rel in [Path("logs") / "WASP-52b_transit_fit_stats.csv",
                    Path("Transit_EXOTIC") / "WASP-52b_transit_fit.csv"]:
            (OUT / cfg["folder"] / rel).parent.mkdir(parents=True, exist_ok=True)
            stats_df.to_csv(OUT / cfg["folder"] / rel, index=False)
        pts = pd.DataFrame(dict(bjd_tdb=t, flux=flux, fluxerr=ferr,
                                model=model, residual=resid, airmass=am))
        pts.to_csv(OUT / cfg["folder"] / "logs" / "WASP-52b_transit_points.csv", index=False)

        # O-C
        tc = T0_TDB + cfg["E"] * P_LIT
        oc_min = (params["tmid"] - tc) * 1440.0
        s_tmid_min = errors["tmid"] * 1440.0

        res = dict(
            date=date, n=stats["n"],
            rprs=params["rprs"], rprs_err=errors["rprs"],
            rprs_err_beta=errors["rprs"] * b1520,
            depth_pct=100 * params["rprs"] ** 2,
            tmid=params["tmid"], tmid_err_min=s_tmid_min,
            tmid_err_min_beta=s_tmid_min * b1520,
            E=cfg["E"], oc_min=oc_min,
            delta_bic=stats["delta_bic"], rms=stats["rms"],
            beta_15_20=float(b1520),
            beta_curve=beta_df.to_dict("records"),
            rhat={n: float(r) for n, r in zip(names, rhat)},
            tau={n: float(x) for n, x in zip(names, tau)},
            ess={n: float(x) for n, x in zip(names, ess)},
            corr_matrix={f"{a}-{b}": float(corr[i, j])
                         for i, a in enumerate(names) for j, b in enumerate(names) if j > i},
            seed_medians=seed_meds,
            lit_sigma_formal=abs(params["rprs"] - RPRS_LIT) / errors["rprs"],
            lit_sigma_beta=abs(params["rprs"] - RPRS_LIT) / (errors["rprs"] * b1520),
        )
        results[date] = res
        print(json.dumps(res, ensure_ascii=False, indent=1, default=str)[:2000])

    if results:
        with open(OUT / "rev1_definitive_fit.json", "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=1)
        print("\nsaved ->", OUT / "rev1_definitive_fit.json")


if __name__ == "__main__":
    main()
