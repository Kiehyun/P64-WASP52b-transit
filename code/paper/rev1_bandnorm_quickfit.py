# -*- coding: utf-8 -*-
"""밴드별(R/V) 중앙값 정규화 후 결합 적합 — 현행(전체 중앙값 정규화)과의 차이를 빠른 MCMC(16x6000)로 정량.
결합 광도곡선의 R/V 상대 플럭스 영점 차(8/30 약 7%, 9/27 약 14%)가 점당 RMS·beta<1 의 원인인지 확인한다."""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rev1_definitive_fit as base

NW, NS, NB = 16, 6000, 2000

def load_bandnorm(folder):
    df = pd.read_csv(base.DATA / folder / "Phot_PS1" / "WASP-52b_lightcurve_ensemble.csv")
    df = df[df["qc_good"].astype(bool)].dropna(subset=["bjd_tdb", "rel_flux", "rel_flux_err"])
    df = df.sort_values("bjd_tdb").reset_index(drop=True)
    med_b = df.groupby("filter")["rel_flux"].transform("median")
    flux = (df["rel_flux"] / med_b).to_numpy(float)
    ferr = (df["rel_flux_err"] / med_b).to_numpy(float)
    t = df["bjd_tdb"].to_numpy(float)
    from astropy.time import Time
    from astropy.coordinates import AltAz
    times = Time(t, format="jd", scale="tdb", location=base.LOCATION)
    am = base.TARGET_COORD.transform_to(AltAz(obstime=times, location=base.LOCATION)).secz.value
    return df, t, flux, ferr, np.asarray(am, float)

def run(t, f, e, am, tg, seed=42):
    chain, names, build_p, _ = base.fit_epoch(t, f, e, am, tg, nwalkers=NW, nsteps=NS, nburn=NB, seed=seed)
    params, errors, model, resid, stats = base.summarize(chain, names, build_p, t, f, e, am)
    beta = base.rednoise_beta(t, resid)
    return params, errors, resid, stats, beta

out = {}
for date, cfg in base.EPOCHS.items():
    df0, t0, f0, e0, am0 = base.load_epoch(cfg["folder"])
    p0, er0, r0, s0, b0 = run(t0, f0, e0, am0, cfg["tmid_guess"])
    df1, t1, f1, e1, am1 = load_bandnorm(cfg["folder"])
    p1, er1, r1, s1, b1 = run(t1, f1, e1, am1, cfg["tmid_guess"])
    rec = {}
    for tag, p, er, r, s, b, df in [("global", p0, er0, r0, s0, b0, df0), ("bandnorm", p1, er1, r1, s1, b1, df1)]:
        filt = df["filter"].to_numpy()
        rec[tag] = dict(rprs=p["rprs"], rprs_err=er["rprs"], tmid=p["tmid"], tmid_err_min=er["tmid"] * 1440,
                        rms=float(np.std(r)), rms_R=float(np.std(r[filt == "R"])), rms_V=float(np.std(r[filt == "V"])),
                        median_err=float(np.median(e0 if tag == "global" else e1)),
                        beta_10_30=[float(x) for x in b[b.bin_min.isin([10, 20, 30])].beta],
                        beta_15_20=float(b[b.bin_min.isin([15, 20])].beta.mean()),
                        chi2_red=float(np.sum((r / (e0 if tag == "global" else e1)) ** 2) / (len(r) - 4)),
                        stats={k: (float(v) if isinstance(v, (int, float, np.floating)) else str(v)) for k, v in (s or {}).items()})
        print(f"{date} {tag:8s} Rp/Rs={p['rprs']:.4f}±{er['rprs']:.4f}  Tmid_err={er['tmid']*1440:.1f} min  RMS={np.std(r):.4f} (R {np.std(r[filt=='R']):.4f}, V {np.std(r[filt=='V']):.4f})  median_err={rec[tag]['median_err']:.4f}  chi2_red={rec[tag]['chi2_red']:.2f}  beta(10/20/30)={rec[tag]['beta_10_30']}", flush=True)
    out[date] = rec
json.dump(out, open(base.OUT / "rev1_bandnorm_quickfit.json", "w"), indent=1)
print("saved", base.OUT / "rev1_bandnorm_quickfit.json")
