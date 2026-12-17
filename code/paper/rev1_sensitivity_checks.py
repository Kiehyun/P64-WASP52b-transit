# -*- coding: utf-8 -*-
"""자체 점검 보고서(2026-08-27) 항목의 민감도 검사 — 밴드별 정규화 결합 광도곡선에 대해 빠른 MCMC(16x6000)로:
  (a) 고정 기하(a/Rs=7.38, i=85.35°)를 문헌 오차(±0.11, ±0.20°; ExoClock/Hébrard 2013)만큼 흔들었을 때 Rp/Rs·Tmid 변화
  (b) 주연감광 계수를 V 밴드 값으로 바꿨을 때(결합 적합의 단일 밴드 LD 편향 크기)
  (c) 대기추세를 선형 a1(1+a2 X)로 바꿨을 때(추세 모형 의존성)
  (d) 밴드별 추세(a1,a2 각각)를 허용했을 때(6 매개변수)
  (e) 잡음 예산: 점당 오차·잔차 RMS·광자 한계·신틸레이션 추정
결과: output/rev1_analysis/rev1_sensitivity_checks.json
"""
import sys, json
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rev1_definitive_fit as base
from _transit_model import transit_model  # noqa: E402

NW, NS, NB = 16, 6000, 2000
LD_V = (0.6556409126662263, 0.12273576005041494)
D_ARS, D_INC = 0.11, 0.20   # ExoClock(Kokori et al. 2025)/Hébrard et al. 2013 의 a/Rs, i 불확실도


def quick(t, f, e, am, tg, ld=None, seed=42):
    chain, names, build_p, _ = base.fit_epoch(t, f, e, am, tg, nwalkers=NW, nsteps=NS, nburn=NB, seed=seed, ld=ld)
    params, errors, model, resid, stats = base.summarize(chain, names, build_p, t, f, e, am)
    return dict(rprs=params["rprs"], rprs_err=errors["rprs"], tmid=params["tmid"], tmid_err_min=errors["tmid"] * 1440,
                rms=float(np.std(resid)), resid=resid)


def custom_fit(t, f, e, am, tg, band, mode, seed=42):
    """mode='linear': a1*T*(1+a2 X); mode='perband': a1_b*T*exp(a2_b X) (b=R,V)."""
    fixed = dict(base.PRIOR_FIXED); fixed["tmid"] = tg
    isV = (band == "V")
    if mode == "linear":
        names = ["rprs", "tmid", "a1", "a2"]
        lo = np.array([0.0, tg - base.TMID_BOUND, 0.5, -1.0]); hi = np.array([base.RPRS_HI, tg + base.TMID_BOUND, 1.5, 1.0])
        x0 = np.array([0.17, tg, 1.0, 0.0])
        def model(th):
            p = dict(fixed); p.update(rprs=th[0], tmid=th[1], a1=1.0, a2=0.0)
            tr = transit_model(t, am, p)
            return th[2] * tr * (1.0 + th[3] * am)
    else:
        names = ["rprs", "tmid", "a1R", "a2R", "a1V", "a2V"]
        lo = np.array([0.0, tg - base.TMID_BOUND, 0.5, -1.0, 0.5, -1.0]); hi = np.array([base.RPRS_HI, tg + base.TMID_BOUND, 1.5, 1.0, 1.5, 1.0])
        x0 = np.array([0.17, tg, 1.0, 0.0, 1.0, 0.0])
        def model(th):
            p = dict(fixed); p.update(rprs=th[0], tmid=th[1], a1=1.0, a2=0.0)
            tr = transit_model(t, am, p)
            a1 = np.where(isV, th[4], th[2]); a2 = np.where(isV, th[5], th[3])
            return a1 * tr * np.exp(a2 * am)
    from scipy.optimize import least_squares
    sol = least_squares(lambda th: (model(th) - f) / e, x0, bounds=(lo, hi), method="trf", max_nfev=3000)
    x0 = sol.x
    def log_prob(th):
        if np.any(th < lo) or np.any(th > hi):
            return -np.inf
        m = model(th)
        return -0.5 * np.sum(((m - f) / e) ** 2) if np.all(np.isfinite(m)) else -np.inf
    rng = np.random.default_rng(0)
    p0 = np.clip(x0[None, :] + np.maximum((hi - lo) * 1e-3, 1e-6)[None, :] * rng.standard_normal((NW, len(names))), lo, hi)
    chain = base.run_mcmc_chain(log_prob, p0, NW, NS, NB, rng_seed=seed)
    flat = chain.reshape(-1, chain.shape[-1])
    med = np.median(flat, axis=0); q = np.percentile(flat, [16, 84], axis=0)
    err = 0.5 * (q[1] - q[0])
    resid = f - model(med)
    out = {n: float(med[i]) for i, n in enumerate(names)}
    out.update({n + "_err": float(err[i]) for i, n in enumerate(names)})
    out["tmid_err_min"] = float(err[1] * 1440); out["rms"] = float(np.std(resid))
    return out


def scintillation(am, exptime, D_cm=30.0, h_m=101.0):
    """Young (1967) 근사: sigma = 0.09 D^-2/3 X^1.75 exp(-h/8000) (2 t)^-1/2"""
    return 0.09 * D_cm ** (-2.0 / 3.0) * am ** 1.75 * np.exp(-h_m / 8000.0) / np.sqrt(2.0 * exptime)


def main():
    out = {}
    for date, cfg in base.EPOCHS.items():
        print(f"===== {date} =====", flush=True)
        df, t, f, e, am = base.load_epoch(cfg["folder"])
        band = df["filter"].to_numpy(str)
        tg = cfg["tmid_guess"]
        rec = {}
        b0 = quick(t, f, e, am, tg); rec["baseline"] = {k: v for k, v in b0.items() if k != "resid"}
        print(f"  baseline Rp/Rs={b0['rprs']:.4f}±{b0['rprs_err']:.4f}  Tmid_err={b0['tmid_err_min']:.1f} min  RMS={b0['rms']:.4f}", flush=True)
        # (a) 기하 섭동
        for lab, dars, dinc in [("ars+", D_ARS, 0), ("ars-", -D_ARS, 0), ("inc+", 0, D_INC), ("inc-", 0, -D_INC)]:
            base.PRIOR_FIXED["ars"] = 7.38 + dars; base.PRIOR_FIXED["inc"] = 85.35 + dinc
            r = quick(t, f, e, am, tg); base.PRIOR_FIXED["ars"] = 7.38; base.PRIOR_FIXED["inc"] = 85.35
            rec[f"geom_{lab}"] = dict(rprs=r["rprs"], d_rprs=r["rprs"] - b0["rprs"], d_tmid_min=(r["tmid"] - b0["tmid"]) * 1440)
            print(f"  {lab}: dRp/Rs={r['rprs']-b0['rprs']:+.4f}  dTmid={(r['tmid']-b0['tmid'])*1440:+.2f} min", flush=True)
        # (b) LD swap
        r = quick(t, f, e, am, tg, ld=LD_V)
        rec["ld_V"] = dict(rprs=r["rprs"], d_rprs=r["rprs"] - b0["rprs"], d_tmid_min=(r["tmid"] - b0["tmid"]) * 1440)
        print(f"  LD(V): dRp/Rs={r['rprs']-b0['rprs']:+.4f}", flush=True)
        # (c) linear trend
        r = custom_fit(t, f, e, am, tg, band, "linear")
        rec["linear_trend"] = dict(rprs=r["rprs"], rprs_err=r["rprs_err"], d_rprs=r["rprs"] - b0["rprs"], d_tmid_min=(r["tmid"] - b0["tmid"]) * 1440, rms=r["rms"])
        print(f"  linear: Rp/Rs={r['rprs']:.4f}±{r['rprs_err']:.4f} dRp/Rs={r['rprs']-b0['rprs']:+.4f} dTmid={(r['tmid']-b0['tmid'])*1440:+.2f} min RMS={r['rms']:.4f}", flush=True)
        # (d) per-band trend
        r = custom_fit(t, f, e, am, tg, band, "perband")
        rec["perband_trend"] = dict(rprs=r["rprs"], rprs_err=r["rprs_err"], d_rprs=r["rprs"] - b0["rprs"], d_tmid_min=(r["tmid"] - b0["tmid"]) * 1440,
                                    a2R=r["a2R"], a2V=r["a2V"], rms=r["rms"])
        print(f"  perband: Rp/Rs={r['rprs']:.4f}±{r['rprs_err']:.4f} dRp/Rs={r['rprs']-b0['rprs']:+.4f} dTmid={(r['tmid']-b0['tmid'])*1440:+.2f} min a2R={r['a2R']:+.4f} a2V={r['a2V']:+.4f} RMS={r['rms']:.4f}", flush=True)
        # (e) 잡음 예산
        snr = df["target_snr"].to_numpy(float); ex = df["exptime"].to_numpy(float)
        sc = scintillation(am, ex)
        rec["noise"] = dict(median_point_err=float(np.median(e)), rms_resid=b0["rms"], median_photon=float(np.median(1.0 / snr)),
                            median_scint=float(np.median(sc)), max_scint=float(np.max(sc)),
                            rms_R=float(np.std(b0["resid"][band == "R"])), rms_V=float(np.std(b0["resid"][band == "V"])))
        print(f"  noise: point_err={np.median(e):.4f} rms={b0['rms']:.4f} photon(1/SNR)={np.median(1/snr):.4f} scint med/max={np.median(sc):.4f}/{np.max(sc):.4f}", flush=True)
        out[date] = rec
    json.dump(out, open(base.OUT / "rev1_sensitivity_checks.json", "w"), indent=1)
    print("saved", base.OUT / "rev1_sensitivity_checks.json")


if __name__ == "__main__":
    main()
