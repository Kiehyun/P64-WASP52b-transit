# -*- coding: utf-8 -*-
"""
rev1_secondary_checks.py — 1차 심사 대응 2차 검증 묶음.

  1) 밴드별(R/V) 재적합 — 새(2026-08) 측광 기준, 밴드별 주연감광     [심사위원2-5]
  2) 민감도: 고-대기질량 컷(X<=2.5), 4sigma 잔차 클립 재적합          [심사위원1-4]
  3) 합성 트랜짓 주입-회수(광도곡선 수준, 적합·추세분리 단계 검증)    [심사위원2-3]
  4) Table 2 갱신용 관측 통계(총 프레임, 케이던스, 대기질량 범위,
     비교성 수, 시상-대기질량 상관)                                   [심사위원1-9]

실행: rev1_definitive_fit.py(정본) 실행 후에 돌린다.
결과: output/rev1_analysis/rev1_secondary_checks.json
"""
import json
import numpy as np
import pandas as pd

import rev1_definitive_fit as base
from _transit_model import transit_model  # noqa: F401 (base 가 sys.path 설정)

LD = {"R": (0.5240242017566547, 0.18416815925236754),
      "V": (0.6556409126662263, 0.12273576005041494)}

NW, NS, NB = 16, 6000, 2000  # 2차 검증용 체인 길이


def quick_fit(t, f, e, am, tmid_guess, ld=None, seed=42):
    chain, names, build_p, _ = base.fit_epoch(t, f, e, am, tmid_guess,
                                              nwalkers=NW, nsteps=NS, nburn=NB,
                                              seed=seed, ld=ld)
    params, errors, model, resid, stats = base.summarize(chain, names, build_p,
                                                         t, f, e, am)
    return params, errors, model, stats


def main():
    out = {}
    for date, cfg in base.EPOCHS.items():
        df, t, flux, ferr, am = base.load_epoch(cfg["folder"])
        tg = cfg["tmid_guess"]
        rec = {}

        # ---- 4) Table 2 갱신 통계 --------------------------------------
        raw = pd.read_csv(base.DATA / cfg["folder"] / "Phot_PS1" /
                          "WASP-52b_lightcurve_ensemble.csv")
        filt_all = raw["filter"].astype(str).str.strip()
        d = df.sort_values("bjd_tdb")
        cad = float(np.median(np.diff(d["bjd_tdb"].to_numpy(float))) * 86400)
        fw = d["qc_median_fwhm"].astype(float).to_numpy()
        rec["table2"] = dict(
            frames_total={b: int((filt_all == b).sum()) for b in ("R", "V")},
            frames_fit={b: int((d["filter"].astype(str).str.strip() == b).sum())
                        for b in ("R", "V")},
            cadence_s=round(cad, 0),
            time_on_sky_h=round(float((t.max() - t.min()) * 24), 1),
            airmass=[round(float(am.min()), 2), round(float(am.max()), 2)],
            ncomp_med={b: float(d[d["filter"].astype(str).str.strip() == b]["n_comp"].median())
                       for b in ("R", "V")},
            ncomp_ens_med={b: float(d[d["filter"].astype(str).str.strip() == b]
                                    ["n_comp_ensemble"].median()) for b in ("R", "V")},
            peak_med=float(d["target_peak_adu"].median()),
            peak_max=float(d["target_peak_adu"].max()),
            fwhm_airmass_pearson_r=float(np.corrcoef(fw, am)[0, 1]),
        )

        # ---- 1) 밴드별 재적합 -------------------------------------------
        rec["per_band"] = {}
        for b in ("R", "V"):
            sel = (df["filter"].astype(str).str.strip() == b).to_numpy()
            tb, ab = t[sel], am[sel]
            fb = df.loc[sel, "rel_flux"].to_numpy(float)
            eb = df.loc[sel, "rel_flux_err"].to_numpy(float)
            m = float(np.nanmedian(fb))
            fb, eb = fb / m, eb / m
            p, er, _, st = quick_fit(tb, fb, eb, ab, tg, ld=LD[b])
            rec["per_band"][b] = dict(
                n=int(sel.sum()), rprs=p["rprs"], rprs_err=er["rprs"],
                tmid=p["tmid"], tmid_err_min=er["tmid"] * 1440,
                delta_bic=st["delta_bic"], rms=st["rms"])

        # ---- 2) 민감도: X<=2.5 컷 / 4sigma 잔차 클립 ---------------------
        p0, e0, model0, st0 = quick_fit(t, flux, ferr, am, tg)
        sens = {}
        selx = am <= 2.5
        if selx.sum() < len(t):
            p1, e1, _, st1 = quick_fit(t[selx], flux[selx], ferr[selx], am[selx], tg)
            sens["airmass_cut"] = dict(
                n_removed=int((~selx).sum()), rprs=p1["rprs"], rprs_err=e1["rprs"],
                d_rprs=p1["rprs"] - p0["rprs"],
                d_tmid_s=(p1["tmid"] - p0["tmid"]) * 86400, delta_bic=st1["delta_bic"])
        resid0 = flux - model0
        med = float(np.median(resid0))
        mad = 1.4826 * float(np.median(np.abs(resid0 - med)))
        keep = np.abs(resid0 - med) <= 4.0 * mad
        if 0 < (~keep).sum() < len(t):
            p2, e2, _, st2 = quick_fit(t[keep], flux[keep], ferr[keep], am[keep], tg)
            sens["clip4sigma"] = dict(
                n_removed=int((~keep).sum()), rprs=p2["rprs"], rprs_err=e2["rprs"],
                d_rprs=p2["rprs"] - p0["rprs"],
                d_tmid_s=(p2["tmid"] - p0["tmid"]) * 86400, delta_bic=st2["delta_bic"])
        rec["sensitivity"] = sens
        rec["reference_fit"] = dict(rprs=p0["rprs"], rprs_err=e0["rprs"],
                                    tmid=p0["tmid"], delta_bic=st0["delta_bic"])

        # ---- 3) 합성 트랜짓 주입-회수 (적합 단계 검증) --------------------
        # 관측 광도곡선에서 최적 트랜짓만 나눠 제거(잡음·대기추세는 그대로 보존)한 뒤
        # 알려진 깊이의 트랜짓을 다시 곱해 주입하고 동일 절차로 회수한다.
        p_tr = dict(base.PRIOR_FIXED)
        p_tr.update(rprs=p0["rprs"], tmid=p0["tmid"], a1=1.0, a2=0.0)
        transit_only = transit_model(t, np.zeros_like(t), p_tr)
        base_flux = flux / transit_only
        inj_rows = []
        for rp_in in (0.08, 0.1646, 0.30):
            p_in = dict(p_tr)
            p_in.update(rprs=rp_in)
            f_inj = base_flux * transit_model(t, np.zeros_like(t), p_in)
            pi, ei, _, sti = quick_fit(t, f_inj, ferr, am, tg)
            inj_rows.append(dict(injected=rp_in, recovered=pi["rprs"],
                                 recovered_err=ei["rprs"],
                                 bias=pi["rprs"] - rp_in,
                                 d_tmid_s=(pi["tmid"] - p0["tmid"]) * 86400,
                                 delta_bic=sti["delta_bic"]))
        rec["injection_recovery"] = inj_rows

        out[date] = rec
        print(f"===== {date} =====")
        print(json.dumps(rec, ensure_ascii=False, indent=1))

    with open(base.OUT / "rev1_secondary_checks.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("saved ->", base.OUT / "rev1_secondary_checks.json")


if __name__ == "__main__":
    main()
