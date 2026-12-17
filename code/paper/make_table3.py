# -*- coding: utf-8 -*-
"""
make_table3.py — Table 3 of the paper (transit parameters) from the stored fit results
                 논문 표 3(트랜짓 파라미터)을 저장된 적합 결과에서 다시 계산한다

English
-------
Reads results/rev1_analysis/rev1_definitive_fit.json (written by rev1_definitive_fit.py) and
applies the steps described in the paper (Section 2, red noise; Table 3 note):
  * beta = mean of the binned-RMS ratio over the 10-30 min bins, rounded UP to the next 0.1,
    never below 1 (paper: beta = 1.0 and 1.5);
  * every R_p/R_s and T_mid uncertainty = formal posterior error x beta;
  * inverse-variance weighted mean of R_p/R_s and its distance from the literature value 0.1646;
  * O-C against the discovery ephemeris (Hebrard et al. 2013; P = 1.7497798 d,
    T0 = 2455793.68218 BJD_TDB) and the ExoClock ephemeris (P = 1.749781004 d,
    T0 = 2457058.773584 BJD_TDB), both quoted in the paper.
Prints the table and compares it with results/rev1_analysis/rev1_derived_numbers.json,
the file of derived numbers kept with the manuscript (the script that wrote that file
was not kept; this script re-derives the same quantities).
Writes output/rev1_analysis/table3_recomputed.json.

한국어
------
rev1_definitive_fit.json 에 논문 본문의 규칙(10–30분 비닝 β 평균을 0.1 단위로 올림, 최소 1; 오차 × β;
역분산 가중평균; 발견·ExoClock 에페메리스 O−C)을 적용해 표 3 을 다시 만들고,
원고와 함께 보관된 rev1_derived_numbers.json(만든 스크립트는 남아 있지 않음)과 비교한다.

Run / 실행:  python code/paper/make_table3.py
"""
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # <repo>/code
from paths import RESULTS_DIR, output_dir  # noqa: E402

RPRS_LIT = 0.1646
P_DISC, T0_DISC = 1.7497798, 2455793.68218          # Hebrard et al. 2013, BJD_TDB (paper Table 3 note)
P_EXO, T0_EXO = 1.749781004, 2457058.773584         # ExoClock (paper Table 3 note)


def adopted_beta(curve):
    vals = [r["beta"] for r in curve if 10 <= r["bin_min"] <= 30]
    mean = sum(vals) / len(vals)
    return max(1.0, math.ceil(round(mean * 10, 9)) / 10), mean


def main():
    fit = json.loads((RESULTS_DIR / "rev1_analysis" / "rev1_definitive_fit.json").read_text(encoding="utf-8"))
    out = {}
    w_sum = wr_sum = 0.0
    for date, r in fit.items():
        beta, mean_beta = adopted_beta(r["beta_curve"])
        err = r["rprs_err"] * beta
        tmid_err = r["tmid_err_min"] * beta
        e_disc = round((r["tmid"] - T0_DISC) / P_DISC)
        e_exo = round((r["tmid"] - T0_EXO) / P_EXO)
        out[date] = dict(
            n=r["n"], rprs=r["rprs"], err=err, beta=beta, mean_beta=mean_beta,
            depth=100 * r["rprs"] ** 2, tmid=r["tmid"], tmid_err=tmid_err,
            E_disc=e_disc, oc_disc=(r["tmid"] - (T0_DISC + e_disc * P_DISC)) * 1440.0,
            E_exo=e_exo, oc_exo=(r["tmid"] - (T0_EXO + e_exo * P_EXO)) * 1440.0,
            dbic=r["delta_bic"], rms=r["rms"])
        w_sum += 1 / err ** 2
        wr_sum += r["rprs"] / err ** 2
    wm, wm_err = wr_sum / w_sum, w_sum ** -0.5
    out["weighted_mean"] = dict(rprs=wm, err=wm_err, lit_sig=abs(wm - RPRS_LIT) / wm_err)

    print("Table 3 (recomputed) / 표 3 재계산")
    print(f"{'Date':<11}{'n':>5}{'Rp/Rs':>16}{'Depth%':>8}{'sTmid':>7}{'E':>6}{'O-C':>14}{'O-C_ExoClock':>15}{'dBIC':>7}")
    for date, r in out.items():
        if date == "weighted_mean":
            continue
        print(f"{date:<11}{r['n']:>5}{r['rprs']:>9.3f}±{r['err']:.3f}{r['depth']:>8.2f}{r['tmid_err']:>7.1f}"
              f"{r['E_disc']:>6}{r['oc_disc']:>+8.1f}±{r['tmid_err']:<5.1f}{r['oc_exo']:>+9.1f}±{r['tmid_err']:<5.1f}"
              f"{r['dbic']:>7.1f}   (beta={r['beta']:.1f}, mean 10-30 min {r['mean_beta']:.3f})")
    w = out["weighted_mean"]
    print(f"Weighted mean Rp/Rs = {w['rprs']:.3f} ± {w['err']:.3f}  ({w['lit_sig']:.1f} sigma from {RPRS_LIT})")

    ref_p = RESULTS_DIR / "rev1_analysis" / "rev1_derived_numbers.json"
    ref = json.loads(ref_p.read_text(encoding="utf-8"))
    worst = 0.0
    for date, r in out.items():
        for k, v in r.items():
            if k in ref.get(date, {}) and isinstance(v, (int, float)):
                d = abs(v - ref[date][k])
                worst = max(worst, d / max(abs(ref[date][k]), 1e-12))
                if d > 1e-9 * max(1.0, abs(ref[date][k])):
                    print(f"  DIFF {date}.{k}: recomputed {v!r} vs stored {ref[date][k]!r}")
    print(f"compared with {ref_p.name}: largest relative difference {worst:.2e}")
    dst = output_dir("rev1_analysis") / "table3_recomputed.json"
    dst.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("saved ->", dst)


if __name__ == "__main__":
    main()
