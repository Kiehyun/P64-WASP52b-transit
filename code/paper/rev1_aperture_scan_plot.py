# -*- coding: utf-8 -*-
"""
rev1_aperture_scan_plot.py — 조리개 스캔 그림만 재생성(적합 재실행 없음).

results/ 또는 output/rev1_analysis/rev1_aperture_scan_{epoch}.csv 를 읽어 그린다.
스케일 정책(2026-08-26 확정): 상단 Rp/Rs 행은 두 회차 공통 y-범위(비교 왜곡 방지),
하단 RMS 행은 밤별 독립 y-범위(밤 간 수준 차 3배 — 통일하면 반경 의존 구조가 눌림).
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import rev1_definitive_fit as base
from rev1_aperture_scan import NOMINAL


def main():
    results = {}
    for date in base.EPOCHS:
        results[date] = pd.read_csv(base.stored(f"rev1_aperture_scan_{date}.csv"))

    # 상단 공통 y-범위: 두 회차 고정 반경 점들의 (값±오차) 전체를 덮도록
    lo, hi = [], []
    for res in results.values():
        fx = res[np.isfinite(res["r_px"])]
        lo.append(float((fx["rprs"] - fx["rprs_err"]).min()))
        hi.append(float((fx["rprs"] + fx["rprs_err"]).max()))
    pad = 0.02 * (max(hi) - min(lo))
    ylim_top = (min(lo) - pad, max(hi) + pad)

    fig, axes = plt.subplots(2, 2, figsize=(9, 6), sharex="col")
    for c, (date, res) in enumerate(results.items()):
        fx = res[np.isfinite(res["r_px"])]
        ax = axes[0, c]
        ax.errorbar(fx["r_px"], fx["rprs"], yerr=fx["rprs_err"], fmt="o-",
                    color="k", ms=4, lw=1, capsize=2)
        ax.axhline(0.1646, color="0.4", ls="--", lw=1)
        ax.text(0.98, 0.04, "literature 0.1646", transform=ax.transAxes,
                ha="right", va="bottom", fontsize=8, color="0.35")
        ax.axvline(NOMINAL[date], color="0.6", ls=":", lw=1)
        ax.set_ylim(*ylim_top)          # ★ 두 회차 공통 스케일
        ax.set_title(f"UT {date}", fontsize=10)
        if c == 0:
            ax.set_ylabel(r"$R_{\rm p}/R_{\rm s}$")
        # 공통 스케일이라도 틱 레이블은 두 패널 모두 표시(2026-08-26 사용자 지시)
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
    print("saved ->", base.IMAGES / "fig_wasp52b_aperture_scan.pdf",
          "| top ylim:", tuple(round(v, 3) for v in ylim_top))


if __name__ == "__main__":
    main()
