#!/usr/bin/env python3
"""generate_fig_wasp52b_transits.py — 논문 Fig.1 (WASP-52b 트랜짓 2회차) 생성.

컬러판/흑백판을 모두 출력한다. 논문에는 흑백판(`_mono`)을 넣는다.

패널 구성(회차별 1열, 위→아래):
  (a) 정규화 상대플럭스 + 전체 최적합 모델  = a1 · transit(t) · exp(a2·X(t))
  (b) 대기추세 제거(detrended) 플럭스 + 순수 트랜짓 모델
      → 굽은 기준선이 대기추세 항이고, T_mid 는 순수 트랜짓의 ingress/egress 가
        정한다는 점을 시각적으로 분리해 보여준다.
  (c) O-C 잔차
  (d) 고도(좌축) / airmass(우축) — 남중 시각 표시.
      고도는 관측 중 남중해 시간에 대해 단조가 아니므로 상단 보조축이 아니라
      독립 패널로 넣는다.

입력:
  - 광도곡선 : results/WASP-52b/<folder>/Phot_PS1/WASP-52b_lightcurve_ensemble.csv
  - 적합 파라미터 : 같은 폴더의 logs/WASP-52b_transit_fit_stats.csv (a1, a2, u1, u2 포함)
  - 트랜짓 모델 : code/_transit_model.py 의 transit_model()

사용: python code/paper/generate_fig_wasp52b_transits.py   (-> output/figures/)
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt

from astropy.coordinates import (AltAz, EarthLocation, GeocentricTrueEcliptic,
                                 SkyCoord, get_body, get_sun)
from astropy.time import Time
import astropy.units as u

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # <repo>/code
from paths import RESULTS_DIR, OUTPUT_DIR  # noqa: E402
from _transit_model import transit_model  # noqa: E402

# Public repository: the light curves and fit tables are in results/WASP-52b/ (C3 / "WASP-52b" below).
# 공개 저장소: 광도곡선·적합표는 results/WASP-52b/ 에 있다.
C3 = RESULTS_DIR
OUT = OUTPUT_DIR / "figures"

# 관측지: 경기과학고 P64 (Code/instruments.toml 의 site.GSHS)
SITE = EarthLocation(lat=37.308889 * u.deg, lon=127.005 * u.deg, height=90 * u.m)
TARGET = SkyCoord("23h13m58.7576s", "+08d45m40.572s", frame="icrs")

FULL_W = 6.9  # 2단 조판 전폭(인치)
BIN_HR = 10.0 / 60.0

EPOCHS = [
    dict(date="2024-08-30", mjd=60552, label="UT 2024-08-30"),
    dict(date="2024-09-27", mjd=60580, label="UT 2024-09-27"),
]

# 계열 스타일: color / mono
STYLE = {
    "color": dict(pts="#c9c9c9", binc="#0072B2", model="#D55E00", alt="#009E73", ref="#bbbbbb"),
    "mono": dict(pts="#cccccc", binc="#000000", model="#000000", alt="#000000", ref="#bbbbbb"),
}

mpl.rcParams.update({
    "figure.dpi": 130, "savefig.dpi": 300,
    "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5, "legend.fontsize": 7.6,
    "axes.edgecolor": "#555555", "axes.linewidth": 0.8,
    "axes.grid": True, "grid.color": "#DDDDDD", "grid.linewidth": 0.5,
    "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False,
    "figure.facecolor": "white", "savefig.facecolor": "white",
    "axes.unicode_minus": False,
})

FOLDER = "WASP-52b_LIGHT_-_{date}_-_GSON300_STF-8300M_-_1bin"


def compute_moon(tmid_jd: float) -> dict:
    """트랜짓 중심시각의 월령(일)·조명비(%)·대상-달 각거리(deg)·달 고도(deg).

    월령·조명비는 지오센트릭 황경차/이각으로, 각거리·고도는 관측지 지평좌표(AltAz)에서
    일관되게 계산한다. (topocentric get_body(...).icrs 역변환은 astropy 7.x에서 프레임
    처리 버그로 잘못된 RA/Dec 를 주므로, 각거리는 반드시 AltAz 로 통일해 구한다.)
    """
    t = Time(tmid_jd, format="jd", scale="tdb")
    sg = get_sun(t)                       # 지오센트릭 태양
    mg = get_body("moon", t)              # 지오센트릭 달
    ecl = GeocentricTrueEcliptic(equinox=t)
    dlon = (mg.transform_to(ecl).lon.deg - sg.transform_to(ecl).lon.deg) % 360
    age = dlon / 360.0 * 29.530589        # 삭(0일) 기준 월령
    illum = (1 - np.cos(np.radians(sg.separation(mg).deg))) / 2  # 조명비(근사)

    aa = AltAz(obstime=t, location=SITE)
    mtop = get_body("moon", t, SITE)      # 관측지 기준 달(고도·각거리용)
    sep = TARGET.transform_to(aa).separation(mtop.transform_to(aa)).deg
    malt = mtop.transform_to(aa).alt.deg
    return dict(age=age, illum=illum * 100.0, sep=sep, alt=malt)


# 채택 적색잡음 팽창계수(표 3 과 동일; rev1_derived_numbers.json). 라벨의 σ_Tmid 를 표 3 과 일치시킨다.
ADOPTED_BETA = {"2024-08-30": 1.0, "2024-09-27": 1.5}


def load_epoch(date: str) -> dict:
    """한 회차의 광도곡선 + 적합 파라미터 + 고도/airmass 를 읽어 정리한다."""
    d = C3 / "WASP-52b" / FOLDER.format(date=date)
    lc = pd.read_csv(d / "Phot_PS1" / "WASP-52b_lightcurve_ensemble.csv")
    lc = lc[lc["qc_good"].astype(str).str.lower().isin(["true", "1", "1.0"])].copy()

    fs = pd.read_csv(d / "logs" / "WASP-52b_transit_fit_stats.csv").set_index("parameter")
    p = {k: float(fs.loc[k, "value"]) for k in fs.index}
    tmid_err_d = float(fs.loc["tmid", "error"])

    # 필터별로 중앙값 정규화 후 결합 (R+V 밴드결합 적합과 동일한 처리)
    lc["y"] = lc.groupby("filter")["rel_flux"].transform(lambda s: s / np.nanmedian(s))
    lc = lc.dropna(subset=["bjd_tdb", "y"]).sort_values("bjd_tdb")

    # 표시용 4σ(MAD) 이상치 클립 — 적합에는 영향 없고 축 범위만 안정화한다
    med = np.nanmedian(lc["y"])
    mad = 1.4826 * np.nanmedian(np.abs(lc["y"] - med))
    if mad > 0:
        lc = lc[np.abs(lc["y"] - med) < 4 * mad]

    t = lc["bjd_tdb"].to_numpy(float)
    y = lc["y"].to_numpy(float)
    # 프레임별 시상(측광 QC 의 중앙 FWHM, px). 고정 조리개(3.5×밤 중앙 FWHM)의 근거이자
    # 본 논문이 통제한 '시상 비례 조리개' 계통오차의 원인이라 함께 보인다.
    fwhm = (pd.to_numeric(lc["qc_median_fwhm"], errors="coerce").to_numpy(float)
            if "qc_median_fwhm" in lc.columns else np.full(len(lc), np.nan))

    aa = TARGET.transform_to(AltAz(obstime=Time(t, format="jd", scale="tdb"), location=SITE))
    alt = aa.alt.deg
    X = aa.secz.value

    # 적합된 모델을 관측 시각에서 재평가
    full = transit_model(t, X, p)          # a1 · transit · exp(a2·X)
    base = p["a1"] * np.exp(p["a2"] * X)   # 대기추세 항만
    pure = full / base                     # 순수 트랜짓

    # 모델 정규화 기준을 데이터와 맞춤(플롯 전용 스케일)
    scale = np.nanmedian(y) / np.nanmedian(full)
    full_s = full * scale
    resid = y - full_s
    detr = y / (base * scale)              # 대기추세 제거된 관측

    x = (t - p["tmid"]) * 24.0
    moon = compute_moon(p["tmid"])
    return dict(x=x, y=y, full=full_s, pure=pure, detr=detr, resid=resid,
                alt=alt, X=X, fwhm=fwhm, p=p, tmid_err_min=tmid_err_d * 24 * 60 * ADOPTED_BETA.get(date, 1.0),
                moon_age=moon["age"], moon_illum=moon["illum"],
                moon_sep=moon["sep"], moon_alt=moon["alt"])


def robust_ylim(y, pad=0.18):
    lo, hi = np.nanpercentile(y[np.isfinite(y)], [1.0, 99.0])
    m = (hi - lo) * pad + 1e-6
    return lo - m, hi + m


def binned(x, y, w=BIN_HR):
    """~10분 시간비닝 → (bx, by, be). 표준오차는 빈 내 표준편차/sqrt(n)."""
    edges = np.arange(x.min(), x.max() + w, w)
    idx = np.digitize(x, edges)
    bx, by, be = [], [], []
    for j in range(1, len(edges)):
        m = idx == j
        if m.sum() >= 2:
            bx.append(x[m].mean())
            by.append(np.median(y[m]))
            be.append(y[m].std(ddof=1) / np.sqrt(m.sum()))
    return np.array(bx), np.array(by), np.array(be)


def make_figure(eps: list[dict], style: str):
    S = STYLE[style]
    # 두 회차(열)의 가로·세로 스케일을 동일하게: x는 전 패널 공유(sharex=True),
    # y는 행 단위로 공유(sharey="row"). 각 행 y한계는 두 회차 robust 범위의 합집합으로 둔다.
    fig, axes = plt.subplots(5, 2, figsize=(FULL_W, 7.7), sharex=True, sharey="row",
                             gridspec_kw=dict(height_ratios=[3.0, 3.0, 1.5, 1.7, 1.5], hspace=0.12))

    def union_ylim(key):
        los, his = zip(*(robust_ylim(ep[key]) for ep in eps))
        return min(los), max(his)

    YLIM = {0: union_ylim("y"), 1: union_ylim("detr"), 2: union_ylim("resid")}
    try:
        YLIM[4] = union_ylim("fwhm")       # (e) FWHM 패널: 두 회차 공통 y범위
    except Exception:
        YLIM[4] = None
    xall = np.concatenate([ep["x"] for ep in eps])
    xpad = (xall.max() - xall.min()) * 0.02
    XLIM = (xall.min() - xpad, xall.max() + xpad)
    PANEL = ["(a)", "(b)", "(c)", "(d)", "(e)"]

    for c, (ep, meta) in enumerate(zip(eps, EPOCHS)):
        x, p = ep["x"], ep["p"]
        mo = np.argsort(x)
        first = c == 0

        # ---- (a) 관측 + 전체 모델 (트랜짓 × 대기추세) ----
        ax = axes[0][c]
        ax.axhline(1.0, color=S["ref"], lw=0.6, zorder=0)
        ax.scatter(x, ep["y"], s=5, color=S["pts"], alpha=0.7, linewidths=0, zorder=1,
                   label="unbinned" if first else None)
        bx, by, be = binned(x, ep["y"])
        ax.errorbar(bx, by, yerr=be, fmt="o", ms=3.6, color=S["binc"], ecolor=S["binc"],
                    elinewidth=0.8, capsize=0, ls="none", zorder=3,
                    label="10-min bins" if first else None)
        ax.plot(x[mo], ep["full"][mo], color=S["model"], lw=1.6, zorder=4,
                label=r"full model $a_1 T(t)\exp(a_2 X)$" if first else None)
        ax.set_ylim(*YLIM[0])
        # 제목의 시각은 적합된 중심시각 T_mid 를 MJD 로(정확값). tmid 는 BJD_TDB → MJD=BJD-2400000.5.
        mjd_tmid = p["tmid"] - 2400000.5
        ax.set_title(f"{meta['label']}  ($T_{{\\rm mid}}$ = MJD {mjd_tmid:.4f})\n"
                     rf"$R_{{\rm p}}/R_{{\rm s}}$={p['rprs']:.3f}, $a_2$={p['a2']:+.4f}, "
                     rf"$\sigma_{{T_{{\rm mid}}}}$={ep['tmid_err_min']:.1f} min" + "\n"
                     f"Moon {ep['moon_age']:.1f} d, {ep['moon_illum']:.0f}% illum., "
                     f"{ep['moon_sep']:.0f}° sep.", fontsize=8)
        if first:
            ax.set_ylabel("Relative flux")

        # ---- (b) 대기추세 제거 + 순수 트랜짓 모델 ----
        ax = axes[1][c]
        ax.axhline(1.0, color=S["ref"], lw=0.6, zorder=0)
        ax.scatter(x, ep["detr"], s=5, color=S["pts"], alpha=0.7, linewidths=0, zorder=1)
        bx, by, be = binned(x, ep["detr"])
        ax.errorbar(bx, by, yerr=be, fmt="o", ms=3.6, color=S["binc"], ecolor=S["binc"],
                    elinewidth=0.8, capsize=0, ls="none", zorder=3)
        ax.plot(x[mo], ep["pure"][mo], color=S["model"], lw=1.6, zorder=4,
                label="transit model only" if first else None)
        # T_mid 와 그 오차
        ax.axvline(0.0, color=S["model"], lw=0.7, ls="--", zorder=2,
                   label=r"$T_{\rm mid}$" if first else None)
        e = ep["tmid_err_min"] / 60.0
        ax.axvspan(-e, e, color=S["model"], alpha=0.12, lw=0, zorder=1)
        ax.set_ylim(*YLIM[1])
        if first:
            ax.set_ylabel("Detrended flux")
            ax.legend(loc="lower left", ncol=1)

        # ---- (c) O-C ----
        ax = axes[2][c]
        ax.axhline(0.0, color=S["model"], lw=0.9, zorder=2)
        ax.scatter(x, ep["resid"], s=4, color=S["pts"], alpha=0.7, linewidths=0)
        bx, by, be = binned(x, ep["resid"])
        ax.errorbar(bx, by, yerr=be, fmt="o", ms=3.0, color=S["binc"], ecolor=S["binc"],
                    elinewidth=0.7, capsize=0, ls="none")
        ax.set_ylim(*YLIM[2])
        if first:
            ax.set_ylabel(r"$O-C$")

        # ---- (d) 고도 / airmass ----
        ax = axes[3][c]
        ax.plot(x[mo], ep["alt"][mo], color=S["alt"], lw=1.5,
                ls="-" if style == "color" else "-")
        k = int(np.argmax(ep["alt"]))
        ax.axvline(x[k], color=S["alt"], lw=0.7, ls=":")
        ax.annotate(f"culmination\n{x[k]:+.1f} hr", xy=(x[k], ep["alt"][k]),
                    xytext=(3, -2), textcoords="offset points", fontsize=6.4,
                    va="top", ha="left", color=S["alt"])
        if first:
            ax.set_ylabel("Altitude (deg)")
        ax.set_ylim(10, 72)

        # 우축: airmass (고도의 함수이므로 단조 대응 — 축 변환으로 안전)
        # 우축 airmass 눈금은 오른쪽 열에만 — 왼쪽 열에 붙이면 옆 패널 축과 겹친다
        axr = ax.twinx()
        axr.set_ylim(ax.get_ylim())
        ticks = [15, 20, 30, 40, 60]
        axr.set_yticks(ticks)
        axr.spines["top"].set_visible(False)
        axr.grid(False)
        if c == 1:
            axr.set_yticklabels([f"{1/np.sin(np.radians(a)):.2f}" for a in ticks], fontsize=7)
            axr.set_ylabel("Airmass $X$", fontsize=8.5)
        else:
            axr.set_yticks([])

        # ---- (e) 프레임별 시상 FWHM(t) ----
        # 고정 조리개(3.5×밤 중앙 FWHM)의 근거이자, 본 논문이 통제한 '시상 비례 조리개'
        # 계통오차의 원천. 밤새 시상이 어떻게 변했는지(남중 부근 최소 등)를 함께 보인다.
        ax = axes[4][c]
        xf, fw = ep["x"], ep["fwhm"]
        mfw = np.isfinite(fw)
        if mfw.any():
            ax.scatter(xf[mfw], fw[mfw], s=5, color=S["pts"], alpha=0.8, linewidths=0,
                       zorder=1)
            bxf, byf, bef = binned(xf[mfw], fw[mfw])
            ax.errorbar(bxf, byf, yerr=bef, fmt="o", ms=3.2, color=S["binc"],
                        ecolor=S["binc"], elinewidth=0.7, capsize=0, ls="none", zorder=3)
            medfw = float(np.nanmedian(fw[mfw]))
            ax.axhline(medfw, color=S["ref"], lw=0.8, ls="--", zorder=0)
            ax.annotate(f"median {medfw:.1f} px", xy=(0.98, 0.92),
                        xycoords="axes fraction", ha="right", va="top",
                        fontsize=6.4, color="0.4")
        if YLIM.get(4):
            ax.set_ylim(*YLIM[4])
        ax.set_xlabel("Hours from mid-transit")
        if first:
            ax.set_ylabel("FWHM (pix)")

        for r in range(5):
            axes[r][c].tick_params(labelsize=7.4)

    # 패널 식별자 (a)–(e): 각 행 왼쪽 열 좌상단에 오버레이 (캡션의 (a)–(e)와 대응)
    for r in range(5):
        axes[r][0].text(0.018, 0.94, PANEL[r], transform=axes[r][0].transAxes,
                        fontsize=9, fontweight="bold", va="top", ha="left", zorder=6,
                        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none",
                                  alpha=0.7))
    # 두 열의 가로축 범위 통일 (sharex=True 이므로 한 번만 설정)
    axes[0][0].set_xlim(*XLIM)

    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.005))
    fig.tight_layout(rect=[0, 0.025, 1, 1])
    return fig


def main():
    eps = [load_epoch(e["date"]) for e in EPOCHS]
    for e, meta in zip(eps, EPOCHS):
        print(f"{meta['date']}: n={len(e['x'])}, a1={e['p']['a1']:.4f}, a2={e['p']['a2']:+.5f}, "
              f"alt {e['alt'].min():.1f}-{e['alt'].max():.1f} deg, X {e['X'].min():.2f}-{e['X'].max():.2f}, "
              f"baseline swing={100*(1-np.exp(e['p']['a2']*(e['X'].max()-e['X'].min()))):.1f}%")
    OUT.mkdir(parents=True, exist_ok=True)
    for style in ("color", "mono"):
        fig = make_figure(eps, style)
        for ext in ("pdf", "png"):
            f = OUT / f"fig_wasp52b_transits_{style}.{ext}"
            fig.savefig(f, bbox_inches="tight")
            print("wrote", f)
        plt.close(fig)


if __name__ == "__main__":
    main()
