#!/usr/bin/env python3
"""plot_fits_field.py — 보정된 FITS 한 장을 흑백 필드 이미지로 디스플레이한다.

용도: 논문용 finder chart(관측 대상 필드 이미지). WCS(RA---TAN-SIP) 헤더를 이용해
  - 축을 RA/Dec 로 투영하고,
  - 대상별(WASP-52)과 차등측광에 쓴 비교성(PS1 ensemble)을 태깅하며,
  - N/E 나침반과 스케일바를 얹는다.
이미지는 흑백(그레이스케일)으로, 마커/축만 (옵션으로) 색을 준다.

★ 재사용·수정 편의: 맨 위 CONFIG 블록의 상수만 바꾸면 스타일 대부분을 조정할 수 있다.
  좌표·프레임 선택 로직은 그대로 두고 색·크기·스트레치·스케일바 길이 등을 여기서 만진다.

── 실행 (parks_Phot / parks_EXOPlanet 환경) ─────────────────────────────────────
  # (1) 한 회차 폴더에서 최고 시상 프레임 자동 선택 → 흑백 필드 이미지
  python plot_fits_field.py --epoch 2024-08-30
  # (2) FITS 파일을 직접 지정
  python plot_fits_field.py /path/to/frame.fit --out out.png
  # (3) 논문용 2패널(두 회차 나란히) 흑백 PDF/PNG 를 images/ 에 생성
  python plot_fits_field.py --paper

입력(자동 탐색):
  - 보정 프레임 : <epoch>/reduced_nightsky/<frame>.fit  (없으면 Good_fits/ → reduced/)
  - 프레임 선택 : <epoch>/Phot_PS1/WASP-52b_lightcurve_ensemble.csv (qc_good & 비포화 & 최소 FWHM)
  - 대상 좌표   : <epoch>/Phot_PS1/<frame>_phot.csv 의 is_target 행 (없으면 TARGET_RADEC 상수)
  - 비교성 좌표 : <epoch>/Phot_PS1/comparison_star_selection.csv 의 selected==True
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt

from astropy.io import fits
from astropy.time import Time
from astropy.wcs import WCS
from astropy.wcs.utils import proj_plane_pixel_scales
import astropy.units as u

# ════════════════════════════════════════════════════════════════════════════
#  CONFIG — 여기만 고치면 대부분의 스타일이 바뀝니다.
# ════════════════════════════════════════════════════════════════════════════
NORTH_UP    = True          # True 면 reproject 로 북쪽 위·동쪽 왼쪽(관례) 정렬. False 면 원 검출기 방향
CMAP        = "gray_r"      # 흑백. "gray_r"=흰 배경·검은 별(인쇄용), "gray"=검은 하늘·흰 별
STRETCH     = "asinh"       # "asinh" | "log" | "linear"  (밝기 스트레치)
ASINH_A     = 0.30          # asinh 스트레치 세기(작을수록 어두운 별 강조)
INTERVAL    = "zscale"      # 밝기 범위 산정: "zscale"(DS9 스크린 스트레치) | "percentile"
ZSCALE_CONTRAST = 0.10      # zscale 대비(작을수록 어두운 별까지 드러남). DS9 기본 0.25
INTERVAL_PCT = (0.5, 99.5)  # INTERVAL="percentile" 일 때의 하한/상한 백분위

TARGET_COLOR = "#d62728"    # 대상 마커/라벨 색 (흑백만 원하면 "black")
COMP_COLOR   = "#1f77b4"    # 비교성 마커 색   (흑백만 원하면 "0.30")
TARGET_R_PIX = 46           # 대상 원 반지름(px)
COMP_R_PIX   = 26           # 비교성 원 반지름(px)
TARGET_LABEL = "WASP-52"    # 대상 라벨 문자열
LABEL_COMPS  = False        # True 면 비교성에 C1,C2,... 번호를 붙임(별 많으면 지저분)
SHOW_COMP_COUNT = False     # True 면 범례에 비교성 개수(N=..) 표시. Table 2와 정의가 달라 기본 off

AXIS_COLOR   = "black"      # RA/Dec 축·눈금 색 (이미지 밖 흰 여백이라 항상 검정)
ANNOT_COLOR  = "black"      # 이미지 위 주석(나침반·스케일바) 색. 검은 하늘(CMAP="gray")이면 "white" 로
GRID         = True         # 좌표 격자
SCALEBAR_ARCMIN = 1.0       # 스케일바 길이(arcmin)
COMPASS_ARCMIN  = 1.5       # 나침반 화살표 길이(arcmin)
SHOW_COMPASS    = True
SHOW_SCALEBAR   = True
SHOW_LEGEND     = True       # 범례 표시. 완전 흑백(마커도 무채색)판에선 False 로 두고 캡션으로 설명

DPI = 300
# ════════════════════════════════════════════════════════════════════════════

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # <repo>/code
from paths import OUTPUT_DIR  # noqa: E402
IMG_OUT = OUTPUT_DIR / "figures"

# Data root with the calibrated frames: environment variable ASTRO_DATA_DIR (no default).
# 보정 프레임이 있는 데이터 루트: 환경변수 ASTRO_DATA_DIR(기본값 없음).
import os
BASE = Path(os.environ.get("ASTRO_DATA_DIR", "ASTRO_DATA_DIR-not-set"))
C3 = BASE / "C3-EXO" / "WASP-52b"
EPOCH_DIR = "WASP-52b_LIGHT_-_{date}_-_GSON300_STF-8300M_-_1bin"

# 대상 좌표 폴백(phot csv 의 is_target 행을 우선 사용).  23h13m58.76s +08d45m40.6s
TARGET_RADEC = (348.494823, 8.761270)

EPOCHS = ["2024-08-30", "2024-09-27"]


# ── 데이터 준비 ─────────────────────────────────────────────────────────────
def pick_best_frame(epoch_dir: Path) -> str:
    """ensemble csv 에서 qc_good & 비포화 & 최소 FWHM(=최고 시상) 프레임명을 고른다."""
    csv = epoch_dir / "Phot_PS1" / "WASP-52b_lightcurve_ensemble.csv"
    df = pd.read_csv(csv)
    good = df[df["qc_good"].astype(str).str.lower().isin(["true", "1", "1.0"])].copy()
    if "target_saturated" in good.columns:
        good = good[~good["target_saturated"].astype(str).str.lower().isin(["true", "1", "1.0"])]
    good["fwhm"] = pd.to_numeric(good["qc_median_fwhm"], errors="coerce")
    row = good.loc[good["fwhm"].idxmin()]
    print(f"  best frame: {row['filename']}  (filter {row['filter']}, "
          f"FWHM {row['fwhm']:.2f} px, SNR {row.get('target_snr', float('nan')):.0f}, "
          f"peak {row.get('target_peak_adu', float('nan')):.0f} ADU)")
    return str(row["filename"])


def resolve_fits(epoch_dir: Path, frame: str) -> Path:
    """보정본 우선순위: reduced_nightsky → Good_fits → reduced."""
    for sub in ("reduced_nightsky", "Good_fits", "reduced"):
        p = epoch_dir / sub / frame
        if p.exists():
            return p
    raise FileNotFoundError(f"calibrated frame not found for {frame} under {epoch_dir}")


def load_target_radec(epoch_dir: Path, frame: str) -> tuple[float, float]:
    """<frame>_phot.csv 의 is_target 행에서 대상 RA/Dec 를 읽는다(없으면 상수)."""
    pc = epoch_dir / "Phot_PS1" / (Path(frame).stem + "_phot.csv")
    if pc.exists():
        df = pd.read_csv(pc)
        t = df[df["is_target"].astype(str).str.lower().isin(["true", "1", "1.0"])]
        if len(t):
            return float(t.iloc[0]["RAJ2000"]), float(t.iloc[0]["DEJ2000"])
    return TARGET_RADEC


def load_comps(epoch_dir: Path) -> np.ndarray:
    """comparison_star_selection.csv 에서 selected==True 비교성 RA/Dec 배열(N,2)."""
    csv = epoch_dir / "Phot_PS1" / "comparison_star_selection.csv"
    if not csv.exists():
        return np.empty((0, 2))
    df = pd.read_csv(csv)
    sel = df[df["selected"].astype(str).str.lower().isin(["true", "1", "1.0"])]
    sel = sel.dropna(subset=["RAJ2000", "DEJ2000"])
    return sel[["RAJ2000", "DEJ2000"]].to_numpy(float)


# ── 표시 헬퍼 ───────────────────────────────────────────────────────────────
def make_norm(data: np.ndarray):
    from astropy.visualization import (ImageNormalize, AsinhStretch, LogStretch,
                                       LinearStretch, ZScaleInterval)
    finite = data[np.isfinite(data)]
    if INTERVAL == "zscale":
        lo, hi = ZScaleInterval(contrast=ZSCALE_CONTRAST).get_limits(finite)
    else:
        lo, hi = np.nanpercentile(finite, INTERVAL_PCT)
    stretch = {"asinh": AsinhStretch(a=ASINH_A), "log": LogStretch(),
               "linear": LinearStretch()}[STRETCH]
    return ImageNormalize(vmin=lo, vmax=hi, stretch=stretch)


def draw_compass(ax, wcs: WCS, W: int, H: int):
    """왼쪽 아래에 N/E 나침반(WCS 기준)."""
    x0, y0 = 0.13 * W, 0.13 * H
    ra0, dec0 = wcs.all_pix2world([[x0, y0]], 0)[0]
    d = COMPASS_ARCMIN / 60.0
    xn, yn = wcs.all_world2pix([[ra0, dec0 + d]], 0)[0]                     # North: +Dec
    xe, ye = wcs.all_world2pix([[ra0 + d / np.cos(np.radians(dec0)), dec0]], 0)[0]  # East: +RA
    for (xt, yt), lab in (((xn, yn), "N"), ((xe, ye), "E")):
        ax.annotate("", xy=(xt, yt), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle="-|>", color=ANNOT_COLOR, lw=1.4))
        ax.text(xt + (xt - x0) * 0.18, yt + (yt - y0) * 0.18, lab, color=ANNOT_COLOR,
                fontsize=9, ha="center", va="center", fontweight="bold")


def draw_scalebar(ax, wcs: WCS, W: int, H: int):
    """오른쪽 아래에 스케일바(arcmin)."""
    pixscale = np.mean(proj_plane_pixel_scales(wcs)) * 3600.0  # arcsec/px
    npix = SCALEBAR_ARCMIN * 60.0 / pixscale
    x1 = 0.94 * W
    x0 = x1 - npix
    y = 0.075 * H
    ax.plot([x0, x1], [y, y], color=ANNOT_COLOR, lw=2.2, solid_capstyle="butt")
    ax.text((x0 + x1) / 2, y + 0.02 * H, f"{SCALEBAR_ARCMIN:g}$'$",
            color=ANNOT_COLOR, fontsize=8.5, ha="center", va="bottom")
    return pixscale


def plot_field(ax, data, wcs, target_radec, comps_radec, title=None):
    """WCSAxes(ax) 하나에 흑백 필드 + 태깅을 그린다. ax 는 projection=wcs 로 생성돼 있어야 함."""
    H, W = data.shape

    ax.imshow(data, origin="lower", cmap=CMAP, norm=make_norm(data), zorder=0)

    tr = ax.get_transform("world")
    # 비교성
    if len(comps_radec):
        comp_label = (f"comparison stars ($N={len(comps_radec)}$)" if SHOW_COMP_COUNT
                      else "PS1 comparison stars")
        ax.scatter(comps_radec[:, 0], comps_radec[:, 1], transform=tr,
                   s=(COMP_R_PIX ** 2) / 12, facecolor="none", edgecolor=COMP_COLOR,
                   lw=0.9, alpha=0.9, zorder=4, label=comp_label)
        if LABEL_COMPS:
            for i, (ra, dec) in enumerate(comps_radec, 1):
                ax.text(ra, dec, f"C{i}", transform=tr, color=COMP_COLOR,
                        fontsize=5.5, ha="left", va="bottom")
    # 대상
    ra_t, dec_t = target_radec
    ax.scatter([ra_t], [dec_t], transform=tr, s=(TARGET_R_PIX ** 2) / 12,
               facecolor="none", edgecolor=TARGET_COLOR, lw=1.8, zorder=6,
               label=TARGET_LABEL)
    ax.text(ra_t, dec_t, "  " + TARGET_LABEL, transform=tr, color=TARGET_COLOR,
            fontsize=10, fontweight="bold", ha="left", va="center", zorder=6)

    # 축을 이미지 경계로 고정 — FoV 밖 비교성이 축 범위를 늘려 흰 여백이 생기는 것을 방지
    ax.set_xlim(-0.5, W - 0.5)
    ax.set_ylim(-0.5, H - 0.5)

    if SHOW_COMPASS:
        draw_compass(ax, wcs, W, H)
    if SHOW_SCALEBAR:
        draw_scalebar(ax, wcs, W, H)

    # RA/Dec 축
    ax.coords[0].set_axislabel("Right Ascension (J2000.0)", fontsize=9)
    ax.coords[1].set_axislabel("Declination (J2000.0)", fontsize=9)
    ax.coords[0].set_major_formatter("hh:mm:ss")
    ax.coords[1].set_major_formatter("dd:mm")
    ax.coords[0].set_ticks(number=4)
    ax.coords[1].set_ticks(number=5)
    for c in ax.coords:
        c.set_ticklabel(fontsize=7.5, color=AXIS_COLOR)
        c.set_ticks(color=AXIS_COLOR)
    if GRID:
        ax.coords.grid(color=AXIS_COLOR, ls=":", lw=0.4, alpha=0.35)
    if title:
        ax.set_title(title, fontsize=9)
    return wcs


def to_north_up(data: np.ndarray, wcs: WCS):
    """reproject 로 북쪽 위·동쪽 왼쪽(표준 TAN) 방향으로 재투영. (data2, wcs2) 반환.

    출력 격자는 입력 네 모서리를 모두 담도록 크기를 정하고, 화소 스케일은 원본 평균값을 유지한다.
    footprint 밖(회전으로 비는 영역)은 NaN 이 되어 흰 배경으로 표시된다.
    """
    from reproject import reproject_interp

    ny, nx = data.shape
    scale = float(np.mean(proj_plane_pixel_scales(wcs)))          # deg/px
    cra, cdec = wcs.all_pix2world([[(nx - 1) / 2, (ny - 1) / 2]], 0)[0]

    out = WCS(naxis=2)
    out.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    out.wcs.crval = [float(cra), float(cdec)]
    out.wcs.crpix = [1.0, 1.0]
    out.wcs.cd = np.array([[-scale, 0.0], [0.0, scale]])          # 북 위, 동 왼쪽

    corners = np.array([[0, 0], [nx - 1, 0], [0, ny - 1], [nx - 1, ny - 1]], float)
    px = out.all_world2pix(wcs.all_pix2world(corners, 0), 0)
    minx, miny = px.min(0)
    maxx, maxy = px.max(0)
    out.wcs.crpix = [1.0 - minx, 1.0 - miny]
    shape_out = (int(np.ceil(maxy - miny)) + 1, int(np.ceil(maxx - minx)) + 1)

    data2, _ = reproject_interp((data, wcs), out, shape_out=shape_out)
    return data2, out


def obs_time(fits_path: Path) -> dict:
    """노출 중앙 시각을 읽는다: DATE-AVG(없으면 DATE-OBS) → UT 문자열·MJD·노출."""
    h = fits.getheader(fits_path)
    davg = h.get("DATE-AVG") or h.get("DATE-OBS")
    t = Time(davg, format="isot", scale="utc")
    exp = h.get("EXPTIME", h.get("EXPOSURE"))
    return dict(date=davg[:10], ut=davg[11:19], mjd=float(t.mjd),
                exptime=(float(exp) if exp is not None else None))


def load_image(fits_path: Path):
    """(data, wcs) 반환. NORTH_UP 이면 북쪽 위로 재투영해서 준다."""
    with fits.open(fits_path) as hdul:
        data = hdul[0].data.astype(float)
        wcs = WCS(hdul[0].header)
    if NORTH_UP:
        data, wcs = to_north_up(data, wcs)
    return data, wcs


# ── 실행 모드 ───────────────────────────────────────────────────────────────
def render_single(fits_path: Path, epoch_dir: Path | None, out: Path):
    frame = fits_path.name
    edir = epoch_dir
    target = load_target_radec(edir, frame) if edir else TARGET_RADEC
    comps = load_comps(edir) if edir else np.empty((0, 2))
    data, wcs = load_image(fits_path)
    fig = plt.figure(figsize=(6.6, 6.2))
    ax = fig.add_subplot(111, projection=wcs)
    plot_field(ax, data, wcs, target, comps)
    if SHOW_LEGEND:
        ax.legend(loc="upper right", fontsize=8, framealpha=0.85)
    fig.tight_layout()
    _save(fig, out)


def render_paper(out_stem: Path):
    """두 회차의 최고 시상 프레임을 흑백 2패널로."""
    mpl.rcParams.update({"font.size": 9, "axes.unicode_minus": False})
    fig = plt.figure(figsize=(11.0, 5.6))
    for i, date in enumerate(EPOCHS, 1):
        edir = C3 / EPOCH_DIR.format(date=date)
        print(f"[{date}]")
        frame = pick_best_frame(edir)
        fpath = resolve_fits(edir, frame)
        filt = "V" if "_V_" in frame else ("R" if "_R_" in frame else "?")
        ot = obs_time(fpath)
        exp_str = f"{ot['exptime']:.0f} s" if ot["exptime"] else "?"
        title = (f"UT {ot['date']} {ot['ut']} (mid-exposure)  ·  MJD {ot['mjd']:.5f}\n"
                 f"GSON300 0.3 m  ·  {filt} band  ·  {exp_str} exposure")
        data, wcs = load_image(fpath)
        ax = fig.add_subplot(1, 2, i, projection=wcs)
        plot_field(ax, data, wcs, load_target_radec(edir, frame), load_comps(edir),
                   title=title)
        if i == 1 and SHOW_LEGEND:
            ax.legend(loc="upper right", fontsize=8, framealpha=0.85)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        _save(fig, out_stem.with_suffix("." + ext))


def _save(fig, out: Path):
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=DPI, bbox_inches="tight")
    print("wrote", out)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Display a calibrated FITS frame as a mono finder chart.")
    ap.add_argument("fits", nargs="?", help="FITS 파일 직접 지정")
    ap.add_argument("--epoch", help="회차 날짜(예: 2024-08-30). 최고 시상 프레임 자동 선택")
    ap.add_argument("--paper", action="store_true", help="두 회차 2패널 논문 그림 생성")
    ap.add_argument("--out", help="출력 경로(단일 모드)")
    args = ap.parse_args(argv)

    if args.paper:
        render_paper(IMG_OUT / "fig_wasp52b_field_mono")
        return
    if args.epoch:
        edir = C3 / EPOCH_DIR.format(date=args.epoch)
        frame = pick_best_frame(edir)
        fpath = resolve_fits(edir, frame)
        out = Path(args.out) if args.out else IMG_OUT / f"fig_wasp52b_field_{args.epoch}.png"
        render_single(fpath, edir, out)
        return
    if args.fits:
        fpath = Path(args.fits)
        # phot/comps 자동 탐색: 프레임이 회차 폴더 구조 안에 있으면 상위에서 Phot_PS1 을 찾는다
        edir = None
        for anc in fpath.parents:
            if (anc / "Phot_PS1").exists():
                edir = anc
                break
        out = Path(args.out) if args.out else fpath.with_suffix(".field.png")
        render_single(fpath, edir, out)
        return
    ap.error("FITS 경로, --epoch, 또는 --paper 중 하나가 필요합니다.")


if __name__ == "__main__":
    main()
