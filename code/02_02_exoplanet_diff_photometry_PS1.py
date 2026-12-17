"""
02_11_exoplanet_diff_photometry_PS1.py
@author: Kiehyun Park

전처리+솔빙(02_08) 이 끝난 외계행성(C3-EXO) reduced 프레임에 대해:
  1) [qc]    각 프레임 품질 판독(별 미검출/트레일링/구름) → 측광 결과와 함께 저장
  2) [phot]  PanSTARRS DR1(PS1, Vizier II/349/ps1) 카탈로그로 비교측광
             - 시야 내 PS1 비교성 + 타깃에 대해 환형(annulus) 조리개 측광
             - zeropoint = median(기기등급 - PS1등급)  (sigma-clip)
             - 표준등급(target) = 기기등급 - zeropoint
  3) [save]  프레임별 전체 측광표 CSV + 대상별 광도곡선 CSV(QC지표 포함) 저장

ysfitsutilpy / ysphotutilpy(yfu/ypu) 미사용 — photutils + astroquery 만 사용.
논문 대응 (이 파일이 구현하는 연구방법):
  paper_06_urbanschool_phot/sub/2-Methods.tex  '모든 프레임은 자체 개발한 …' 문단 전체
      고정 조리개(3.5x 중앙값 시상)      process_light_folder() 의 fixed_ap 분기
      별별 센트로이드 보정               aperture_phot() 의 centroid_com
      sigma-클리핑 중앙값 하늘           sky_fit()
      포화 판정(58,000 ADU/평탄 프로파일) _phot_one_frame() 의 targ_sat
      변환이득(EGAIN 공식+평균비닝)      _gain_rdnoise()
      Johnson-Cousins 변환               _add_jc_transform()
      BJD_TDB 변환                       _phot_one_frame() 의 light_travel_time
  paper_01_WASP52b_exo/sub/2-Methods.tex  측광 절 (같은 파이프라인의 단일 대상 적용)
  ※ 조리개 규약과 포화 임계를 바꾸면 paper_01/02 의 계통오차 논의가 함께 바뀐다.
     임계 58,000 ADU 는 Code/audit_saturation.py 의 SAT_ADU 와 반드시 일치해야 한다.
입력: <C3-EXO>/<target>/<...LIGHT...>/reduced/*.fit  (WCS 必, 02_08 솔빙 결과)
출력: 같은 폴더의 Phot_PS1/

필터→PS1 밴드 매핑(비교측광 기준): B→g, V/R→r, I→i, g/r/i/z/y→동일, clear/L→r.

사용 예:
    python 02_11_exoplanet_diff_photometry_PS1.py                      # C3-EXO 전체
    python 02_11_exoplanet_diff_photometry_PS1.py --target HAT-P-12b
    python 02_11_exoplanet_diff_photometry_PS1.py --dry-run true       # 동작만 확인
    python 02_11_exoplanet_diff_photometry_PS1.py --workers 8
    python 02_11_exoplanet_diff_photometry_PS1.py --mag-min 10 --mag-max 17
"""
#%%
import os
import re
import time
import argparse
import multiprocessing as mp
from glob import glob
from pathlib import Path
from datetime import timedelta

import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.wcs import WCS
from astropy.time import Time
from astropy.coordinates import SkyCoord, EarthLocation
from astropy.stats import sigma_clip
import astropy.units as u
from astroquery.nasa_exoplanet_archive import NasaExoplanetArchive
from photutils.centroids import centroid_com
from photutils.aperture import (CircularAperture, CircularAnnulus,
                                aperture_photometry)

import _astro_utilities
import _Python_utilities
from _Python_utilities import write_log, write_error_log, write_section_log
from config import get_basedir, get_doing_dirs

PROJECT = "C3-EXO"
PHOT_DIR = "Phot_PS1"
# 관측지(GSHS)
LOCATION = EarthLocation(lon=127.005 * u.deg, lat=37.308889 * u.deg, height=101 * u.m)

# 관측 필터 → PS1 비교 밴드
FILTER2PS1 = {
    "B": "g", "G": "g", "SG": "g", "g": "g",
    "V": "r", "R": "r", "RC": "r", "SR": "r", "r": "r", "L": "r", "C": "r",
    "CLEAR": "r", "W": "r", "N": "r", "-": "r", "": "r",
    "I": "i", "IC": "i", "SI": "i", "i": "i",
    "Z": "z", "SZ": "z", "z": "z", "Y": "y", "y": "y",
}

# 관측 필터 → Johnson-Cousins 밴드(Tonry+2012 변환값과 비교). use_jc=True 일 때 우선 적용.
#   B/V/R(Cousins Rc)은 PS1 g,r 로부터 변환한 Bmag/Vmag/Rmag 로 비교(정밀).
#   Sloan(g,r,i,z,y)은 FILTER2JC 에 없으므로 FILTER2PS1(PS1 native)로 fallback.
FILTER2JC = {
    "B": "B", "SB": "B",
    "V": "V", "L": "V", "C": "V", "CLEAR": "V", "W": "V", "N": "V", "-": "V", "": "V",
    "R": "R", "RC": "R",
}

# PanSTARRS1 objInfoFlag(VizieR f_objID) 중 비교측광 부적합하여 제거할 비트 위치.
# ysphotutilpy PS1_DR1_DEL_FLAG(=[0,1,2,3,5,7,8,9,10,23,24]) 와 동일 대상.
# (ypu 원본은 b_flag[-bin_pos] 로 off-by-one 이 있어, 여기선 올바른 비트연산으로 판정)
PS1_DEL_FLAG_BITS = {
    0: "FEW", 1: "POOR", 2: "ICRF_QSO", 3: "HERN_QSO_P60", 5: "HERN_RRL_P60",
    7: "HERN_VARIABLE", 8: "TRANSIENT", 9: "HAS_SOLSYS_DET", 10: "MOST_SOLSYS_DET",
    23: "EXT", 24: "EXT_ALT",
}


def _str2bool(s):
    return str(s).lower() in ("true", "1", "yes", "y")


def _folder_log_paths(light_dir, stem):
    """관측 폴더(light_dir) 안에 logs/ 를 만들고, 그 폴더 전용 (로그, 에러로그) 경로를 반환."""
    folder_log_dir = Path(light_dir) / "logs"
    os.makedirs(folder_log_dir, exist_ok=True)
    return str(folder_log_dir / f"{stem}.log"), str(folder_log_dir / f"{stem}_err.log")


def _log(log_files, message, verbose=True, log_type="INFO"):
    """log_files(단일 경로 또는 리스트) 모두에 기록. 화면 출력은 1회만."""
    files = [f for f in (log_files if isinstance(log_files, (list, tuple)) else (log_files,)) if f]
    for i, lf in enumerate(files):
        write_log(lf, message, verbose=(verbose and i == 0), log_type=log_type)


def _log_error(log_files, exception, verbose=True):
    files = [f for f in (log_files if isinstance(log_files, (list, tuple)) else (log_files,)) if f]
    for i, lf in enumerate(files):
        write_error_log(lf, exception, verbose=(verbose and i == 0))


def _default_workers():
    return min(8, max(1, (os.cpu_count() or 2) - 1))


def _mp_pool(workers, initializer=None, initargs=()):
    try:
        ctx = mp.get_context("fork")
    except ValueError:
        ctx = mp.get_context()
    return ctx.Pool(processes=workers, initializer=initializer, initargs=initargs)


#%%
#########################################
# 측광 보조 함수
#########################################
def sky_fit(all_sky, method='mode', sky_nsigma=3, sky_iter=5, \
            mode_option='sex', med_factor=2.5, mean_factor=1.5):
    '''
    Estimate sky from given sky values.
    Parameters
    ----------
    all_sky : ~numpy.ndarray
        The sky values as numpy ndarray format. It MUST be 1-d for proper use.
    method : {"mean", "median", "mode"}, optional
        The method to estimate sky value. You can give options to "mode"
        case; see mode_option.
        "mode" is analogous to Mode Estimator Background of photutils.
    sky_nsigma : float, optinal
        The input parameter for sky sigma clipping.
    sky_iter : float, optinal
        The input parameter for sky sigma clipping.
    mode_option : {"sex", "IRAF", "MMM"}, optional.
        sex  == (med_factor, mean_factor) = (2.5, 1.5)
        IRAF == (med_factor, mean_factor) = (3, 2)
        MMM  == (med_factor, mean_factor) = (3, 2)
    Returns
    -------
    sky : float
        The estimated sky value within the all_sky data, after sigma clipping.
    std : float
        The sample standard deviation of sky value within the all_sky data,
        after sigma clipping.
    nsky : int
        The number of pixels which were used for sky estimation after the
        sigma clipping.
    nrej : int
        The number of pixels which are rejected after sigma clipping.
    -------
    '''
    sky = all_sky.copy()
    if method == 'mean':
        return np.mean(sky), np.std(sky, ddof=1)

    elif method == 'median':
        return np.median(sky), np.std(sky, ddof=1)

    elif method == 'mode':
        sky_clip   = sigma_clip(sky, sigma=sky_nsigma,
                                maxiters=sky_iter, #iters=sky_iter,
                                )
        sky_clipped= sky[np.invert(sky_clip.mask)]
        nsky       = np.count_nonzero(sky_clipped)
        mean       = np.mean(sky_clipped)
        med        = np.median(sky_clipped)
        std        = np.std(sky_clipped, ddof=1)
        nrej       = len(all_sky) - len(sky_clipped)

        if nrej < 0:
            raise ValueError('nrej < 0: check the code')

        if nrej > nsky: # rejected > survived
            raise Warning('More than half of the pixels rejected.')

        if mode_option == 'IRAF':
            if (mean < med):
                sky = mean
            else:
                sky = 3 * med - 2 * mean

        elif mode_option == 'MMM':
            sky = 3 * med - 2 * mean

        elif mode_option == 'sex':
            if (mean - med) / std > 0.3:
                sky = med
            else:
                sky = (2.5 * med) - (1.5 * mean)
        else:
            raise ValueError('mode_option not understood')

        return sky, std, nsky, nrej


def mag_inst(flux_adu, ferr_e, flux_e):
    """기기등급과 오차. flux_adu=ADU, flux_e/ferr_e=전자 단위."""
    m = -2.5 * np.log10(flux_adu)
    merr = 1.0857362 * ferr_e / flux_e
    return m, merr


def aperture_phot(data, positions, fwhm, gain, rdnoise,
                  ap_scale=1.5, ann_in_scale=4.0, ann_out_scale=6.0,
                  r_ap_fixed=None):
    """환형 배경(annulus + sky_fit) 기반 조리개 측광.
    반환 DataFrame: xcenter,ycenter,flux_adu,snr,mag_inst,merr.

    r_ap_fixed 가 주어지면 프레임별 FWHM 스케일 대신 고정 반경(px)을 쓴다.
    (검증: 프레임별 r_ap=1.5×FWHM(t)는 조리개 면적이 시상과 함께 변해 별별
    응답 차이를 낳고, 시상 최소가 남중(=트랜짓 중심 스케줄)과 겹쳐 트랜짓
    깊이를 ~4배 부풀리는 계통오차를 만들었다 — WASP-52b 재측광으로 확인.)"""
    fixed_mode = bool(r_ap_fixed and np.isfinite(r_ap_fixed) and r_ap_fixed > 0)
    if fixed_mode:
        r_ap = float(r_ap_fixed)
        # 검증된 수동 측광 기하(r=24: ann 32-46)에 맞춘 비율
        r_in = max(r_ap + 6.0, 1.33 * r_ap)
        r_out = r_in + max(10.0, 0.6 * r_ap)
    else:
        r_ap = max(2.0, float(ap_scale) * fwhm)
        r_in = max(r_ap + 2, float(ann_in_scale) * fwhm)
        r_out = max(r_in + 3, float(ann_out_scale) * fwhm)
    positions = np.atleast_2d(np.asarray(positions, dtype=float))

    if fixed_mode:
        # 별별 센트로이드 보정: WCS 위치 오차(광학 왜곡·드리프트)로 조리개가
        # 어긋나면 시상 의존 손실이 별마다 달라져 가짜 변동을 만든다.
        half = int(max(6, round(1.5 * fwhm)))
        ny_, nx_ = data.shape
        ref = []
        for (x0, y0) in positions:
            xi, yi = int(round(x0)), int(round(y0))
            if half <= xi < nx_ - half and half <= yi < ny_ - half:
                sub = data[yi - half:yi + half + 1, xi - half:xi + half + 1]
                if np.isfinite(sub).all():
                    try:
                        med_s = np.median(sub)
                        # centroid_com 은 (x, y) 순서로 반환한다. (y, x) 로 받으면 부화소
                        # 보정이 축끼리 뒤바뀌어 조리개가 √2·|Δx−Δy| 만큼 어긋난다.
                        cx, cy = centroid_com(sub - med_s)
                        if (np.isfinite(cx) and np.isfinite(cy)
                                and abs(cx - half) < 4 and abs(cy - half) < 4):
                            ref.append([xi - half + cx, yi - half + cy])
                            continue
                    except Exception:
                        pass
            ref.append([x0, y0])
        positions = np.asarray(ref)
    ap = CircularAperture(positions, r=r_ap)
    an = CircularAnnulus(positions, r_in=r_in, r_out=r_out)
    phot = aperture_photometry(data, ap, method="exact")
    ap_area = ap.area
    an_masks = an.to_mask(method="center")

    rows = []
    for i in range(len(positions)):
        ann_w = an_masks[i].multiply(data)
        sky_pix = ann_w[np.nonzero(ann_w)] if ann_w is not None else np.array([])
        if sky_pix.size > 5:
            if fixed_mode:
                # 고정 조리개 모드: σ-clip 중앙값(수동 검증과 동일, mode 추정보다 강건)
                cl = sigma_clip(sky_pix, sigma=3.0, maxiters=5, masked=True)
                kept = np.asarray(sky_pix)[~cl.mask]
                if kept.size > 5:
                    msky, sky_std, nsky = float(np.median(kept)), float(np.std(kept, ddof=1)), int(kept.size)
                else:
                    msky, sky_std, nsky = float(np.median(sky_pix)), float(np.std(sky_pix)), int(sky_pix.size)
            else:
                try:
                    msky, sky_std, nsky, _nrej = sky_fit(
                        sky_pix, method="mode", mode_option="sex")
                except Exception:
                    msky, sky_std, nsky = np.median(sky_pix), np.std(sky_pix), sky_pix.size
        else:
            msky, sky_std, nsky = 0.0, 0.0, 1
        flux_adu = float(phot["aperture_sum"][i]) - msky * ap_area
        flux_e = flux_adu * gain
        # 전자 단위 오차(CCD 방정식; Merline & Howell 1995, Howell 2006):
        #   Poisson(별) + Poisson(조리개 안 하늘) + 읽기잡음 + 하늘 "평균" 추정오차
        # 주의: msky 는 이미 flux_adu 에서 빼냈지만, 그 하늘 광자의 산탄잡음은 남는다.
        #   도심처럼 하늘이 별을 압도하는 환경에서는 이 항(ap_area*sky_e)이 지배항이므로
        #   빠뜨리면 형식오차가 크게 과소평가된다(누락 시 P64 자료에서 약 1.6배).
        sky_e = msky * gain                      # e-/pixel
        var_e = (max(flux_e, 0.0)
                 + ap_area * max(sky_e, 0.0)
                 + ap_area * (rdnoise ** 2)
                 + (ap_area * gain * sky_std) ** 2 / max(nsky, 1))
        ferr_e = np.sqrt(var_e)
        if flux_e > 0:
            m, merr = mag_inst(flux_adu, ferr_e, flux_e)
            snr = flux_e / ferr_e
        else:
            m, merr, snr = np.nan, np.nan, 0.0
        rows.append(dict(xcenter=positions[i][0], ycenter=positions[i][1],
                         flux_adu=flux_adu, msky=msky, snr=snr,
                         mag_inst=m, merr=merr,
                         r_ap=r_ap, r_in=r_in, r_out=r_out))
    return pd.DataFrame(rows)


def query_ps1(ra, dec, radius_arcmin, row_limit=-1, retries=4):
    """PanSTARRS DR1 (Vizier II/349/ps1) 질의 → DataFrame.
    f_objID(objInfoFlag), iKmag(Kron i) 도 함께 받아 비교성 정제에 사용.

    ★일시적 연결 실패는 재시도로 흡수한다(2026-08-12). 03_02 와 같은 이유다 —
      재시도가 없던 탓에 DNS 순단 한 번에 폴더 측광이 통째로 날아갔고(79건),
      표본에서 폴더가 조용히 빠지면 논문 수치가 소리 없이 틀어진다.
      질의 성공 + 0행은 장애가 아니라 사실이므로 재시도하지 않는다."""
    from astroquery.vizier import Vizier
    cols = ["RAJ2000", "DEJ2000", "gmag", "e_gmag", "rmag", "e_rmag",
            "imag", "e_imag", "iKmag", "zmag", "ymag", "Nd", "f_objID"]
    last = None
    for attempt in range(1, max(1, int(retries)) + 1):
        try:
            v = Vizier(columns=cols, row_limit=row_limit)
            res = v.query_region(SkyCoord(ra, dec, unit="deg"),
                                 radius=radius_arcmin * u.arcmin, catalog="II/349/ps1")
            if not res or len(res) == 0:
                return None
            return res[0].to_pandas()
        except Exception as e:                       # 연결·DNS·타임아웃 등 일시 장애
            last = e
            if attempt >= retries:
                break
            wait = 5 * (2 ** (attempt - 1))          # 5s → 10s → 20s
            print(f"    [재시도] PS1 질의 실패 ({attempt}/{retries}: "
                  f"{type(e).__name__}) — {wait}초 후 재시도")
            time.sleep(wait)
    raise last


def _num(val):
    """숫자로 변환 가능하면 float, 아니면 None. CCDDIC/헤더의 '-'(미상 placeholder) 등을 안전 처리."""
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def _rdnoise_from_gain_curve(ccd, hdr):
    """CMOS(ZWO ASI 등): 헤더에 read noise 키가 없을 때, 헤더 GAIN(게인 '설정'값,
    0.1 dB 단위)에서 read noise[e-]를 CCDDIC 곡선으로 선형 보간한다.
    instruments.toml 의 RDNOISE_CURVE = [[게인설정, rn_e], ...]. 곡선/GAIN 없으면 None.
    (ASI6200MMPro 처럼 게인에 따라 read noise 가 크게 변하는 CMOS 를 위한 처리.)"""
    curve = ccd.get("RDNOISE_CURVE")
    g = _num(hdr.get("GAIN"))
    if not curve or g is None:
        return None
    try:
        pts = sorted((float(a), float(b)) for a, b in curve)
    except (TypeError, ValueError):
        return None
    if not pts:
        return None
    # np.interp 는 구간 밖을 양끝값으로 클램프(외삽 안 함) → 안전.
    return float(np.interp(g, [p[0] for p in pts], [p[1] for p in pts]))


def _gain_rdnoise(hdr):
    ccd = _astro_utilities.CCDDIC.get(str(hdr.get("CCDNAME", "")), {})
    # gain(e-/ADU): 헤더 EGAIN(실제 변환이득) 우선 → 게인설정에서 유도 → CCDDIC GAIN.
    #   주의: ZWO 헤더의 정수 GAIN 은 e-/ADU 가 아니라 게인 '설정'값(0.1 dB)이므로
    #   절대 이득으로 쓰지 않는다. EGAIN 이 없으면 EGAIN0*10^(-GAIN/200) 으로 유도한다.
    gain = _num(hdr.get("EGAIN"))
    if gain is None or gain <= 0:
        e0, gset = _num(ccd.get("EGAIN0")), _num(hdr.get("GAIN"))
        if e0 is not None and gset is not None:
            gain = e0 * 10 ** (-gset / 200.0)
    if gain is None or gain <= 0:
        gain = _num(ccd.get("GAIN"))
    if gain is None or gain <= 0:
        gain = 1.0
    # 비닝 보정: 이 검출기의 비닝이 '합산'이 아니라 '평균'이면, 비닝된 화소 하나가
    #   실제로 모은 전자수는 EGAIN x ADU 의 bin^2 배이다. 보정하지 않으면 전자수를
    #   bin^2 배 적게 잡아 점별 형식오차가 bin 배 과대해진다.
    #   ASI6200MMPro 실측(2026-07-19): 배경 광자전달로 구한 유효 이득이 헤더 EGAIN 의
    #   bin=1,2,3 에서 각각 1.1 / 4.5 / 9.3 배 → 평균 비닝임을 확인.
    if ccd.get("BIN_AVERAGES"):
        b = _num(hdr.get("XBINNING")) or 1.0
        if b >= 1:
            gain = gain * b ** 2
    # rdnoise(e-): 헤더 RDNOISE/READNOIS → (CMOS) 게인설정→RN 곡선 → CCDDIC RDNOISE → 9.0.
    #   ZWO ASI 는 read noise 를 헤더에 안 남기므로, 헤더 GAIN 으로 RDNOISE_CURVE 보간.
    rdnoise = _num(hdr.get("RDNOISE"))
    if rdnoise is None:
        rdnoise = _num(hdr.get("READNOIS"))
    if rdnoise is None:
        rdnoise = _rdnoise_from_gain_curve(ccd, hdr)
    if rdnoise is None:
        rdnoise = _num(ccd.get("RDNOISE"))
    if rdnoise is None or rdnoise < 0:
        rdnoise = 9.0
    return gain, rdnoise


def _cat_band(flt, use_jc):
    """관측 필터에 대응하는 카탈로그 등급 밴드 문자.
    use_jc 면 Johnson-Cousins('B'/'V'/'R') 우선, 아니면 PS1 native('g'/'r'/'i'/'z'/'y')."""
    flt = str(flt).strip().upper()
    if use_jc and flt in FILTER2JC:
        return FILTER2JC[flt]
    return FILTER2PS1.get(flt, "r")


def _add_jc_transform(df):
    """PS1 g,r → Johnson-Cousins B,V,Rc (Tonry+2012, ApJ 750, 99, Table 6). 오차전파 포함.
    df 에 Bmag/Vmag/Rmag, e_Bmag/e_Vmag/e_Rmag 컬럼을 제자리 추가."""
    if not {"gmag", "rmag"}.issubset(df.columns):
        return df
    gr = df["gmag"].astype(float) - df["rmag"].astype(float)
    e_g = df["e_gmag"].astype(float) if "e_gmag" in df.columns else 0.0
    e_r = df["e_rmag"].astype(float) if "e_rmag" in df.columns else 0.0
    e_gr = np.sqrt(np.asarray(e_g, float) ** 2 + np.asarray(e_r, float) ** 2)
    # 밴드: (상수항 B0, (g-r)계수 B1, Tonry scatter, 변환 기준등급)
    pars = dict(B=(0.213, 0.587, 0.034, "gmag"),
                V=(0.006, 0.474, 0.012, "rmag"),
                R=(-0.138, -0.131, 0.015, "rmag"))
    for b, (c0, c1, sc, base) in pars.items():
        df[f"{b}mag"] = c0 + c1 * gr + df[base].astype(float)
        df[f"e_{b}mag"] = np.sqrt((c1 * e_gr) ** 2 + sc ** 2)
    return df


def reject_comparison_stars(ps1, wcs, cfg, log_file=None, verbose=False):
    """PS1 카탈로그에서 비교측광에 부적합한 천체를 제거(ysphotutilpy 알고리즘 이식) 후,
    Johnson-Cousins 변환등급을 추가한다. 폴더당 1회 적용.
      (1) flags : objInfoFlag(f_objID) 비트로 변광성/QSO/트랜션트/소행성/은하(EXT) 제거
      (2) kron  : imag - iKmag > 0.05 → 은하 제거(PS1 별-은하 분리 기준)
      (3) blend : KD-tree 근접쌍 탐색으로 서로 min_sep(px) 이내 붙은 별 무리 전체 제거
      (4) jc    : Tonry+2012 로 g,r → B/V/Rc 등급 추가
    """
    df = ps1.copy()
    n0 = len(df)

    # (1) objInfoFlag 비트 제거 (올바른 비트연산)
    if cfg.get("reject_flags") and "f_objID" in df.columns:
        flags = pd.to_numeric(df["f_objID"], errors="coerce").fillna(0).astype("int64")
        bad = np.zeros(len(df), dtype=bool)
        for bit in PS1_DEL_FLAG_BITS:
            bad |= ((flags.to_numpy() >> bit) & 1).astype(bool)
        n1 = len(df)
        df = df[~bad]
        if log_file:
            _log(log_file, f"    - objInfoFlag 제거(변광/QSO/트랜션트/소행성/EXT): {n1}→{len(df)}",
                      verbose=verbose, log_type="INFO")

    # (2) Kron 별-은하 분리
    if cfg.get("star_galaxy") and {"imag", "iKmag"}.issubset(df.columns):
        n1 = len(df)
        dmag = pd.to_numeric(df["imag"], errors="coerce") - pd.to_numeric(df["iKmag"], errors="coerce")
        df = df[~(dmag > 0.05)]     # NaN(판정불가)은 유지
        if log_file:
            _log(log_file, f"    - Kron 은하 제거(imag-iKmag>0.05): {n1}→{len(df)}",
                      verbose=verbose, log_type="INFO")

    # (3) 블렌딩(근접) 별 무리 제거 — 픽셀 위치 기반 근접쌍 탐색
    # ┌ 주의: 예전엔 photutils.psf.SourceGrouper(DAOGROUP)를 썼으나, 이 방식은 내부에서
    # │ N×N 쌍거리 행렬을 만든다. 초광각(RiLA600 등) 시야는 PS1 별이 수십만 개(최대 54만+)
    # │ 나와 N²이 10¹¹~10¹² 원소(수백 GB~수 TB)로 폭발 → 전역 OOM 으로 VS Code 까지 동반
    # │ 종료되는 사고가 있었다. 그래서 전체 거리행렬을 만들지 않는 KD-tree 근접쌍 탐색
    # │ (scipy cKDTree.query_pairs, O(N log N), 메모리 O(N+근접쌍수))으로 교체한다.
    # └ 근접쌍 탐색은 그대로 두되, 제거 판정은 '밝기'를 본다(2026-08-01 수정).
    #
    # ★왜 밝기를 봐야 하나 — 2026-08-01 실측 버그
    #   비교성 등급창(magmin~magmax, 기본 10~17)은 이 함수가 아니라 프레임 측광 단계에서
    #   걸린다. 그래서 여기 들어오는 df 는 PS1 '전체 깊이'(최대 125만 개)다. 예전 코드는
    #   min_sep(자동 4×qc_fwhm = 24px) 안에 이웃이 하나라도 있으면 무조건 제거해서,
    #   14등급 비교성이 24px 옆의 22등급 잡광원 때문에 탈락했다. 조밀한 시야에서는
    #   사실상 전멸 — HD189733b 2024-06-27 은 1,252,730 → 0 개가 되어 폴더가 통째로
    #   측광 생략됐다(그 외 HAT-P-23b·TrES-1b 등 6폴더).
    #   → 두 가지를 함께 고친다(2026-08-01 재수정).
    #     (i)  판정 대상을 **비교성 등급창(magmin~magmax)** 안의 후보로 한정한다.
    #          카탈로그의 대부분은 그 창 밖(어두운 별)이고 측광에 쓰이지도 않는데,
    #          그것들끼리 서로 블렌딩으로 지목해 전체 개수를 무너뜨렸다.
    #     (ii) 오염 기준을 **플럭스 비율**로 둔다. 이웃이 후보 밝기의 blend_frac
    #          (기본 0.10 = Δm 2.5) 이상 기여할 때만 오염으로 본다.
    #          Δm=5(1%)로는 이 깊이의 카탈로그에서 거의 모든 별이 걸린다
    #          (실측: 반경 32' 에 별 255,765개, 24px 이내 근접쌍 424만 = 별당 이웃 33개).
    minsep = float(cfg.get("group_minsep", 0.0))
    blend_frac = float(cfg.get("blend_frac", 0.10))
    dmag_tol = -2.5 * np.log10(max(blend_frac, 1e-6))   # 0.10 → 2.5등급
    magmin = float(cfg.get("magmin", 10.0))
    magmax = float(cfg.get("magmax", 17.0))
    if cfg.get("reject_blended") and wcs is not None and minsep > 0 and len(df) > 1:
        try:
            from scipy.spatial import cKDTree
            sky = SkyCoord(df["RAJ2000"].values, df["DEJ2000"].values, unit="deg")
            xpix, ypix = wcs.world_to_pixel(sky)
            good = np.isfinite(xpix) & np.isfinite(ypix)
            if good.sum() > 1:
                pts = np.column_stack([np.asarray(xpix[good], float),
                                       np.asarray(ypix[good], float)])
                # 밝기 대용값: 비교측광 기준인 r 우선, 없으면 g→i
                magcol = next((c for c in ("rmag", "gmag", "imag") if c in df.columns), None)
                mag_all = (pd.to_numeric(df[magcol], errors="coerce").to_numpy(dtype=float)
                           if magcol else np.full(len(df), np.nan))
                mag = mag_all[good]
                # 후보 = 비교성 등급창 안의 별만. 오염원(이웃)은 카탈로그 전체에서 찾는다.
                cand = np.where(np.isfinite(mag) & (mag >= magmin) & (mag <= magmax))[0]
                grouped = np.zeros(pts.shape[0], dtype=bool)
                if len(cand):
                    tree = cKDTree(pts)
                    nbrs = tree.query_ball_point(pts[cand], r=minsep)
                    for k, nb in zip(cand, nbrs):
                        for j in nb:
                            if j == k:
                                continue
                            mj = mag[j]
                            # 등급 미상 이웃은 보수적으로 오염으로 본다
                            if (not np.isfinite(mj)) or mj <= mag[k] + dmag_tol:
                                grouped[k] = True
                                break
                keep = np.ones(len(df), dtype=bool)
                keep[np.where(good)[0][grouped]] = False
                n1 = len(df)
                n_cand = len(cand)
                n_drop = int(grouped.sum())
                kept = df[keep]
                # ★안전장치: 등급창 안 후보가 바닥나면 이 단계를 적용하지 않는다.
                #   오염된 비교성이라도 있는 편이 폴더를 통째로 버리는 것보다 낫다.
                floor = int(cfg.get("blend_min_keep", 10))
                if n_cand - n_drop < floor:
                    if log_file:
                        _log(log_file,
                             f"    - 블렌딩 제거 취소: 등급창({magmin:.0f}~{magmax:.0f}) 후보 "
                             f"{n_cand}개 중 {n_drop}개 제거 시 {n_cand - n_drop}개만 남아 "
                             f"하한 {floor} 미달 — 원본 유지",
                             verbose=verbose, log_type="WARNING")
                else:
                    df = kept
                    if log_file:
                        _log(log_file,
                             f"    - 블렌딩 제거(min_sep={minsep:.1f}px, 기여>{blend_frac:.0%}"
                             f"=Δm≤{dmag_tol:.1f}): 등급창 후보 {n_cand}개 중 {n_drop}개 제거 "
                             f"→ 비교성 {n_cand - n_drop}개 / 전체 {n1}→{len(df)}",
                             verbose=verbose, log_type="INFO")
        except Exception as e:
            if log_file:
                _log(log_file, f"    - 블렌딩 제거 실패(무시): {e!r}",
                          verbose=verbose, log_type="WARNING")

    # (4) Johnson-Cousins 변환 등급 추가
    if cfg.get("use_jc"):
        df = _add_jc_transform(df)

    if log_file:
        _log(log_file, f"    비교성 정제 완료: {n0} → {len(df)}개 (제거 {n0 - len(df)})",
                  verbose=verbose, log_type="SUCCESS")
    return df.reset_index(drop=True)


def _as_bool(x):
    """CSV 라운드트립으로 bool 이 'True'/'False' 문자열이 될 수 있어 안전하게 파싱."""
    if isinstance(x, str):
        return x.strip().lower() in ("true", "1", "yes")
    return bool(x)


def _summary_from_csv(out_csv, target_name):
    """이미 저장된 프레임별 측광 CSV에서 광도곡선 summary(dict)를 복원(재측광 스킵용)."""
    df = pd.read_csv(out_csv)

    def sca(col, default=np.nan):
        return df[col].iloc[0] if (col in df.columns and len(df)) else default

    if "is_target" in df.columns:
        tmask = df["is_target"].map(_as_bool)
        tgt = df[tmask]
    else:
        tgt = df.iloc[0:0]
    if len(tgt):
        tmag = float(tgt["mag_inst"].iloc[0]); tmerr = float(tgt["merr"].iloc[0])
        tsnr = float(tgt["snr"].iloc[0])
    else:
        tmag = tmerr = tsnr = np.nan
    zp = float(sca("zeropt")); ezp = float(sca("e_zeropt"))
    tstd = tmag - zp if (np.isfinite(tmag) and np.isfinite(zp)) else np.nan
    tstderr = (float(np.sqrt(np.nan_to_num(ezp) ** 2 + np.nan_to_num(tmerr) ** 2))
               if np.isfinite(tmag) else np.nan)
    ncomp = sca("n_comp", np.nan)
    return dict(
        filename=sca("filename", Path(out_csv).stem.replace("_phot", "")),
        filter=sca("filter"), ps1_band=sca("ps1_band"),
        bjd_tdb=float(sca("bjd_tdb")), exptime=float(sca("exptime", np.nan)),
        n_comp=int(ncomp) if np.isfinite(ncomp) else 0,
        zeropt=zp, e_zeropt=ezp, target=target_name,
        target_mag_inst=tmag, target_merr=tmerr, target_snr=tsnr,
        target_std_mag=tstd, target_std_err=tstderr,
        target_peak_adu=sca("target_peak_adu", np.nan),
        target_saturated=_as_bool(sca("target_saturated", False)),
        qc_good=_as_bool(sca("qc_good", False)), qc_n_stars=sca("qc_n_stars"),
        qc_median_fwhm=sca("qc_median_fwhm"), qc_median_ellip=sca("qc_median_ellip"),
        qc_median_snr=sca("qc_median_snr"),
    )


#%%
#########################################
# 프레임 1장 처리 (QC + PS1 비교측광)  — 병렬 워커
#########################################
_PH = {}   # 워커 공유: ps1 카탈로그, 파라미터, 타깃정보


#########################################
# Gaia DR3 기반 WCS 잔차 보정 (04_02 이식)
#########################################
# 04_05 진단: 플레이트 솔빙 해가 시야 위치에 따라 틀어져 있다(중심 ~0.4″, 가장자리 1.1~1.7″).
# SIP 2차 왜곡항 24개를 매칭 별 24개 수준으로 맞춘 탓이다. 04_02(소행성)는 프레임마다
# 배경 별을 Gaia DR3 와 대조해 잔차면을 저차 다항식으로 적합해 빼고 있다.
#
# 측광에서도 같은 문제가 있다. aperture_phot 의 센트로이드 재중심은 박스 중심에서
# ±4 px 안쪽만 채택하는데, ASI6200MMPro 1bin(0.260″/px)에서는 가장자리 1.7″ = 6.6 px 라
# 그 클램프에 걸려 보정이 버려지고 왜곡된 WCS 위치에 조리개가 놓인다.
# (GSON300 0.936″/px = 1.8 px, ASI6200MMPro 3bin 0.779″/px = 2.2 px 는 클램프 안이라 무사.)
# 비교성 가장자리 여유(6×FWHM)와 PS1 매칭도 보정 전 좌표로 이뤄진다.
_DET = {}   # 04_02 모듈 캐시(워커 프로세스별)


def _load_det():
    """04_02 의 검출·센트로이드·WCS 잔차 적합을 그대로 재사용한다.
    같은 코드 경로를 써야 소행성 천문측정과 측광의 위치 기준이 어긋나지 않는다."""
    if "mod" not in _DET:
        import importlib.util
        pth = Path(__file__).with_name("04_02_asteroid_detection_skybot_MPC.py")
        spec = importlib.util.spec_from_file_location("det04_02", pth)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _DET["mod"] = mod
    return _DET["mod"]


def _fit_frame_wcs_corr(data, wcs, t_obs, fwhm, nx, ny, p):
    """프레임 1장의 솔빙 잔차를 Gaia DR3 로 적합.
    반환 (corr(x,y)->(dRA*,dDec)[arcsec] 또는 None, 사용 별 수, 적합후 RMS[arcsec], 생략 사유).
    ★사유는 프레임 요약에 실려 부모 프로세스로 돌아가고, 폴더가 끝날 때 한 줄로 집계된다
      (프레임은 _mp_pool 의 **별도 프로세스**에서 돌기 때문에 전역 카운터로는 못 모은다)."""
    gaia = p.get("_gaia")
    if gaia is None or len(gaia) == 0:
        return None, 0, np.nan, "기준성 없음"
    try:
        det = _load_det()
        srcs = det.detect_sources(data, fwhm, nsigma=float(p.get("wcs_nsigma", 5.0)))
        return det.fit_wcs_correction(
            srcs, data, wcs, t_obs, gaia, nx, ny, fwhm,
            order=int(p.get("wcs_order", 2)),
            min_star=int(p.get("wcs_min_star", 20)))
    except Exception as e:
        # 보정 실패는 측광 자체를 막지 않는다(보정 없이 진행하고 요약에 남긴다)
        return None, 0, np.nan, f"예외({type(e).__name__})"


def _log_wcs_coverage(lc, log_file, verbose):
    """폴더 하나의 WCS 보정 적용률과 생략 사유를 **한 줄로** 남긴다.

    ★프레임마다 찍으면 동시 append 로 서로 덮어써 사후 집계가 불가능하다(07-31 확인).
      실제로 08-05·08-07 두 번 다 로그가 아니라 stats CSV 를 되짚어야 원인을 알 수 있었고,
      08-10 의 '별 30개 언저리' 진단도 그랬다. 폴더당 한 줄이면 그 문제가 없고
      survey_wcs_gaia_coverage.py 를 돌리지 않아도 로그만으로 상황이 보인다.
    """
    if "wcs_corr_nstar" not in lc:
        return
    n = pd.to_numeric(lc["wcs_corr_nstar"], errors="coerce").fillna(0)
    n_ok, n_all = int((n > 0).sum()), len(n)
    why = ""
    if "wcs_corr_skip" in lc:
        why = _load_det().wcs_skip_tally(lc.loc[n <= 0, "wcs_corr_skip"].tolist())
    _log(log_file,
         f"  WCS 보정 적용 {n_ok}/{n_all}장 ({n_ok / max(1, n_all):.0%})"
         + (f" — 생략: {why}" if why else ""),
         verbose=verbose,
         log_type="INFO" if n_ok >= 0.5 * n_all else "WARNING")


def _world_to_pixel_corr(wcs, sky, corr):
    """카탈로그(참) 좌표 → 픽셀. 솔빙 잔차 모형을 반영해 변환한다.

    적합은 dra = (측정 − 참) 이라서, WCS 의 픽셀→하늘 변환은 참값보다 Δ 만큼
    치우친 좌표를 준다. 따라서 참 좌표 S 인 별이 실제로 찍히는 픽셀은
    wcs.world_to_pixel(S + Δ) 이다. 04_02 의 apply_corr 은 측정→참 방향이라
    부호가 반대이므로 그대로 가져다 쓰면 오차가 두 배가 된다.
    Δ 는 시야에서 천천히 변하므로 1회 반복이면 충분하다."""
    x, y = wcs.world_to_pixel(sky)
    x, y = np.atleast_1d(x).astype(float), np.atleast_1d(y).astype(float)
    if corr is None:
        return x, y
    dra = np.empty(x.size); ddec = np.empty(x.size)
    for i in range(x.size):
        dra[i], ddec[i] = corr(x[i], y[i])
    ra0 = np.atleast_1d(sky.ra.deg).astype(float)
    dec0 = np.atleast_1d(sky.dec.deg).astype(float)
    sky2 = SkyCoord(ra0 + (dra / 3600.0) / np.cos(np.radians(dec0)),
                    dec0 + ddec / 3600.0, unit="deg", frame=sky.frame)
    x2, y2 = wcs.world_to_pixel(sky2)
    return np.atleast_1d(x2).astype(float), np.atleast_1d(y2).astype(float)


def _phot_init(ps1_df, params, targ):
    _PH["ps1"] = ps1_df
    _PH["p"] = params
    _PH["targ"] = targ


def _phot_one_frame(fpath):
    """반환: (status, summary_dict|info)."""
    try:
        ps1 = _PH["ps1"]
        p = _PH["p"]
        targ = _PH["targ"]
        fpath = Path(fpath)
        out_csv = Path(p["outdir"]) / f"{fpath.stem}_phot.csv"

        # 이미 측광된 프레임은 스킵: 저장된 CSV에서 summary 복원(광도곡선 완전성 유지)
        if p.get("skip_existing") and not p["dry_run"] and out_csv.exists():
            try:
                return ("skip", _summary_from_csv(out_csv, targ["name"]))
            except Exception:
                pass   # 복원 실패 시 아래에서 정상 재측광

        with fits.open(fpath) as hdul:
            hdr = hdul[0].header
            data = np.asarray(hdul[0].data, dtype=float)

        if "CRVAL1" not in hdr:
            return ("skip_nowcs", fpath.name)
        wcs = WCS(hdr)
        ny, nx = data.shape
        flt = str(hdr.get("FILTER", "")).strip().upper()
        band = _cat_band(flt, p.get("use_jc", True))
        if f"{band}mag" not in ps1.columns:   # 변환등급 누락 시 안전하게 PS1 r 로 대체
            band = FILTER2PS1.get(flt, "r")
        gain, rdnoise = _gain_rdnoise(hdr)
        try:
            exptime = float(hdr.get("EXPTIME", hdr.get("EXPOSURE", 0)))
        except (TypeError, ValueError):
            exptime = 0.0

        # 품질 판독(QC)
        try:
            good, qmsg, qm = _astro_utilities.assess_fits_quality(
                fpath, fwhm_init=p["qc_fwhm"], verbose=False, plot=False)
        except Exception:
            good, qmsg, qm = True, "", dict(n_stars=0, median_ellip=np.nan,
                                            median_fwhm=np.nan, trail_frac=np.nan,
                                            median_snr=np.nan)
        fwhm = qm.get("median_fwhm")
        if not (fwhm and np.isfinite(fwhm) and fwhm > 1):
            fwhm = p["qc_fwhm"]

        # 시간 (BJD_TDB)
        bjd = np.nan
        try:
            t_mid = Time(hdr["DATE-OBS"], format="isot", scale="utc",
                         location=LOCATION) + (exptime / 2.0) * u.s
            tcoord = SkyCoord(targ["ra"], targ["dec"], unit="deg")
            ltt = t_mid.light_travel_time(tcoord, kind="barycentric")
            bjd = float((t_mid.tdb + ltt).jd)
        except Exception:
            pass

        # 솔빙 잔차 보정면(가장자리 왜곡) — 카탈로그→픽셀 변환에 반영한다.
        wcs_corr, wcs_nstar, wcs_rms, wcs_why = (None, 0, np.nan, "보정 끔")
        if p.get("refine_wcs", True):
            try:
                t_obs = Time(hdr["DATE-OBS"], format="isot", scale="utc") + (exptime / 2.0) * u.s
                wcs_corr, wcs_nstar, wcs_rms, wcs_why = _fit_frame_wcs_corr(
                    data, wcs, t_obs, fwhm, nx, ny, p)
            except Exception as e:
                wcs_why = f"예외({type(e).__name__})"

        # PS1 비교성 선택 (밴드 등급/오차/시야/가장자리 필터)
        bcol, ecol = f"{band}mag", f"e_{band}mag"
        comp = ps1.dropna(subset=[bcol]).copy()
        if ecol in comp.columns:
            comp = comp[comp[ecol].fillna(9) < p["emax"]]
        comp = comp[(comp[bcol] >= p["magmin"]) & (comp[bcol] <= p["magmax"])]
        if "Nd" in comp.columns:
            comp = comp[comp["Nd"].fillna(0) >= p["nd_min"]]

        bez = 6.0 * fwhm
        sky = SkyCoord(comp["RAJ2000"].values, comp["DEJ2000"].values, unit="deg")
        xpix, ypix = _world_to_pixel_corr(wcs, sky, wcs_corr)
        inside = (xpix > bez) & (xpix < nx - bez) & (ypix > bez) & (ypix < ny - bez)
        comp = comp.reset_index(drop=True)[inside]
        xpix, ypix = xpix[inside], ypix[inside]

        rows = []
        if len(comp) >= p["min_comp"]:
            pos = np.transpose([xpix, ypix])
            ph = aperture_phot(data, pos, fwhm, gain, rdnoise,
                               ap_scale=p.get("ap_scale", 1.5),
                               ann_in_scale=p.get("ann_in_scale", 4.0),
                               ann_out_scale=p.get("ann_out_scale", 6.0),
                               r_ap_fixed=p.get("fixed_r_ap"))
            ph = ph.reset_index(drop=True)
            comp = comp.reset_index(drop=True)
            ph[bcol] = comp[bcol].values
            ph["RAJ2000"] = comp["RAJ2000"].values
            ph["DEJ2000"] = comp["DEJ2000"].values
            ph["is_target"] = False
            rows.append(ph)

            # zeropoint = median(inst - PS1)  (3σ clip)
            d = ph.dropna(subset=["mag_inst"])
            d = d[d["merr"] < p["err_max"]]
            diff = (d["mag_inst"] - d[bcol]).values
            if diff.size >= p["min_comp"]:
                med = np.median(diff)
                mad = np.median(np.abs(diff - med)) * 1.4826
                keep = np.abs(diff - med) < 3 * (mad if mad > 0 else np.std(diff) + 1e-9)
                diff_k = diff[keep]
                zeropt = float(np.median(diff_k))
                e_zeropt = float(np.std(diff_k, ddof=1) / np.sqrt(max(len(diff_k), 1)))
                n_comp = int(len(diff_k))
            else:
                zeropt, e_zeropt, n_comp = np.nan, np.nan, int(diff.size)
        else:
            zeropt, e_zeropt, n_comp = np.nan, np.nan, len(comp)

        # 타깃 측광
        tx, ty = _world_to_pixel_corr(
            wcs, SkyCoord(targ["ra"], targ["dec"], unit="deg"), wcs_corr)
        tx, ty = float(tx[0]), float(ty[0])
        targ_mag = targ_merr = targ_snr = np.nan
        targ_std = targ_std_err = np.nan
        # 타깃 포화(클리핑/플랫탑) 검사: 밝은 타깃 코어가 ADC 천장(65535)이나
        # ABG 클램프에서 잘리면 시상 변화에 따라 손실량이 변해 트랜짓 깊이가
        # 수 배 부풀려진다(검증: XO-4b·HD189733b·KELT-1b 계통 4배 과대 깊이).
        # 대형 포화 원반은 센트로이드가 벗어나므로 넓은 박스에서 피크·평탄면을 본다.
        # → 포화 프레임은 qc_good=False 로 강등해 적합에서 제외.
        targ_peak = np.nan
        targ_sat = False
        half = int(max(10, 2.5 * fwhm))
        # ★tx/ty 는 NaN 일 수 있다(타깃이 프레임 밖이거나 WCS 변환 실패).
        #   예전에는 여기서 바로 int(round(NaN)) 을 해서
        #   ValueError('cannot convert float NaN to integer') 로 프레임이 통째로 실패했다
        #   (2026-08-01 실측: C3 재측광에서 53프레임). 아래 bez 비교는 NaN 에 안전한데
        #   이 줄만 보호가 없었다. → 유한값일 때만 포화 검사를 하고, 아니면 건너뛴다.
        xi = yi = -1
        if np.isfinite(tx) and np.isfinite(ty):
            xi, yi = int(round(tx)), int(round(ty))
        if half <= xi < nx - half and half <= yi < ny - half:
            box = data[yi - half:yi + half + 1, xi - half:xi + half + 1]
            targ_peak = float(np.nanmax(box))
            n_flat = int((box >= 0.97 * targ_peak).sum()) if targ_peak >= 30000 else 0
            targ_sat = bool(targ_peak >= float(p.get("sat_adu", 58000.0)) or n_flat >= 12)
            if targ_sat:
                good = False
                qmsg = (qmsg + "; " if qmsg else "") + \
                    f"target saturated (peak={targ_peak:.0f}, flat={n_flat}px)"
        if bez < tx < nx - bez and bez < ty < ny - bez:
            tph = aperture_phot(data, [[tx, ty]], fwhm, gain, rdnoise,
                                ap_scale=p.get("ap_scale", 1.5),
                                ann_in_scale=p.get("ann_in_scale", 4.0),
                                ann_out_scale=p.get("ann_out_scale", 6.0),
                                r_ap_fixed=p.get("fixed_r_ap"))
            tph[bcol] = np.nan
            tph["RAJ2000"] = targ["ra"]
            tph["DEJ2000"] = targ["dec"]
            tph["is_target"] = True
            rows.append(tph)
            targ_mag = float(tph["mag_inst"].iloc[0])
            targ_merr = float(tph["merr"].iloc[0])
            targ_snr = float(tph["snr"].iloc[0])
            if np.isfinite(zeropt) and np.isfinite(targ_mag):
                targ_std = targ_mag - zeropt
                targ_std_err = float(np.sqrt(np.nan_to_num(e_zeropt) ** 2
                                             + np.nan_to_num(targ_merr) ** 2))

        # 프레임별 측광표 저장 (QC 지표 포함)
        if rows and not p["dry_run"]:
            df = pd.concat(rows, ignore_index=True)
            df["filename"] = fpath.name
            df["filter"] = flt
            df["ps1_band"] = band
            df["bjd_tdb"] = bjd
            df["exptime"] = exptime
            df["n_comp"] = n_comp
            df["target"] = targ["name"]
            df["zeropt"] = zeropt
            df["e_zeropt"] = e_zeropt
            df["qc_good"] = good
            df["target_peak_adu"] = targ_peak
            df["target_saturated"] = targ_sat
            df["qc_n_stars"] = qm.get("n_stars")
            df["qc_median_fwhm"] = qm.get("median_fwhm")
            df["qc_median_ellip"] = qm.get("median_ellip")
            df["qc_median_snr"] = qm.get("median_snr")
            os.makedirs(p["outdir"], exist_ok=True)
            df.to_csv(out_csv, index=False)

        summary = dict(
            filename=fpath.name, filter=flt, ps1_band=band, bjd_tdb=bjd,
            exptime=exptime, n_comp=n_comp, zeropt=zeropt, e_zeropt=e_zeropt,
            target=targ["name"],
            target_mag_inst=targ_mag, target_merr=targ_merr, target_snr=targ_snr,
            target_std_mag=targ_std, target_std_err=targ_std_err,
            target_peak_adu=targ_peak, target_saturated=targ_sat,
            qc_good=good, qc_n_stars=qm.get("n_stars"),
            qc_median_fwhm=qm.get("median_fwhm"), qc_median_ellip=qm.get("median_ellip"),
            qc_median_snr=qm.get("median_snr"),
            # 논문에 '보정 적용률'을 보고해야 하므로 프레임마다 남긴다
            wcs_corr_nstar=wcs_nstar, wcs_corr_rms=wcs_rms,
            wcs_corr_skip=wcs_why,      # 왜 안 걸렸나(폴더 끝에서 집계·로그)
        )
        return ("ok", summary)
    except Exception as e:
        return ("err", f"{Path(fpath).name}: {e!r}")


#%%
#########################################
# 대상 폴더 처리
#########################################
def get_exoplanet_info(planet_name,
                       verbose=False,
                       **kwargs):
    """
    NASA Exoplanet Archive를 이용하여 외계행성 이름으로부터 관련 좌표와 등급 등의 정보를 얻는 함수

    Args:
    planet_name: 외계행성의 이름
    verbose: (선택 사항) True로 설정하면 함수가 추가 정보를 출력합니다.

    Returns:
    dict: 외계행성의 관련 정보를 포함하는 딕셔너리
    """
    # 외계행성 정보 쿼리
    try:
        exoplanet_data = NasaExoplanetArchive.query_criteria(table="pscomppars", select="*", where=f"pl_name='{planet_name}'")
    except Exception as e:
        if verbose:
            print(f"Error querying NASA Exoplanet Archive: {e}")
        return None

    if len(exoplanet_data) == 0:
        if verbose:
            print(f"No data found for {planet_name}.")
        return None

    # 관련 정보 추출
    exoplanet_info = {
        'Planet Name': planet_name,
        'RA': exoplanet_data['ra'][0],
        'Dec': exoplanet_data['dec'][0],
        'Magnitude': exoplanet_data['st_vj'][0] if 'st_vj' in exoplanet_data.colnames else None,
        'Distance': exoplanet_data['sy_dist'][0] if 'sy_dist' in exoplanet_data.colnames else None,
        'Host Star Name': exoplanet_data['hostname'][0] if 'hostname' in exoplanet_data.colnames else None
    }

    if verbose:
        print(f"Exoplanet Info for {planet_name}:")
        for key, value in exoplanet_info.items():
            print(f"{key}: {value}")

    return exoplanet_info


def _as_deg(v):
    """아카이브 반환값을 도(deg) 실수로. astroquery 는 ra/dec 을 단위가 붙은
    MaskedQuantity 로 돌려주는데, 여기에 float() 를 직접 쓰면
    'only dimensionless scalar quantities can be converted' 예외가 난다.
    그 예외가 조용히 삼켜져 헤더 폴백으로 넘어간 것이 ASI6200 측광 실패의
    직접적인 원인이었다."""
    try:
        return float(v.to_value(u.deg))          # Quantity / MaskedQuantity
    except AttributeError:
        pass
    try:
        return float(np.asarray(v, dtype=float)) # MaskedArray, 0-d array 등
    except Exception:
        return float(v)


def _archive_name_candidates(target_name):
    """폴더명 표기를 NASA Exoplanet Archive 의 pl_name 표기로 바꾼 후보 목록.

    아카이브는 하이픈을 유지하고 행성 문자 앞에만 공백을 둔다: 'HAT-P-13 b'.
    예전 코드는 `replace("-", " ")` 로 하이픈까지 공백으로 바꿔 'HAT P 13b' 를
    질의했고, 이는 항상 0건이라 좌표가 조용히 헤더 폴백으로 넘어갔다.
    폴더명 대소문자가 섞여 있으므로('Xo-4b', 'Kelt-1b') 대문자형도 함께 시도한다.
    """
    t = str(target_name).strip()
    cands = []
    m = re.match(r"^(.*?)\s*([A-Za-z])$", t)
    if m:
        stem, letter = m.group(1).rstrip(), m.group(2).lower()
        cands += [f"{stem} {letter}", f"{stem.upper()} {letter}"]
        # 성분 문자(A/B/N/S)가 붙은 다중성계: 'XO-2Nb'→'XO-2 N b', 'TOI-2583Ab'→'TOI-2583 A b'
        m2 = re.match(r"^(.*?)([ABNS])$", stem)
        if m2:
            base, comp = m2.group(1).rstrip(), m2.group(2)
            cands += [f"{base} {comp} {letter}", f"{base}{comp} {letter}"]
        # 접두어와 숫자가 붙어 있는 형태: 'HD189733'→'HD 189733'
        m3 = re.match(r"^([A-Za-z]+)(\d.*)$", stem)
        if m3:
            pre, rest = m3.group(1), m3.group(2)
            cands += [f"{pre} {rest} {letter}", f"{pre.upper()} {rest} {letter}"]
        # 카탈로그 표기 교정: 'TRES-4'→'TrES-4', 'KELT-1'→'KELT-1'(그대로)
        for a, b in (("TRES", "TrES"), ("Tres", "TrES"), ("Kelt", "KELT"), ("Xo", "XO"),
                     ("Hat", "HAT"), ("Wasp", "WASP"), ("Qatar", "Qatar")):
            if stem.upper().startswith(a.upper()):
                fixed = b + stem[len(a):]
                cands += [f"{fixed} {letter}"]
    cands.append(t)
    return list(dict.fromkeys(cands))


# 대상명 → (ra, dec) 캐시. 같은 실행 안에서 한 번이라도 아카이브 조회에 성공하면
# 이후 폴더에서 재사용한다(2026-08-03: 일시적 조회 실패로 헤더 폴백된 폴더가
# 197개 중 19개였고, WASP-52b RiLA600 은 8.6' 어긋난 위치를 측광했다).
_TARGET_COORD_CACHE = {}


def _target_coord(target_name, sample_hdr, verbose=False, retries=3):
    """타깃 좌표: NASA Exoplanet Archive → 헤더 OBJCTRA/DEC 폴백.

    ★헤더 지향좌표는 마운트 지향오차를 그대로 담고 있어 수 arcmin 어긋날 수 있으므로
      폴백은 최후 수단이다. 그래서 (1) 같은 실행 안의 성공 결과를 캐시해 재사용하고,
      (2) 일시적 네트워크 실패를 재시도로 흡수한다.
    """
    key = str(target_name).strip().lower()
    if key in _TARGET_COORD_CACHE:
        ra, dec = _TARGET_COORD_CACHE[key]
        return ra, dec, "NASA Exoplanet Archive (캐시)"

    cands = _archive_name_candidates(target_name)
    for attempt in range(1, max(1, int(retries)) + 1):
        for q in cands:
            try:
                info = get_exoplanet_info(q, verbose=False)
                if info and info.get("RA") is not None and info.get("Dec") is not None:
                    ra, dec = _as_deg(info["RA"]), _as_deg(info["Dec"])
                    _TARGET_COORD_CACHE[key] = (ra, dec)
                    return ra, dec, "NASA Exoplanet Archive"
            except Exception:
                continue
        if attempt < retries:
            print(f"    [재시도] '{target_name}' 아카이브 조회 실패 ({attempt}/{retries}) — 20초 후 재시도")
            time.sleep(20)
    # 아카이브에서 못 찾으면 헤더로 폴백하되, 헤더 지향좌표는 마운트 오차를 그대로
    # 담고 있을 수 있으므로(실측: RiLA600 관측에서 RA -24s, Dec -6' = -0.1도 고정
    # 오프셋) 반드시 눈에 띄게 경고한다. 이 경고 없이 조용히 폴백한 것이
    # ASI6200 관측의 타깃 측광 실패 원인이었다.
    print(f"    [경고] '{target_name}' 를 NASA Exoplanet Archive 에서 찾지 못했습니다. "
          f"헤더 지향좌표로 폴백합니다 — 측광 위치가 어긋날 수 있습니다.")
    # 헤더 폴백
    try:
        if "OBJCTRA" in sample_hdr and "OBJCTDEC" in sample_hdr:
            c = SkyCoord(str(sample_hdr["OBJCTRA"]), str(sample_hdr["OBJCTDEC"]),
                         unit=(u.hourangle, u.deg))
            return c.ra.deg, c.dec.deg, "header OBJCTRA/DEC"
        if "RA" in sample_hdr and "DEC" in sample_hdr:
            return float(sample_hdr["RA"]), float(sample_hdr["DEC"]), "header RA/DEC"
    except Exception:
        pass
    return None, None, None


def _light_folder_meta(light_dir):
    """폴더명에서 타깃/관측일/망원경/CCD/bin 정보를 추출한다."""
    name = Path(light_dir).name
    el = name.split("_")
    if len(el) >= 9 and el[1].upper() == "LIGHT":
        return dict(target=el[0], date=el[3], optic=el[5], ccd=el[6], bin=el[8])
    return dict(target=name.split("_")[0], date="", optic="", ccd="", bin="")


def _kst_range_from_bjd(bjd_values):
    """BJD_TDB 배열에서 관측 시간 범위를 KST 문자열로 근사 변환한다."""
    try:
        arr = np.asarray(pd.to_numeric(pd.Series(bjd_values), errors="coerce"), dtype=float)
        arr = arr[np.isfinite(arr)]
        if arr.size == 0:
            return ""
        t0 = Time(float(np.nanmin(arr)), format="jd", scale="tdb").utc.to_datetime() + timedelta(hours=9)
        t1 = Time(float(np.nanmax(arr)), format="jd", scale="tdb").utc.to_datetime() + timedelta(hours=9)
        if t0.date() == t1.date():
            return f"{t0:%Y-%m-%d %H:%M}–{t1:%H:%M} KST"
        return f"{t0:%Y-%m-%d %H:%M}–{t1:%Y-%m-%d %H:%M} KST"
    except Exception:
        return ""


def _mjd_range_from_bjd(bjd_values):
    """BJD_TDB 배열을 MJD 범위 문자열로 변환한다."""
    try:
        arr = np.asarray(pd.to_numeric(pd.Series(bjd_values), errors="coerce"), dtype=float)
        arr = arr[np.isfinite(arr)]
        if arr.size == 0:
            return ""
        mjd = arr - 2400000.5
        return f"{float(np.nanmin(mjd)):.5f}–{float(np.nanmax(mjd)):.5f}"
    except Exception:
        return ""


def _lc_rms_flux(fr):
    """광도곡선 산포 평가용 robust-ish RMS. rel_flux 우선, 없으면 등급을 flux로 변환."""
    try:
        if "rel_flux" in fr.columns:
            y = pd.to_numeric(fr["rel_flux"], errors="coerce").to_numpy(dtype=float)
        elif "target_std_mag" in fr.columns:
            mag = pd.to_numeric(fr["target_std_mag"], errors="coerce").to_numpy(dtype=float)
            med_mag = np.nanmedian(mag)
            y = 10 ** (-0.4 * (mag - med_mag))
        else:
            return np.nan
        y = y[np.isfinite(y) & (y > 0)]
        if y.size < 3:
            return np.nan
        y = y / np.nanmedian(y)
        return float(np.sqrt(np.nanmean((y - 1.0) ** 2)))
    except Exception:
        return np.nan


def save_diagnostic_plots(light_dir, reduced_dir, lc, p, log_file=None, verbose=False):
    """폴더당 측광 진단 이미지 3종을 Phot_PS1/diag/ 에 저장.
      1) finder : 대표 프레임에 타깃(빨강)+정제된 비교성(초록) 조리개/애뉼러스 오버레이
      2) zeropoint : 대표 프레임의 비교성 기기등급 vs 카탈로그등급 + ZP 선
      3) lightcurve : 대상 표준등급 광도곡선 미리보기(필터별)
    프레임 단위가 아니라 '대표 프레임 1장'으로만 그려 비용을 억제한다."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle
    diag = Path(light_dir) / PHOT_DIR / "diag"
    os.makedirs(diag, exist_ok=True)
    target = str(lc["target"].iloc[0]) if "target" in lc.columns else Path(light_dir).name.split("_")[0]
    meta = _light_folder_meta(light_dir)
    inst_label = " / ".join(x for x in [meta.get("optic"), meta.get("ccd"), meta.get("bin")] if x)
    kst_range = _kst_range_from_bjd(lc["bjd_tdb"]) if "bjd_tdb" in lc.columns else ""
    mjd_range = _mjd_range_from_bjd(lc["bjd_tdb"]) if "bjd_tdb" in lc.columns else ""

    # ---- 3) 광도곡선 미리보기 ----
    try:
        fig, ax = plt.subplots(figsize=(8, 4))
        for filt, g in lc.groupby("filter"):
            g = g.sort_values("bjd_tdb")
            x_mjd = pd.to_numeric(g["bjd_tdb"], errors="coerce") - 2400000.5
            ax.errorbar(x_mjd, g["target_std_mag"], yerr=g["target_std_err"],
                        fmt=".", ms=4, alpha=0.7, label=str(filt))
        ax.invert_yaxis()
        ax.set_xlabel("MJD (BJD_TDB - 2400000.5)")
        ax.set_ylabel("Target standardized mag")
        ax.set_title(f"{target} {meta.get('date', '')}  {inst_label}  (N={len(lc)})")
        subtitle = " | ".join(x for x in [f"MJD: {mjd_range}" if mjd_range else "",
                                          f"KST: {kst_range}" if kst_range else "",
                                          f"ap_scale={p.get('ap_scale', 1.5):.2f}"] if x)
        if subtitle:
            ax.text(0.01, 0.98, subtitle, transform=ax.transAxes,
                    ha="left", va="top", fontsize=8,
                    bbox=dict(fc="white", ec="0.8", alpha=0.85))
        ax.legend(fontsize=8); ax.grid(True, ls="--", alpha=0.4)
        fig.tight_layout(); fig.savefig(diag / f"{target}_lightcurve.png", dpi=120); fig.savefig(diag / f"{target}_lightcurve.pdf"); plt.close(fig)
    except Exception as e:
        if log_file:
            _log(log_file, f"  (광도곡선 미리보기 실패, 무시): {e!r}", verbose=verbose, log_type="WARNING")

    # ---- 3b) ensemble 상대광도곡선 미리보기 ----
    ens_csv = Path(light_dir) / PHOT_DIR / f"{target}_lightcurve_ensemble.csv"
    if ens_csv.exists():
        try:
            ens = pd.read_csv(ens_csv).sort_values("bjd_tdb")
            fig, ax = plt.subplots(figsize=(8, 4))
            x_mjd = pd.to_numeric(ens["bjd_tdb"], errors="coerce") - 2400000.5
            ax.errorbar(x_mjd, ens["rel_flux"], yerr=ens["rel_flux_err"],
                        fmt=".", ms=4, alpha=0.75)
            ax.set_xlabel("MJD (BJD_TDB - 2400000.5)")
            ax.set_ylabel("Relative flux (target / ensemble)")
            ax.set_title(f"{target} {meta.get('date', '')}  {inst_label}  ensemble (N={len(ens)})")
            kst_ens = _kst_range_from_bjd(ens["bjd_tdb"])
            mjd_ens = _mjd_range_from_bjd(ens["bjd_tdb"])
            rms = _lc_rms_flux(ens)
            subtitle = " | ".join(x for x in [f"MJD: {mjd_ens}" if mjd_ens else "",
                                              f"KST: {kst_ens}" if kst_ens else "",
                                              f"ap_scale={p.get('ap_scale', 1.5):.2f}",
                                              f"RMS={rms:.5f}" if np.isfinite(rms) else ""] if x)
            if subtitle:
                ax.text(0.01, 0.98, subtitle, transform=ax.transAxes,
                        ha="left", va="top", fontsize=8,
                        bbox=dict(fc="white", ec="0.8", alpha=0.85))
            ax.grid(True, ls="--", alpha=0.4)
            fig.tight_layout()
            fig.savefig(diag / f"{target}_lightcurve_ensemble.png", dpi=120)
            fig.savefig(diag / f"{target}_lightcurve_ensemble.pdf")
            plt.close(fig)
        except Exception as e:
            if log_file:
                _log(log_file, f"  (ensemble 광도곡선 미리보기 실패, 무시): {e!r}",
                     verbose=verbose, log_type="WARNING")

    # ---- 대표 프레임 선정: QC 양품 + ZP 유한, ZP 중앙값에 가장 가까운 프레임 ----
    good = lc[lc["qc_good"].map(_as_bool)] if "qc_good" in lc.columns else lc
    good = good[np.isfinite(pd.to_numeric(good.get("zeropt"), errors="coerce"))]
    if len(good) == 0:
        return
    zmed = float(good["zeropt"].median())
    ref = good.iloc[int((good["zeropt"] - zmed).abs().to_numpy().argmin())]
    ref_name = str(ref["filename"])
    ref_csv = Path(light_dir) / PHOT_DIR / f"{Path(ref_name).stem}_phot.csv"
    band = str(ref.get("ps1_band", "r"))
    bcol = f"{band}mag"
    if not ref_csv.exists():
        return
    ph = pd.read_csv(ref_csv)
    ist = ph["is_target"].map(_as_bool) if "is_target" in ph.columns else pd.Series(False, index=ph.index)
    comp = ph[~ist]
    tgt = ph[ist]

    # ---- 2) zeropoint 진단 ----
    try:
        if bcol in comp.columns:
            cat = pd.to_numeric(comp[bcol], errors="coerce")
            inst = pd.to_numeric(comp["mag_inst"], errors="coerce")
            m = np.isfinite(cat) & np.isfinite(inst)
            zp = float(ref["zeropt"])
            fig, ax = plt.subplots(figsize=(5, 5))
            ax.scatter(cat[m], inst[m], s=14, c="0.4", label=f"comp (N={int(m.sum())})")
            xx = np.linspace(float(cat[m].min()), float(cat[m].max()), 10)
            ax.plot(xx, xx + zp, "r-", label=f"inst = cat + ZP\nZP={zp:.3f}")
            ax.set_xlabel(f"PS1/JC {band} mag"); ax.set_ylabel("Instrumental mag")
            ax.set_title(f"{target}  zeropoint  ({ref_name[:24]}…)")
            ax.legend(fontsize=8); ax.grid(True, ls="--", alpha=0.4)
            fig.tight_layout(); fig.savefig(diag / f"{target}_zeropoint.png", dpi=120); fig.savefig(diag / f"{target}_zeropoint.pdf"); plt.close(fig)
    except Exception as e:
        if log_file:
            _log(log_file, f"  (zeropoint 플롯 실패, 무시): {e!r}", verbose=verbose, log_type="WARNING")

    # ---- 1) finder 오버레이 ----
    try:
        from astropy.visualization import ZScaleInterval
        with fits.open(Path(reduced_dir) / ref_name) as hdul:
            img = np.asarray(hdul[0].data, dtype=float)
        lo, hi = ZScaleInterval().get_limits(img)
        fwhm = ref.get("qc_median_fwhm")
        fwhm = float(fwhm) if (fwhm is not None and np.isfinite(fwhm) and fwhm > 1) else float(p.get("qc_fwhm", 6.0))
        r_ap = max(2.0, 1.5 * fwhm); r_in = max(r_ap + 2, 4.0 * fwhm); r_out = max(r_in + 3, 6.0 * fwhm)
        fig, ax = plt.subplots(figsize=(7.5, 7.5))
        ax.imshow(img, origin="lower", cmap="gray", vmin=lo, vmax=hi)
        for _, row in comp.iterrows():
            ax.add_patch(Circle((row["xcenter"], row["ycenter"]), r_ap,
                                ec="lime", fc="none", lw=0.7, alpha=0.9))
        if len(tgt):
            tx, ty = float(tgt["xcenter"].iloc[0]), float(tgt["ycenter"].iloc[0])
            for rr, cc in [(r_ap, "red"), (r_in, "yellow"), (r_out, "yellow")]:
                ax.add_patch(Circle((tx, ty), rr, ec=cc, fc="none", lw=1.4))
            ax.annotate(target, (tx, ty), color="red", fontsize=10,
                        xytext=(tx + r_out + 5, ty), va="center")
        ax.set_title(f"{target} finder — target(red) + comps(green, N={len(comp)})  [{band}]")
        ax.set_xlabel("X [pix]"); ax.set_ylabel("Y [pix]")
        fig.tight_layout(); fig.savefig(diag / f"{target}_finder.png", dpi=130); fig.savefig(diag / f"{target}_finder.pdf"); plt.close(fig)
    except Exception as e:
        if log_file:
            _log(log_file, f"  (finder 오버레이 실패, 무시): {e!r}", verbose=verbose, log_type="WARNING")

    if log_file:
        _log(log_file, f"  진단 이미지 저장 → {PHOT_DIR}/diag/ (finder·zeropoint·lightcurve)",
                  verbose=verbose, log_type="INFO")


def build_ensemble_lightcurve(light_dir, target_name, lc, params, log_file=None, verbose=False,
                              phot_dir=None, save_logs=True):
    """프레임별 PS1 측광표를 재사용해 고정 비교성 앙상블 상대광도곡선을 만든다.

    기존 <target>_lightcurve_PS1.csv 는 표준등급/진단용으로 유지하고, 트랜짓 적합에 더 적합한
    target / weighted comparison-ensemble 상대플럭스를 별도 CSV 로 저장한다.
    """
    phot_dir = Path(phot_dir) if phot_dir is not None else Path(light_dir) / PHOT_DIR
    phot_files = sorted(phot_dir.glob("*_phot.csv"))
    if not phot_files:
        return None

    rows = []
    for csv_path in phot_files:
        try:
            df = pd.read_csv(csv_path)
        except Exception:
            continue
        if len(df) == 0 or "is_target" not in df.columns:
            continue
        df["is_target"] = df["is_target"].map(_as_bool)
        rows.append(df)
    if not rows:
        return None

    ph = pd.concat(rows, ignore_index=True)
    req = {"filename", "flux_adu", "merr", "RAJ2000", "DEJ2000", "is_target"}
    if not req.issubset(ph.columns):
        if log_file:
            _log(log_file, "  ensemble 생성 생략: 프레임별 측광표 필수 컬럼 부족",
                 verbose=verbose, log_type="WARNING")
        return None

    comps = ph[~ph["is_target"]].copy()
    comps = comps[np.isfinite(pd.to_numeric(comps["flux_adu"], errors="coerce"))]
    comps = comps[pd.to_numeric(comps["flux_adu"], errors="coerce") > 0]
    if len(comps) == 0:
        return None

    # WCS/카탈로그 좌표를 소수점 6자리(약 0.004")로 묶어 같은 비교성을 식별한다.
    comps["comp_id"] = (pd.to_numeric(comps["RAJ2000"], errors="coerce").round(6).astype(str)
                        + "_"
                        + pd.to_numeric(comps["DEJ2000"], errors="coerce").round(6).astype(str))
    n_frames = int(ph["filename"].nunique())
    min_frac = float(params.get("ensemble_min_frac", 0.6))
    min_seen = max(int(params.get("min_comp", 3)), int(np.ceil(n_frames * min_frac)))

    comp_rows = []
    norm_pieces = []
    for comp_id, g in comps.groupby("comp_id"):
        g = g.drop_duplicates("filename")
        n_seen = len(g)
        med_flux = float(np.nanmedian(pd.to_numeric(g["flux_adu"], errors="coerce")))
        if n_seen < min_seen or not np.isfinite(med_flux) or med_flux <= 0:
            comp_rows.append(dict(comp_id=comp_id, n_seen=n_seen, median_flux=med_flux,
                                  rms_norm=np.nan, weight=0.0, selected=False))
            continue
        gg = g[["filename", "flux_adu", "merr", "RAJ2000", "DEJ2000"]].copy()
        gg["flux_norm"] = pd.to_numeric(gg["flux_adu"], errors="coerce") / med_flux
        rms = float(np.nanstd(gg["flux_norm"] - np.nanmedian(gg["flux_norm"]), ddof=1))
        if not np.isfinite(rms) or rms <= 0:
            weight, selected = 0.0, False
        else:
            weight, selected = 1.0 / (rms ** 2), True
        gg["comp_id"] = comp_id
        gg["weight"] = weight
        norm_pieces.append(gg)
        comp_rows.append(dict(comp_id=comp_id, n_seen=n_seen, median_flux=med_flux,
                              rms_norm=rms, weight=weight, selected=selected,
                              RAJ2000=gg["RAJ2000"].iloc[0], DEJ2000=gg["DEJ2000"].iloc[0]))

    sel = pd.DataFrame(comp_rows)
    sel_path = phot_dir / "comparison_star_selection.csv"
    sel.to_csv(sel_path, index=False)
    sel = sel[sel["selected"] & np.isfinite(sel["weight"]) & (sel["weight"] > 0)]
    if len(sel) < int(params.get("ensemble_min_comp", params.get("min_comp", 3))):
        if log_file:
            _log(log_file, f"  ensemble 생성 생략: 안정 비교성 {len(sel)}개 부족 → {PHOT_DIR}/{sel_path.name}",
                 verbose=verbose, log_type="WARNING")
        return None

    norm = pd.concat(norm_pieces, ignore_index=True)
    norm = norm[norm["comp_id"].isin(sel["comp_id"])]
    ens_rows = []
    for fname, g in norm.groupby("filename"):
        w = pd.to_numeric(g["weight"], errors="coerce").to_numpy(dtype=float)
        y = pd.to_numeric(g["flux_norm"], errors="coerce").to_numpy(dtype=float)
        m = np.isfinite(w) & np.isfinite(y) & (w > 0)
        if m.sum() == 0:
            continue
        ens = float(np.sum(w[m] * y[m]) / np.sum(w[m]))
        ens_err = float(np.sqrt(1.0 / np.sum(w[m])))
        ens_rows.append(dict(filename=fname, ensemble_flux=ens, ensemble_fluxerr=ens_err,
                             n_comp_ensemble=int(m.sum())))
    ens = pd.DataFrame(ens_rows)

    tgt = ph[ph["is_target"]].copy()
    tgt = tgt.drop_duplicates("filename")
    tgt["target_flux_adu"] = pd.to_numeric(tgt["flux_adu"], errors="coerce")
    tgt["target_merr"] = pd.to_numeric(tgt["merr"], errors="coerce")
    med_tgt = float(np.nanmedian(tgt["target_flux_adu"]))
    if not np.isfinite(med_tgt) or med_tgt <= 0:
        return None
    tgt["target_flux_norm"] = tgt["target_flux_adu"] / med_tgt

    # lc(표준 광도곡선)에도 target_merr 가 있어 그대로 병합하면 target_merr_x/_y 로
    # 충돌한다. 프레임별 측광표에서 새로 구한 tgt 의 target_merr 를 권위값으로 쓰므로
    # 병합 전에 lc 쪽 중복 컬럼을 떼어낸다.
    lc_m = lc.drop(columns=["target_merr"]) if "target_merr" in lc.columns else lc
    out = pd.merge(lc_m, ens, on="filename", how="inner")
    out = pd.merge(out, tgt[["filename", "target_flux_adu", "target_flux_norm", "target_merr"]],
                   on="filename", how="inner")
    out = out[(out["ensemble_flux"] > 0) & (out["target_flux_norm"] > 0)].copy()
    if len(out) == 0:
        return None

    out["rel_flux"] = out["target_flux_norm"] / out["ensemble_flux"]
    target_frac_err = pd.to_numeric(out["target_merr"], errors="coerce") / 1.0857362
    ens_frac_err = pd.to_numeric(out["ensemble_fluxerr"], errors="coerce") / out["ensemble_flux"]
    out["rel_flux_err"] = out["rel_flux"] * np.sqrt(target_frac_err ** 2 + ens_frac_err ** 2)
    out["rel_mag"] = -2.5 * np.log10(out["rel_flux"])
    out["rel_mag_err"] = 1.0857362 * out["rel_flux_err"] / out["rel_flux"]
    out = out.sort_values("bjd_tdb")

    out_path = phot_dir / f"{target_name}_lightcurve_ensemble.csv"
    out.to_csv(out_path, index=False)
    if save_logs:
        logs_dir = Path(light_dir) / "logs"
        os.makedirs(logs_dir, exist_ok=True)
        out.to_csv(logs_dir / f"{target_name}_ensemble_phot_stats.csv", index=False)

    if log_file:
        rms = float(np.nanstd(out["rel_flux"] / np.nanmedian(out["rel_flux"]) - 1.0, ddof=1))
        _log(log_file,
             f"  ✓ ensemble 상대측광 저장: 안정 비교성 {len(sel)}개, RMS≈{rms:.5f} "
             f"→ {PHOT_DIR}/{out_path.name}, {PHOT_DIR}/{sel_path.name}",
             verbose=verbose, log_type="SUCCESS")
    return out_path


def _run_photometry_batch(frames, ps1, params, targ, workers=1):
    """현재 params 로 프레임 측광을 수행하고 summary/results 를 반환한다."""
    if workers and workers > 1 and len(frames) > 1:
        with _mp_pool(workers, initializer=_phot_init, initargs=(ps1, params, targ)) as pool:
            results = pool.map(_phot_one_frame, frames)
    else:
        _phot_init(ps1, params, targ)
        results = [_phot_one_frame(f) for f in frames]
    summaries = [r for s, r in results if s in ("ok", "skip")]
    return results, summaries


def optimize_aperture_scale(light_dir, target_name, frames, ps1, params, targ,
                            workers=1, log_file=None, verbose=False):
    """후보 조리개 배율을 실제 측광해 ensemble/PS1 RMS가 가장 낮은 값을 선택한다."""
    candidates = params.get("ap_grid", [])
    if not candidates:
        return params.get("ap_scale", 1.5), None
    base_out = Path(light_dir) / PHOT_DIR / "aperture_grid"
    os.makedirs(base_out, exist_ok=True)
    rows = []
    best = None

    for scale in candidates:
        cand_out = base_out / f"ap_{float(scale):.2f}"
        os.makedirs(cand_out, exist_ok=True)
        cp = dict(params)
        cp["ap_scale"] = float(scale)
        cp["outdir"] = str(cand_out)
        cp["skip_existing"] = False
        cp["dry_run"] = False
        results, summaries = _run_photometry_batch(frames, ps1, cp, targ, workers=workers)
        n_err = sum(1 for s, _ in results if s == "err")
        if not summaries:
            row = dict(ap_scale=float(scale), n_points=0, n_err=n_err,
                       rms_ps1=np.nan, rms_ensemble=np.nan, score=np.nan)
            rows.append(row)
            continue
        lc_c = pd.DataFrame(summaries).sort_values("bjd_tdb")
        lc_c.to_csv(cand_out / f"{target_name}_lightcurve_PS1.csv", index=False)
        rms_ps1 = _lc_rms_flux(lc_c)
        ens_path = None
        rms_ens = np.nan
        if params.get("make_ensemble", True):
            ens_path = build_ensemble_lightcurve(light_dir, target_name, lc_c, cp,
                                                log_file=None, verbose=False,
                                                phot_dir=cand_out, save_logs=False)
            if ens_path and Path(ens_path).exists():
                try:
                    ens_df = pd.read_csv(ens_path)
                    rms_ens = _lc_rms_flux(ens_df)
                except Exception:
                    rms_ens = np.nan
        score = rms_ens if np.isfinite(rms_ens) else rms_ps1
        row = dict(ap_scale=float(scale), n_points=len(lc_c), n_err=n_err,
                   rms_ps1=rms_ps1, rms_ensemble=rms_ens, score=score,
                   ensemble_file=str(ens_path) if ens_path else "")
        rows.append(row)
        if np.isfinite(score) and (best is None or score < best["score"]):
            best = row

    diag = pd.DataFrame(rows)
    diag_path = base_out / "aperture_optimization.csv"
    diag.to_csv(diag_path, index=False)
    if best is None:
        if log_file:
            _log(log_file, f"  최적조리개 선택 실패 → 기본 ap_scale={params.get('ap_scale', 1.5)} 사용",
                 verbose=verbose, log_type="WARNING")
        return params.get("ap_scale", 1.5), str(diag_path)
    if log_file:
        _log(log_file,
             f"  ✓ 최적조리개 선택: ap_scale={best['ap_scale']:.2f}, "
             f"score(RMS)={best['score']:.6f} → {PHOT_DIR}/aperture_grid/{diag_path.name}",
             verbose=verbose, log_type="SUCCESS")
    return float(best["ap_scale"]), str(diag_path)


def process_light_folder(light_dir, params, dry_run=False, verbose=False,
                         log_file=None, workers=1, skip_existing=False, input_mode="auto"):
    light_dir = Path(light_dir)
    # 측광 입력 폴더 선택:
    #   nightsky = 02_01 nsflat 보정본(reduced_nightsky/)만 사용(없으면 측광 생략)
    #   reduced  = 기존 reduced/ 사용
    #   auto(기본) = reduced_nightsky/ 있으면 우선, 없으면 reduced/ 폴백
    nsky_dir = light_dir / _astro_utilities.reduced_nightsky_dir
    red_dir = light_dir / _astro_utilities.reduced_dir
    has_nsky = nsky_dir.exists() and bool(glob(str(nsky_dir / "*.fit*")))
    if input_mode == "nightsky":
        if not has_nsky:
            _log(log_file, "  reduced_nightsky/ 없음 → 측광 생략 (nsflat 선행 필요; --input reduced 로 reduced 사용 가능)",
                      verbose=verbose, log_type="WARNING")
            return 0
        reduced_dir = nsky_dir
    elif input_mode == "reduced":
        reduced_dir = red_dir
    else:  # auto
        reduced_dir = nsky_dir if has_nsky else red_dir
    if not reduced_dir.exists():
        _log(log_file, "  reduced/ 없음 → 측광 생략", verbose=verbose, log_type="WARNING")
        return 0
    frames = sorted(glob(str(reduced_dir / "*.fit*")))
    if not frames:
        _log(log_file, f"  {reduced_dir.name} 프레임 없음", verbose=verbose, log_type="WARNING")
        return 0
    _log(log_file, f"  측광 입력: {reduced_dir.name}/ ({len(frames)}장)",
              verbose=verbose, log_type="INFO")

    target_name = light_dir.name.split("_")[0]
    with fits.open(frames[0]) as hdul:
        sample_hdr = hdul[0].header
        ny, nx = hdul[0].data.shape
        pixscale = float(sample_hdr.get("PIXSCALE",
                         _astro_utilities.calPixScale(sample_hdr.get("FOCALLEN", 1000),
                                                      sample_hdr.get("XPIXSZ", 5.4),
                                                      sample_hdr.get("XBINNING", 1))))
    ra, dec, src = _target_coord(target_name, sample_hdr, verbose=verbose)
    if ra is None:
        _log(log_file, f"  타깃 좌표 확인 실패: {target_name} → 측광 생략",
                  verbose=verbose, log_type="ERROR")
        return 0
    _log(log_file, f"  타깃 {target_name} ({ra:.4f}, {dec:.4f}) [{src}], 프레임 {len(frames)}장",
              verbose=verbose, log_type="INFO")

    if dry_run:
        _log(log_file, f"  (dry-run) PS1 비교측광 예정 {len(frames)}장 → {PHOT_DIR}/",
                  verbose=verbose, log_type="INFO")
        return len(frames)

    # 시야 반경(대각선 절반) 기준 PS1 1회 질의
    fov_arcmin = (np.hypot(nx, ny) * pixscale / 60.0) / 2.0 * 1.1
    ps1 = query_ps1(ra, dec, fov_arcmin)
    if ps1 is None or len(ps1) == 0:
        _log(log_file, "  PS1 질의 결과 없음 → 측광 생략", verbose=verbose, log_type="ERROR")
        return 0
    _log(log_file, f"  PS1 비교성 후보 {len(ps1)}개 (반경 {fov_arcmin:.1f}')",
              verbose=verbose, log_type="INFO")

    # 비교측광 부적합 별 제거 + Johnson-Cousins 변환 (ysphotutilpy 이식, 폴더당 1회)
    reject_cfg = dict(params.get("reject_cfg", {}))
    if reject_cfg.get("group_minsep", 0.0) <= 0:   # auto: 4×QC_FWHM px
        reject_cfg["group_minsep"] = 4.0 * float(params.get("qc_fwhm", 6.0))
    sample_wcs = None
    if "CRVAL1" in sample_hdr:
        try:
            sample_wcs = WCS(sample_hdr)
        except Exception:
            sample_wcs = None
    ps1 = reject_comparison_stars(ps1, sample_wcs, reject_cfg, log_file=log_file, verbose=verbose)
    if len(ps1) == 0:
        _log(log_file, "  정제 후 비교성 없음 → 측광 생략", verbose=verbose, log_type="ERROR")
        return 0

    # Gaia DR3 1회 질의 — 프레임마다 솔빙 잔차(가장자리 왜곡)를 적합하는 데 쓴다.
    # 시야는 폴더 안에서 거의 같으므로(디더링 허용) 폴더당 한 번이면 충분하다.
    gaia_df = None
    if params.get("refine_wcs", True):
        gmax = float(params.get("wcs_gmax", 18.0))
        try:
            gaia_df = _load_det()._gaia_query(SkyCoord(ra, dec, unit="deg"),
                                              fov_arcmin / 60.0 * 1.25, gmax,
                                              log_files=log_file, verbose=verbose)
            # 조밀한 시야에서는 사다리가 상한을 낮춰 성공하므로, 요청값이 아니라
            # 실제로 쓴 상한을 남긴다(논문 보고용).
            g_used = gaia_df.attrs.get("gaia_gmax_used", gmax)
            _log(log_file, f"  Gaia DR3 기준성 {len(gaia_df)}개 (G<{g_used:g}"
                           + (f", 요청 G<{gmax:g}에서 낮춤" if g_used < gmax else "")
                           + ") — 가장자리 왜곡 보정용",
                      verbose=verbose, log_type="INFO")
        except Exception as e:
            _log(log_file, f"  Gaia 조회 실패 → WCS 보정 없이 진행: {e!r}",
                      verbose=verbose, log_type="WARNING")
            gaia_df = None

    p = dict(params)
    p["outdir"] = str(light_dir / PHOT_DIR)
    p["dry_run"] = dry_run
    p["skip_existing"] = skip_existing
    p["use_jc"] = reject_cfg.get("use_jc", True)
    p["_gaia"] = gaia_df
    targ = dict(name=target_name, ra=ra, dec=dec)

    # 고정 조리개 반경 결정 (fixed-ap 모드, 기본 auto):
    # 프레임별 r_ap=1.5×FWHM(t)는 조리개 면적이 시상과 함께 변해 트랜짓 깊이를
    # ~4배 부풀리는 계통오차를 만든다(WASP-52b 검증). 밤 중앙 FWHM 기반의
    # 고정 반경으로 대체한다. --fixed-ap off 로 구버전 동작.
    fmode = str(params.get("fixed_ap", "auto")).lower()
    if fmode not in ("off", "false", "0", "none", ""):
        if fmode not in ("auto", "true", "on"):
            try:
                p["fixed_r_ap"] = max(6.0, float(fmode))
            except ValueError:
                fmode = "auto"
        if "fixed_r_ap" not in p:
            fwhms = []
            for fp_s in frames[:: max(1, len(frames) // 9)][:9]:
                try:
                    _g, _m, qm_s = _astro_utilities.assess_fits_quality(
                        fp_s, fwhm_init=p.get("qc_fwhm", 6.0), verbose=False, plot=False)
                    v = qm_s.get("median_fwhm")
                    if v and np.isfinite(v) and v > 1:
                        fwhms.append(float(v))
                except Exception:
                    continue
            med_fwhm = float(np.median(fwhms)) if fwhms else float(p.get("qc_fwhm", 6.0))
            # 3.5×중앙FWHM(최소 12px): 수동 검증(r=24px≈4×FWHM)에서 계통 소멸 확인.
            # 큰 조리개는 잡음이 늘지만 시상 의존 손실(깊이 왜곡)을 없애 정확도 우선.
            p["fixed_r_ap"] = max(12.0, round(3.5 * med_fwhm, 1))
        # 고정 조리개에서는 조리개 격자 최적화(스케일 탐색)가 무의미하므로 생략
        p["optimize_aperture"] = False
        _log(log_file, f"  고정 조리개 사용: r_ap={p['fixed_r_ap']:.1f}px "
                       f"(모드={fmode}) — FWHM 스케일 조리개 계통오차 회피",
             verbose=verbose, log_type="INFO")

    if p.get("optimize_aperture", False):
        best_scale, _diag_path = optimize_aperture_scale(
            light_dir, target_name, frames, ps1, p, targ,
            workers=workers, log_file=log_file, verbose=verbose)
        p["ap_scale"] = best_scale
        # 최종 산출물은 선택된 조리개로 반드시 다시 쓴다.
        p["skip_existing"] = False

    results, summaries = _run_photometry_batch(frames, ps1, p, targ, workers=workers)

    n_skip = sum(1 for s, _ in results if s == "skip")
    n_err = sum(1 for s, _ in results if s == "err")
    for s, info in results:
        if s == "err" and log_file:
            _log(log_file, f"  ✗ 측광 실패: {info}", verbose=verbose, log_type="ERROR")

    if summaries:
        os.makedirs(p["outdir"], exist_ok=True)
        lc = pd.DataFrame(summaries).sort_values("bjd_tdb")
        lc_path = Path(p["outdir"]) / f"{target_name}_lightcurve_PS1.csv"
        lc.to_csv(lc_path, index=False)
        # 프레임별 통곗값을 logs/ 에도 저장
        logs_dir = light_dir / "logs"
        os.makedirs(logs_dir, exist_ok=True)
        lc.to_csv(logs_dir / f"{target_name}_phot_stats.csv", index=False)
        n_good = int(lc["qc_good"].sum()) if "qc_good" in lc else 0
        _log(log_file,
                  f"  ✓ 측광 완료 {len(summaries)}장 (QC양품 {n_good}, 스킵 {n_skip}, 실패 {n_err}) "
                  f"→ {PHOT_DIR}/{lc_path.name}, logs/{target_name}_phot_stats.csv",
                  verbose=verbose, log_type="SUCCESS")
        _log_wcs_coverage(lc, log_file, verbose)
        if params.get("make_ensemble", True):
            try:
                build_ensemble_lightcurve(light_dir, target_name, lc, params,
                                          log_file=log_file, verbose=verbose)
            except Exception as e:
                _log(log_file, f"  (ensemble 상대측광 생성 실패, 무시): {e!r}",
                          verbose=verbose, log_type="WARNING")
        # 측광 진단 이미지(폴더당 3종) 저장
        if params.get("save_plots", True):
            try:
                save_diagnostic_plots(light_dir, reduced_dir, lc, p, log_file=log_file, verbose=verbose)
            except Exception as e:
                _log(log_file, f"  (진단 이미지 저장 실패, 무시): {e!r}",
                          verbose=verbose, log_type="WARNING")
    return len(summaries)


#%%
def parse_args(argv=None):
    p = argparse.ArgumentParser(description="C3-EXO PS1 비교측광·표준화 (+QC) 파이프라인")
    p.add_argument("--target", default=None, help="특정 대상만 (예: HAT-P-12b). 미지정 시 전체")
    p.add_argument("--dry-run", default="false", help="동작만 확인(측광/저장 안 함)")
    p.add_argument("--verbose", default="true")
    p.add_argument("--basedir", default=None, help="데이터 루트 직접 지정")
    p.add_argument("--workers", type=int, default=_default_workers(),
                   help=f"병렬 워커 수 (기본 {_default_workers()})")
    p.add_argument("--force", default="false", help="기존 결과 무시하고 재측광")
    p.add_argument("--skip-existing", default="true",
                   help="이미 측광된(결과 CSV 존재) 폴더/프레임은 스킵(기본 true). --force true 면 재측광")
    p.add_argument("--input", default="auto", choices=["auto", "nightsky", "reduced"],
                   help="측광 입력 폴더: nightsky=reduced_nightsky/만, reduced=reduced/, "
                        "auto=nightsky 있으면 우선(기본)")
    p.add_argument("--mag-min", type=float, default=10.0, help="PS1 비교성 최소 등급")
    p.add_argument("--mag-max", type=float, default=17.0, help="PS1 비교성 최대 등급")
    p.add_argument("--emax", type=float, default=0.10, help="PS1 등급오차 상한")
    p.add_argument("--nd-min", type=int, default=5, help="PS1 검출 횟수(Nd) 하한")
    p.add_argument("--min-comp", type=int, default=3, help="zeropoint 산출 최소 비교성 수")
    p.add_argument("--err-max", type=float, default=0.5, help="비교성 측광오차 상한")
    p.add_argument("--qc-fwhm", type=float, default=6.0, help="QC/검출 FWHM(px)")
    p.add_argument("--sat-adu", type=float, default=58000.0,
                   help="타깃 피크 포화 판정 임계 ADU (이상이면 qc_good=False, 기본 58000)")
    p.add_argument("--fixed-ap", default="auto",
                   help="고정 조리개: auto(밤 중앙 FWHM×2.2), 숫자(px 직접), off(구버전 FWHM 스케일)")
    p.add_argument("--ap-scale", type=float, default=1.5,
                   help="조리개 반경 배율: r_ap=max(2, ap_scale×FWHM), 기본 1.5")
    p.add_argument("--optimize-aperture", default="true",
                   help="후보 조리개 배율을 실제 측광해 RMS 최소 배율 자동 선택(기본 true)")
    p.add_argument("--ap-grid", default="1.0,1.2,1.5,1.8,2.0,2.5",
                   help="최적조리개 후보 ap_scale 목록(쉼표 구분)")
    p.add_argument("--ann-in-scale", type=float, default=4.0,
                   help="하늘 annulus 안쪽 반경 배율(FWHM 기준), 기본 4.0")
    p.add_argument("--ann-out-scale", type=float, default=6.0,
                   help="하늘 annulus 바깥 반경 배율(FWHM 기준), 기본 6.0")
    p.add_argument("--make-ensemble", default="true",
                   help="고정 비교성 앙상블 상대광도곡선도 생성(기본 true)")
    p.add_argument("--ensemble-min-frac", type=float, default=0.6,
                   help="ensemble 비교성이 전체 프레임 중 검출되어야 하는 최소 비율(기본 0.6)")
    p.add_argument("--ensemble-min-comp", type=int, default=3,
                   help="ensemble 산출에 필요한 안정 비교성 최소 개수(기본 3)")
    # 비교성 정제(ysphotutilpy 알고리즘 이식)
    p.add_argument("--reject-flags", default="true",
                   help="PS1 objInfoFlag 로 변광성/QSO/트랜션트/소행성/은하(EXT) 제거(기본 true)")
    p.add_argument("--star-galaxy", default="true",
                   help="Kron 기준(imag-iKmag>0.05)으로 은하 제거=별-은하 분리(기본 true)")
    p.add_argument("--reject-blended", default="true",
                   help="서로 근접(min_sep px)한 별 무리를 KD-tree 근접쌍 탐색으로 제거(기본 true)")
    p.add_argument("--group-minsep", type=float, default=0.0,
                   help="블렌딩 판정 최소분리[px]. 0이면 자동(4×qc-fwhm)")
    p.add_argument("--blend-frac", type=float, default=0.10,
                   help="블렌딩 판정 플럭스 기여 하한. 이웃이 후보 밝기의 이 비율 이상 기여할 때만 "
                        "오염으로 본다(기본 0.10 = Δm 2.5). 작게 잡을수록 많이 제거된다")
    p.add_argument("--blend-min-keep", type=int, default=10,
                   help="블렌딩 제거 후 등급창 안에 남는 비교성 하한. 미달이면 제거를 취소한다(기본 10)")
    p.add_argument("--jc-transform", default="true",
                   help="PS1 g,r→Johnson-Cousins B/V/Rc(Tonry+2012) 변환등급으로 비교(기본 true)")
    p.add_argument("--refine-wcs", default="true",
                   help="Gaia DR3 로 프레임별 솔빙 잔차를 저차 다항식 적합해 카탈로그→픽셀 "
                        "변환에 반영(기본 true). 시야 위치 의존 오차(중심 ~0.4″, 가장자리 ~1.7″)를 "
                        "제거한다. 04_02(소행성)와 같은 코드 경로. false 면 구버전 동작.")
    p.add_argument("--wcs-order", type=int, default=2, help="WCS 잔차 다항식 차수(기본 2)")
    p.add_argument("--wcs-gmax", type=float, default=18.0, help="WCS 보정용 Gaia 등급 상한")
    p.add_argument("--wcs-min-star", type=int, default=20,
                   help="WCS 보정 적합 최소 별 수(미만이면 그 프레임은 보정 생략)")
    p.add_argument("--save-plots", default="true",
                   help="폴더당 진단 이미지(finder·zeropoint·광도곡선) 저장 → Phot_PS1/diag/ (기본 true)")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    dry_run = _str2bool(args.dry_run)
    verbose = _str2bool(args.verbose)
    force = _str2bool(args.force)
    skip_existing = _str2bool(args.skip_existing) and not force
    workers = max(1, int(args.workers))

    log_dir = "logs/"
    os.makedirs(log_dir, exist_ok=True)
    stem = os.path.basename(__file__)[:-3]
    log_file = f"{log_dir}{stem}.log"
    print(f"log_file: {log_file}")

    reject_cfg = dict(reject_flags=_str2bool(args.reject_flags),
                      star_galaxy=_str2bool(args.star_galaxy),
                      reject_blended=_str2bool(args.reject_blended),
                      group_minsep=args.group_minsep,
                      blend_frac=args.blend_frac,
                      blend_min_keep=args.blend_min_keep,
                      # 블렌딩 판정 대상을 비교성 등급창으로 한정하기 위해 함께 넘긴다
                      magmin=args.mag_min, magmax=args.mag_max,
                      use_jc=_str2bool(args.jc_transform))
    ap_grid = [float(x.strip()) for x in str(args.ap_grid).split(",") if x.strip()]
    params = dict(magmin=args.mag_min, magmax=args.mag_max, emax=args.emax,
                  nd_min=args.nd_min, min_comp=args.min_comp, err_max=args.err_max,
                  qc_fwhm=args.qc_fwhm, sat_adu=args.sat_adu, fixed_ap=args.fixed_ap,
                  reject_cfg=reject_cfg,
                  ap_scale=args.ap_scale, ann_in_scale=args.ann_in_scale,
                  ann_out_scale=args.ann_out_scale,
                  optimize_aperture=_str2bool(args.optimize_aperture),
                  ap_grid=ap_grid,
                  make_ensemble=_str2bool(args.make_ensemble),
                  ensemble_min_frac=args.ensemble_min_frac,
                  ensemble_min_comp=args.ensemble_min_comp,
                  refine_wcs=_str2bool(args.refine_wcs), wcs_order=args.wcs_order,
                  wcs_gmax=args.wcs_gmax, wcs_min_star=args.wcs_min_star,
                  save_plots=_str2bool(args.save_plots))

    BASEDIR = get_basedir(args.basedir)
    PROJ = BASEDIR / PROJECT
    target_dirs = [PROJ / args.target] if args.target else \
        [Path(d) for d in get_doing_dirs(PROJ, recursive=False)]

    light_folders = []
    for td in target_dirs:
        if not td.exists():
            continue
        for d in get_doing_dirs(td, recursive=False):
            if "_LIGHT_" in Path(d).name:
                light_folders.append(Path(d))
    light_folders = sorted(light_folders)

    write_section_log(log_file, f"PS1 비교측광·표준화 시작 (workers={workers}, dry_run={dry_run})",
                      verbose=verbose)
    _log(log_file, f"BASEDIR={BASEDIR} / 관측폴더 {len(light_folders)}개",
              verbose=verbose, log_type="INFO")
    if dry_run:
        print(">>> DRY-RUN 모드")

    err_log_file = f"{log_dir}{stem}_err.log"
    for idx, light_dir in enumerate(light_folders, 1):
        folder_log, folder_err_log = _folder_log_paths(light_dir, stem)
        log_files = [log_file, folder_log]
        err_log_files = [err_log_file, folder_err_log]
        _log(log_files, f"[{idx}/{len(light_folders)}] {light_dir.name}",
                  verbose=verbose, log_type="INFO")
        lc_path = light_dir / PHOT_DIR / f"{light_dir.name.split('_')[0]}_lightcurve_PS1.csv"
        if lc_path.exists() and skip_existing and not dry_run:
            _log(log_files, "  이미 측광 결과 존재 → 스킵(--force 로 재수행)",
                      verbose=verbose, log_type="INFO")
            continue
        try:
            process_light_folder(light_dir, params, dry_run=dry_run, verbose=verbose,
                                  log_file=log_files, workers=workers, skip_existing=skip_existing,
                                  input_mode=args.input)
        except Exception as err:
            _log_error(err_log_files, err, verbose=verbose)
            _log(log_files, f"  ✗ 처리 오류: {light_dir.name}", verbose=verbose, log_type="ERROR")

    write_section_log(log_file, "PS1 비교측광·표준화 완료", verbose=verbose)


if __name__ == "__main__":
    main()
