"""
02_03_exoplanet_transit_fit_EXOTIC.py
@author: Kiehyun Park

02_02(PS1 비교측광)가 만든 광도곡선(<target>_lightcurve_PS1.csv)에 EXOTIC(EXOplanet
Transit Interpretation Code, github.com/rzellem/EXOTIC)의 ELCA 트랜짓 모델을 적합한다.

  1) [load]  <light_dir>/Phot_PS1/<target>_lightcurve_PS1.csv 로드, QC 양품만 사용
논문 대응: paper_02 sub/2-Methods.tex 의 트랜짓 모형·MCMC 문단과 '적합의 두 가지 측면
  은 검출을 세는 방식에' 문단, paper_01 sub/2-Methods.tex 의 적합 절.
  깊이 사전분포 상한은 문헌 비의존 고정값이어야 한다(02_04 의 --rprs-hi 와 일치).
  2) [prior] NASA Exoplanet Archive 에서 궤도/항성 파라미터 조회(_astro_utilities.NASAExoplanetArchive),
             관측 기준시각 부근으로 기준 통과시각(tmid)을 공전주기만큼 전파
  3) [ld]    _transit_model.claret_quad_ld 로 quadratic limb darkening 계수 계산
             (Claret&Bloemen 2011 표를 최초 1회 받아 캐시 후 (Teff,logg,[Fe/H])로 보간)
  4) [fit]   _transit_model.lc_fitter 로 트랜짓 모델 적합(기본 mode=ns=native MCMC)
             자유 변수: rprs(Rp/Rs), tmid (옵션: --fit-inc 로 inc 추가)
  5) [save]  <light_dir>/Transit_EXOTIC/ 에 최적합 그림 + corner 그림 + 파라미터 CSV 저장

주의: 폴더 구조상 같은 타깃/같은 날짜라도 망원경(광학계/CCD/bin)이 다르면 별도의
"<target>_LIGHT_-_..." 폴더로 나뉘며, 본 스크립트는 그 폴더들을 각각 "독립적으로" 적합한다.
즉 여러 망원경 데이터를 하나로 합쳐(joint fit) Rp/Rs·Tmid 를 구하지는 않는다(추후 확장 가능).

외부 트랜짓 패키지 불필요: exotic/pylightcurve 대신 _transit_model.py(순수 numpy/scipy/astropy)를 사용.
(Claret LD 표만 최초 1회 VizieR 에서 받아 ~/.parks_astro_cache 에 캐시)

사용 예:
    python 02_03_exoplanet_transit_fit_EXOTIC.py                       # C3-EXO 전체
    python 02_03_exoplanet_transit_fit_EXOTIC.py --target HAT-P-12b
    python 02_03_exoplanet_transit_fit_EXOTIC.py --dry-run true        # 동작만 확인(적합 없이 우선순위값만 로그)
    python 02_03_exoplanet_transit_fit_EXOTIC.py --mode lm             # 빠른 미리보기(불확실도 없음)
    python 02_03_exoplanet_transit_fit_EXOTIC.py --fit-inc true        # 궤도 경사각도 자유 변수로 적합
"""
#%%
import os
import argparse
from pathlib import Path

import math

import numpy as np
import pandas as pd

# matplotlib 는 화면 없는 서버/배치 실행 환경에서도 그림을 저장할 수 있도록
# pyplot 을 import 하기 "전에" 반드시 비대화형 백엔드(Agg)로 고정해야 한다.
# (exotic.api.elca 내부에서도 pyplot 을 import 하므로, 그보다 먼저 설정해야 효과가 있음)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from astropy.time import Time
from astropy.coordinates import SkyCoord, EarthLocation, AltAz
import astropy.units as u

# 트랜짓 적합 엔진과 limb darkening 계산을 exotic/pylightcurve 대신 프로젝트 자체 구현
# (_transit_model.py)으로 대체. 순수 numpy/scipy/astropy 기반이라 외부 의존성이 없다.
#   lc_fitter : (시간, 상대플럭스, 오차, airmass, prior, bounds, mode) 로 트랜짓 모델을 적합
#               (mode='ns' → native affine-invariant MCMC, 'lm' → scipy least_squares).
#   claret_quad_ld : (Teff, logg, [Fe/H], 필터) → quadratic limb darkening 계수(u1,u2)
#               (Claret&Bloemen 2011 VizieR 표를 최초 1회 받아 캐시 후 보간).
from _transit_model import lc_fitter, claret_quad_ld, null_fit_chi2

import _astro_utilities
import _Python_utilities
from _Python_utilities import write_log, write_error_log, write_section_log
from config import get_basedir, get_doing_dirs

PROJECT = "C3-EXO"
PHOT_DIR = "Phot_PS1"           # 02_02 의 출력 폴더 (본 스크립트의 입력으로 사용)
TRANSIT_DIR = "Transit_EXOTIC"  # 본 스크립트가 결과(그림/CSV)를 저장하는 폴더

# 관측지(GSHS) 좌표 - 02_02 와 동일한 값. airmass(대기질량) 계산에 사용.
LOCATION = EarthLocation(lon=127.005 * u.deg, lat=37.308889 * u.deg, height=101 * u.m)

def _str2bool(s):
    # argparse 의 --dry-run true/false 같은 문자열 인자를 bool 로 변환.
    return str(s).lower() in ("true", "1", "yes", "y")


def _folder_log_paths(light_dir, stem):
    """관측 폴더(light_dir) 안에 logs/ 를 만들고, 그 폴더 전용 (로그, 에러로그) 경로를 반환.

    02_01/02_02 와 동일한 규칙: 전역 logs/ 뿐 아니라, 처리한 "각 관측 폴더 아래"에도
    logs/02_03_exoplanet_transit_fit_EXOTIC.log 를 남겨서, 그 폴더만 봐도 처리 이력을
    바로 확인할 수 있게 한다."""
    folder_log_dir = Path(light_dir) / "logs"
    os.makedirs(folder_log_dir, exist_ok=True)
    return str(folder_log_dir / f"{stem}.log"), str(folder_log_dir / f"{stem}_err.log")


def _log(log_files, message, verbose=True, log_type="INFO"):
    """log_files(단일 경로 또는 리스트) 모두에 같은 메시지를 기록한다.
    log_files 로 [전역로그, 폴더로그] 처럼 리스트를 넘기면 두 파일 모두에 기록되고,
    화면(콘솔) 출력은 메시지가 중복 표시되지 않도록 첫 번째 파일 기록 시 1회만 한다."""
    files = [f for f in (log_files if isinstance(log_files, (list, tuple)) else (log_files,)) if f]
    for i, lf in enumerate(files):
        write_log(lf, message, verbose=(verbose and i == 0), log_type=log_type)


def _log_error(log_files, exception, verbose=True):
    """예외 traceback 을 log_files 모두(전역+폴더)에 기록. 사용법은 _log() 와 동일."""
    files = [f for f in (log_files if isinstance(log_files, (list, tuple)) else (log_files,)) if f]
    for i, lf in enumerate(files):
        write_error_log(lf, exception, verbose=(verbose and i == 0))


def _num(x):
    """NASA Exoplanet Archive 에서 받은 값(문자열/NaN/None 섞여 있을 수 있음)을
    사용하기 편한 float 또는 None(값 없음)으로 정규화한다."""
    try:
        if x is None:
            return None
        v = float(x)
        return None if np.isnan(v) else v
    except (TypeError, ValueError):
        return None


#%%
#########################################
# limb darkening / airmass 보조 함수
#########################################
def _limb_darkening(teff, logg, feh, filt):
    """항성 파라미터(표면온도 teff, 표면중력 logg, 금속함량 feh)와 관측 필터로부터
    4-parameter(claret 비선형) limb darkening 계수 u0~u3 을 계산한다.

    limb darkening(주연감광)이란 별의 원반을 봤을 때 중심보다 가장자리가 어두워 보이는
    현상으로, 트랜짓 광도곡선의 "모양"(특히 진입/진출부의 곡률)에 영향을 준다. 이 계수를
    정확히 넣어줘야 트랜짓 모델이 실제 관측 곡선의 모양과 잘 맞는다.

    반환: (u0, u1, u2, u3, 실제 사용된 Claret 필터명, 오류메시지|None).
    트랜짓 모델은 quadratic LD 만 쓰므로 (u0,u1)=Claret quadratic(u1,u2), (u2,u3)=0 으로 채운다.
    표 다운로드 실패/미지원 필터 등이면 claret_quad_ld 가 기본값(0.3,0.3)과 오류메시지를 준다."""
    u1q, u2q, cband, err = claret_quad_ld(teff, logg, feh, filt)
    return float(u1q), float(u2q), 0.0, 0.0, cband, err


def _compute_airmass(time_arr, ra, dec):
    """관측 시각(BJD_TDB) 배열에 대해 근사 대기질량(airmass = sec(천정거리))을 계산한다.

    별이 지평선에 가까울수록(고도가 낮을수록) 대기를 더 두껍게 통과하며 빛이 감쇠되는데,
    이 효과가 시간에 따라 서서히 변하면서 광도곡선에 완만한 추세(trend)를 만든다.
    EXOTIC 의 lc_fitter 는 model *= a1 * exp(a2 * airmass) 형태로 이 추세를 보정하므로,
    실제 시각/좌표로부터 계산한 airmass 를 넘겨줘야 트랜짓 신호와 대기 감쇠 추세를
    올바르게 분리해낼 수 있다."""
    times = Time(time_arr, format="jd", scale="tdb", location=LOCATION)
    altaz = SkyCoord(ra=ra * u.deg, dec=dec * u.deg).transform_to(AltAz(obstime=times, location=LOCATION))
    return altaz.secz.value


#%%
#########################################
# 대상 1개 광도곡선 → 트랜짓 적합
#########################################
def fit_transit(light_dir, params, dry_run=False, verbose=False, log_file=None, band=None):
    """light_dir/Phot_PS1/<target>_lightcurve_PS1.csv 를 읽어 EXOTIC ELCA 로 트랜짓 적합.
    결과(그림/파라미터 CSV)는 light_dir/Transit_EXOTIC/ 에 저장.

    light_dir 는 "<target>_LIGHT_-_<날짜>_-_<광학계>_<CCD>_-_<bin>" 형태의 폴더 1개이며,
    이 함수는 그 폴더 "하나"에 대해서만 독립적으로 적합을 수행한다(다른 날짜/다른 망원경
    폴더와는 무관하게 각자 따로 처리됨 - 파일 상단 주석 참고).

    band 를 주면(예: "R", "V") 그 필터의 프레임"만"으로 적합하는 밴드별(single-band) 적합이
    된다. 활동성 항성(예: WASP-52)의 흑점 색차 효과 점검처럼 밴드 간 깊이 차이를 비교할 때
    쓴다. 이때 limb darkening 도 그 밴드로 계산하고, 모든 산출물 이름에 _<band> 접미사가
    붙어 기존 밴드 결합 결과를 덮어쓰지 않는다. band=None(기본)이면 기존과 완전히 동일."""
    light_dir = Path(light_dir)
    target_name = light_dir.name.split("_")[0]
    # 밴드별 적합이면 산출물 이름에 _<band> 접미사를 붙여 결합 적합 결과와 구분한다.
    out_stem = f"{target_name}_{band}" if band else target_name

    # ---------------------------------------------------------------
    # 1) 02_02 가 만들어 둔 광도곡선 CSV 로드
    # ---------------------------------------------------------------
    phot_source = params.get("phot_source", "auto")
    ps1_path = light_dir / PHOT_DIR / f"{target_name}_lightcurve_PS1.csv"
    ens_path = light_dir / PHOT_DIR / f"{target_name}_lightcurve_ensemble.csv"
    if phot_source == "ensemble":
        lc_path = ens_path
    elif phot_source == "ps1":
        lc_path = ps1_path
    else:
        lc_path = ens_path if ens_path.exists() else ps1_path
    if not lc_path.exists():
        _log(log_file, f"  {lc_path.name} 없음 → 트랜짓 적합 생략 (02_02 선행 필요)",
             verbose=verbose, log_type="WARNING")
        return None

    df = pd.read_csv(lc_path)
    # qc_good: 02_02 단계에서 판정한 프레임 품질(별 검출/트레일링/구름 등). 불량 프레임은 제외.
    if "qc_good" in df.columns:
        df = df[df["qc_good"].astype(bool)]
    # 밴드별 적합: 요청한 필터의 프레임만 남긴다.
    if band:
        if "filter" not in df.columns:
            _log(log_file, f"  'filter' 열 없음 → 밴드별({band}) 적합 불가, 생략",
                 verbose=verbose, log_type="WARNING")
            return None
        df = df[df["filter"].astype(str).str.strip() == band]
        if df.empty:
            _log(log_file, f"  {band} 밴드 프레임 0개 → 생략", verbose=verbose, log_type="WARNING")
            return None
    use_ensemble = {"rel_flux", "rel_flux_err"}.issubset(df.columns)
    if use_ensemble:
        # ensemble CSV 는 이미 target / comparison-ensemble 상대플럭스 형태다.
        df = df.dropna(subset=["bjd_tdb", "rel_flux", "rel_flux_err"])
    else:
        # PS1 CSV 는 표준화등급을 상대플럭스로 변환해서 적합한다.
        df = df.dropna(subset=["bjd_tdb", "target_std_mag", "target_std_err"])
    # 시간 순서로 정렬(트랜짓 모델/그래프 모두 시간 순서를 가정).
    df = df.sort_values("bjd_tdb").reset_index(drop=True)
    if len(df) < params["min_points"]:
        _log(log_file, f"  유효 측광점 {len(df)}개 (< {params['min_points']}) → 생략",
             verbose=verbose, log_type="WARNING")
        return None

    # ---------------------------------------------------------------
    # 2) NASA Exoplanet Archive 에서 이 타깃의 공개 궤도/항성 파라미터 조회
    #    (트랜짓 모델을 처음부터 어림값 없이 데이터만으로 맞추는 것은 사실상 불가능하므로,
    #     발표된 값을 "초기값(prior)"이자 "고정값"으로 사용하고, 일부만 자유 변수로 둔다)
    # ---------------------------------------------------------------
    orbital = _astro_utilities.NASAExoplanetArchive().get_exoplanet_orbital_info(target_name.replace("-", " "))
    if not orbital:
        _log(log_file, f"  {target_name} 궤도정보 조회 실패 → 생략", verbose=verbose, log_type="ERROR")
        return None

    per = _num(orbital.get("pl_orbper"))     # 공전주기 [일]
    tmid0 = _num(orbital.get("pl_tranmid"))  # 문헌상 기준 통과시각(에폭) [BJD]
    # 이 둘이 없으면 "이번 관측의 트랜짓이 언제 일어났을지" 예측할 방법이 없으므로 적합 불가.
    if not per or not tmid0:
        _log(log_file, f"  {target_name}: 공전주기/기준 통과시각 없음 → 생략",
             verbose=verbose, log_type="ERROR")
        return None

    notes = []  # 기본값으로 대체한 항목들을 모아 로그에 함께 남기기 위한 비고 목록

    # Rp/Rs(행성 반지름/항성 반지름 비): 없으면 transit depth(%)로부터 역산(depth ≈ (Rp/Rs)^2),
    # 그마저 없으면 통계적으로 흔한 값(0.1)을 임시로 사용(적합 과정에서 자유 변수로 보정됨).
    rprs = _num(orbital.get("pl_ratror"))
    if not rprs or rprs <= 0:
        trandep = _num(orbital.get("pl_trandep"))
        if trandep and trandep > 0:
            rprs = float(np.sqrt(trandep / 100.0))
            notes.append(f"Rp/Rs 없음 → transit depth {trandep}%에서 역산")
        else:
            rprs = 0.1
            notes.append("Rp/Rs, transit depth 모두 없음 → 기본값 0.1 사용")
    ars = _num(orbital.get("pl_ratdor")) or 10.0      # a/Rs: 궤도 긴반지름/항성 반지름 비
    inc = _num(orbital.get("pl_orbincl")) or 90.0     # 궤도 경사각 [도] (90=중심통과)
    ecc = _num(orbital.get("pl_orbeccen")) or 0.0     # 이심률(원궤도=0)
    omega = _num(orbital.get("pl_orblper")) or 0.0    # 근일점 편각 [도]
    teff = _num(orbital.get("st_teff")) or 5778.0     # 항성 표면온도 [K] (기본값=태양)
    logg = _num(orbital.get("st_logg")) or 4.5        # 항성 표면중력 log(g)
    feh = _num(orbital.get("st_met")) or 0.0          # 항성 금속함량 [Fe/H]
    ra = _num(orbital.get("ra"))                      # 항성 적경 [deg] (airmass 계산용)
    dec = _num(orbital.get("dec"))                    # 항성 적위 [deg]

    # ---------------------------------------------------------------
    # 3) 측광 데이터(등급) → 트랜짓 모델이 다루는 "상대 플럭스(1=트랜짓 없을 때)"로 변환
    #    등급차 -> 플럭스비 공식: flux = 10^(-0.4*Δmag)
    #    오차 전파: dflux/flux = ln(10)/2.5 * dmag  (등급오차를 플럭스오차로 환산)
    # ---------------------------------------------------------------
    time_arr = df["bjd_tdb"].to_numpy(dtype=float)
    if use_ensemble:
        flux = df["rel_flux"].to_numpy(dtype=float)
        fluxerr = df["rel_flux_err"].to_numpy(dtype=float)
        # 2026-08-27 정정: 여러 필터를 한 광도곡선으로 결합할 때는 **필터별** 중앙값으로 정규화한다.
        #   02_02 의 rel_flux 는 타깃/비교성-앙상블 비라서 필터마다 영점이 다르다(타깃과 앙상블의 색 차이;
        #   WASP-52b 에서 R/V 7–14%). 전체 중앙값 하나로 나누면 교차 관측 시계열에 교대 영점차가 남아
        #   점당 산포·chi2 를 부풀리고 적색잡음 beta 를 1 미만으로 왜곡한다(paper_01 1차 수정 때 발견).
        #   두 밴드는 프레임마다 교대로 트랜짓을 같은 비율로 표집하므로 필터별 중앙값의 비는 트랜짓에
        #   영향받지 않는다. 단일 필터(band 지정 또는 filter 열 없음)이면 종전과 같다.
        if "filter" in df.columns and df["filter"].astype(str).str.strip().nunique() > 1:
            med_by_filt = df.groupby(df["filter"].astype(str).str.strip())["rel_flux"].transform("median").to_numpy(dtype=float)
            ok = np.isfinite(med_by_filt) & (med_by_filt > 0)
            flux = np.where(ok, flux / med_by_filt, flux)
            fluxerr = np.where(ok, fluxerr / med_by_filt, fluxerr)
            _log(log_file, "  밴드 결합 광도곡선: 필터별 중앙값으로 정규화("
                 + ", ".join(f"{k}={v:.4f}" for k, v in df.groupby(df["filter"].astype(str).str.strip())["rel_flux"].median().items())
                 + ")", verbose=verbose)
        else:
            med_flux = float(np.nanmedian(flux))
            if np.isfinite(med_flux) and med_flux > 0:
                flux = flux / med_flux
                fluxerr = fluxerr / med_flux
    else:
        mag = df["target_std_mag"].to_numpy(dtype=float)
        merr = df["target_std_err"].to_numpy(dtype=float)
        # 2026-08-27 정정: 등급 경로도 여러 필터 결합 시 필터별 중앙값 기준으로 변환한다.
        if "filter" in df.columns and df["filter"].astype(str).str.strip().nunique() > 1:
            med_mag_arr = df.groupby(df["filter"].astype(str).str.strip())["target_std_mag"].transform("median").to_numpy(dtype=float)
            flux = 10 ** (-0.4 * (mag - med_mag_arr))
        else:
            med_mag = float(np.median(mag))  # 전체 구간의 중앙값을 "트랜짓 밖(out-of-transit) 밝기" 근사 기준으로 사용
            flux = 10 ** (-0.4 * (mag - med_mag))
        fluxerr = flux * merr * (np.log(10) / 2.5)

    # ---------------------------------------------------------------
    # 4) 문헌상의 기준 통과시각(tmid0)은 보통 아주 오래된 에폭(예: 발견 당시)의 값이라
    #    이번 관측 시각과는 수백~수천 주기(cycle)만큼 떨어져 있다. 공전주기(per)의 정수배를
    #    더해서 "이번 관측 구간에 가장 가까운" 통과시각으로 전파(propagate)한다.
    #    예: n_cycle = round((관측시각 - tmid0) / per) 번째 통과가 이번 관측과 가장 가까움.
    # ---------------------------------------------------------------
    t_ref = float(np.median(time_arr))
    n_cycle = round((t_ref - tmid0) / per)
    tmid_guess = tmid0 + n_cycle * per

    # ---------------------------------------------------------------
    # 5) limb darkening 계수 계산 - 밴드별 적합이면 그 밴드로, 아니면 이번 광도곡선에서
    #    가장 많이 쓰인 필터(최빈값)를 대표 필터로 사용
    # ---------------------------------------------------------------
    if band:
        filt = band
    elif "filter" in df.columns and len(df["filter"].mode()):
        filt = df["filter"].mode().iat[0]
    elif "ps1_band" in df.columns and len(df["ps1_band"].mode()):
        filt = df["ps1_band"].mode().iat[0]
    else:
        filt = "V"
    u0, u1, u2, u3, exo_filt, ld_err = _limb_darkening(teff, logg, feh, filt)
    if ld_err:
        notes.append(f"limb darkening 계산 실패({exo_filt} 대체) → u=0 사용: {ld_err}")

    # ---------------------------------------------------------------
    # 6) airmass(대기 감쇠 추세 보정용) 계산 - 좌표가 없으면 보정 없이(0) 진행
    # ---------------------------------------------------------------
    if ra is None or dec is None:
        airmass = np.zeros_like(time_arr)
        notes.append("좌표 없음 → airmass 보정 생략")
    else:
        try:
            airmass = _compute_airmass(time_arr, ra, dec)
        except Exception as e:
            airmass = np.zeros_like(time_arr)
            notes.append(f"airmass 계산 실패 → 생략: {e!r}")

    # ---------------------------------------------------------------
    # 6b) [#5] 가장자리/고-airmass 구간 제거 (ExoClock 권장, 기본 비활성).
    #     강한 계통오차가 관측 시작·끝(대개 높은 airmass)에 몰릴 때 이를 자동 트림한다.
    #     --max-airmass / --trim-start / --trim-end 로 켠다. 켜지 않으면 아무 것도 하지 않음.
    # ---------------------------------------------------------------
    _n0 = len(time_arr)
    _keep = np.ones(_n0, dtype=bool)
    _max_am = params.get("max_airmass", 0.0)
    if _max_am and _max_am > 0:
        _keep &= (airmass <= float(_max_am))
    _ts, _te = int(params.get("trim_start", 0)), int(params.get("trim_end", 0))
    if _ts > 0 or _te > 0:
        _order = np.argsort(time_arr)
        _drop = list(_order[:_ts]) + (list(_order[_n0 - _te:]) if _te > 0 else [])
        _keep[np.array(_drop, dtype=int)] = False
    if _keep.sum() < _n0:
        time_arr, flux, fluxerr, airmass = (time_arr[_keep], flux[_keep],
                                            fluxerr[_keep], airmass[_keep])
        df = df[_keep].reset_index(drop=True)
        notes.append(f"#5 edge/airmass trim: {_n0}→{int(_keep.sum())} "
                     f"(max_airmass={_max_am or 'off'}, trim={_ts}/{_te})")

    # ---------------------------------------------------------------
    # 7) EXOTIC(ELCA) 에 넘길 prior(초기값 전체)와 bounds(자유 변수의 탐색 범위) 구성.
    #    prior 에 있는 키 중 bounds 에 없는 키(per, ars, ecc, omega, u0~u3 등)는
    #    "고정값"으로 취급되어 적합 과정에서 바뀌지 않는다. bounds 에 있는 키만 자유 변수.
    #    - rprs(트랜짓 깊이를 결정)와 tmid(트랜짓 시각)는 지상 관측 데이터로도 비교적 잘
    #      구속되므로 기본으로 자유 변수로 둔다.
    #    - inc(궤도 경사각)는 --fit-inc 옵션을 켰을 때만 자유 변수로 추가한다(기본은 고정).
    #    - a1(전체 밝기 정규화), a2(대기 감쇠 계수)는 ns 모드에서는 lc_fitter 내부적으로
    #      자동 추정되므로 여기서는 초기값만 지정한다.
    # ---------------------------------------------------------------
    prior = dict(rprs=rprs, ars=ars, per=per, inc=inc, ecc=ecc, omega=omega,
                 u0=u0, u1=u1, u2=u2, u3=u3, tmid=tmid_guess, a1=1.0, a2=0.0)
    # rprs 탐색 상한: 문헌값에 의존하지 않는 고정 상한을 쓴다(기본 0.5).
    #
    # ★ 2026-07-16 변경. 과거에는 `min(0.5, max(rprs*2.0, rprs+0.05))` 로 "문헌값의 2배"를
    #   상한으로 삼았다. 그러나 잡음이 깊이를 제약하지 못하는 관측에서는 사후분포가 이 상한에
    #   쌓이고 경계에서 잘리므로 형식오차까지 함께 좁아진다 → "가짜 정밀도".
    #   실측(worklog/2026-07-16_06-05.md):
    #     - 상대오차<5% 인 유의 적합 4건이 모두 상한의 96~99% 에 못박혀 있었고 문헌 대비
    #       비율 중앙값이 1.96 이었다(KELT-1b: 상한의 99.2%, 상대오차 1.0%, 문헌과 49σ).
    #     - "정밀할수록 더 부풀려지는" 역상관(<5%→1.96, 5-15%→1.82, 15-30%→1.69)이 생겼다.
    #     - 경계에서 떨어진 적합(WASP-52b 51.6%/64.5%, XO-2Nb 65.9%)만 문헌과 정합했다.
    #   상한이 답을 미리 encode 하면 안 되므로 문헌 의존성을 제거한다.
    #   0.5 는 Rp/R*=0.5(깊이 25%)로 알려진 통과 행성계 어디에도 닿지 않는 넉넉한 물리 상한이다.
    #   비검출 관측은 이제 사후분포가 넓어져 상대오차가 커지고 정직하게 탈락한다.
    rprs_hi = float(params["rprs_hi"])
    bounds = {"rprs": [0.0, rprs_hi],
              "tmid": [tmid_guess - params["tmid_bound_days"], tmid_guess + params["tmid_bound_days"]]}
    if params["fit_inc"]:
        bounds["inc"] = [max(60.0, inc - 10.0), min(90.0, inc + 10.0)]

    note_s = (" | 비고: " + "; ".join(notes)) if notes else ""
    _log(log_file,
         f"  {out_stem}: N={len(df)}, per={per:.5f}d, Rp/Rs={rprs:.4f}, "
         f"rprs_hi={rprs_hi:.3f}, "
         f"a/Rs={ars:.3f}, inc={inc:.2f}, tmid0={tmid_guess:.5f} BJD_TDB, "
         f"phot={lc_path.name}{note_s}",
         verbose=verbose, log_type="INFO")

    # dry-run 모드: 실제 적합(시간이 오래 걸리는 nested sampling)은 하지 않고,
    # 위에서 계산한 prior/bounds 요약만 로그로 남겨 사전 점검을 할 수 있게 한다.
    if dry_run:
        _log(log_file, f"  (dry-run) {target_name} 트랜짓 적합 예정 (mode={params['mode']})",
             verbose=verbose, log_type="INFO")
        return dict(target=target_name, n_points=len(df))

    # ---------------------------------------------------------------
    # 8) 실제 트랜짓 모델 적합. mode="ns"(기본)면 nested sampling 으로 사후분포/불확실도까지
    #    구하고, mode="lm"이면 Levenberg-Marquardt 최소자승으로 점추정치만 빠르게 구한다.
    # ---------------------------------------------------------------
    myfit = lc_fitter(time_arr, flux, fluxerr, airmass, prior, bounds,
                      mode=params["mode"], verbose=verbose)

    # ---------------------------------------------------------------
    # 8b) [#1] 초기 적합 잔차의 sigma-clip 후 1회 재적합 (ExoClock 권장, 기본 비활성).
    #     |resid - median| > Nσ(MAD) 인 강한 이상치를 자동 제거하고 다시 적합한다.
    #     --clip-resid-nsigma 로 켠다(예: 4). 켜지 않으면 초기 적합을 그대로 사용.
    #     주의: 트랜짓 신호가 아니라 '적합 잔차'에 대한 클립이므로 트랜짓 내부 점을
    #     통째로 지우지 않는다(모델을 뺀 잔차 기준).
    # ---------------------------------------------------------------
    _clip_ns = params.get("clip_resid_nsigma", 0.0)
    if _clip_ns and _clip_ns > 0:
        _resid = np.asarray(myfit.residuals, dtype=float)
        _med = float(np.median(_resid))
        _mad = 1.4826 * float(np.median(np.abs(_resid - _med)))
        if _mad > 0:
            _keep1 = np.abs(_resid - _med) <= float(_clip_ns) * _mad
            _nrej = int((~_keep1).sum())
            if 0 < _nrej < len(_resid):
                time_arr, flux, fluxerr, airmass = (time_arr[_keep1], flux[_keep1],
                                                    fluxerr[_keep1], airmass[_keep1])
                notes.append(f"#1 residual {_clip_ns:g}sigma-clip: {_nrej} pts removed, refit")
                _log(log_file, f"  #1 잔차 {_clip_ns:g}σ-clip: {_nrej}점 제거 후 재적합",
                     verbose=verbose, log_type="INFO")
                myfit = lc_fitter(time_arr, flux, fluxerr, airmass, prior, bounds,
                                  mode=params["mode"], verbose=verbose)

    out_dir = light_dir / TRANSIT_DIR
    os.makedirs(out_dir, exist_ok=True)

    # 최적합 곡선 + 잔차 그림 저장 (위상 접힘 광도곡선과 모델을 함께 표시)
    fig, _axs = myfit.plot_bestfit(title=(f"{target_name} ({band})" if band else target_name))
    fig.savefig(out_dir / f"{out_stem}_bestfit.png", dpi=150)
    fig.savefig(out_dir / f"{out_stem}_bestfit.pdf")
    plt.close(fig)

    # corner(삼각) 그림: 자유 변수들 간의 사후분포 상관관계를 보여줌. ns 모드에서만 의미가 있고,
    # 표본이 너무 적거나 lm 모드일 때 실패할 수 있어 실패해도 전체 처리는 계속되게 무시(warning)만 함.
    try:
        fig2 = myfit.plot_triangle()
        fig2.savefig(out_dir / f"{out_stem}_triangle.png", dpi=150)
        fig2.savefig(out_dir / f"{out_stem}_triangle.pdf")
        plt.close(fig2)
    except Exception as e:
        _log(log_file, f"  ✗ corner(triangle) plot 실패(무시): {e!r}", verbose=verbose, log_type="WARNING")

    # 모든 파라미터(고정값 포함)의 최적값/오차/신뢰구간을 표로 저장.
    # quantiles 는 ns 모드에서만 채워지며(lm 모드에는 없음), 그 경우 q_lo/q_hi 는 비워둔다.
    quantiles = getattr(myfit, "quantiles", {})
    rows = []
    for key, val in myfit.parameters.items():
        err = myfit.errors.get(key, 0.0)
        q = quantiles.get(key)
        rows.append(dict(parameter=key, value=val, error=err,
                         q_lo=(q[0] if q else None), q_hi=(q[-1] if q else None)))
    # ---------------------------------------------------------------
    # 검출 판정(ΔBIC) — 트랜짓 모형 vs 무트랜짓(null) 모형의 증거 비교.
    #   두 모형 모두 오차 기지 가우시안 우도라 BIC = chi2 + k·ln(n) 로 직접 비교 가능하다.
    #   트랜짓 모형 자유변수 = {rprs, tmid, a1, a2}(+옵션 inc), null = {a1, a2}.
    #   ΔBIC = BIC_null - BIC_transit > 0 이면 트랜짓 모형이 선호됨.
    #     ΔBIC > 10 : 강한 증거(검출),  6~10 : 뚜렷,  2~6 : 약함,  <2 : 무의미.
    #   ★ 도입 이유(worklog/2026-07-16_06-05.md): "rprs 상대오차<30%" 기준은 사후분포가
    #     탐색 경계에 고착될 때 오히려 더 작은 형식오차를 낳아 '가짜 정밀도'를 검출로 오인한다.
    #     ΔBIC 는 트랜짓 신호가 자료를 실제로 더 잘 설명하는지를 직접 묻는 표준 검출 통계다.
    try:
        chi2_transit = float(np.sum((myfit.residuals / fluxerr) ** 2))
        k_transit = len(getattr(myfit, "free_names", ["rprs", "tmid", "a1", "a2"]))
        chi2_null, k_null = null_fit_chi2(time_arr, flux, fluxerr, airmass)
        n_fit = int(len(flux))
        ln_n = math.log(n_fit) if n_fit > 1 else 0.0
        bic_transit = chi2_transit + k_transit * ln_n
        bic_null = chi2_null + k_null * ln_n
        delta_bic = bic_null - bic_transit
        delta_chi2 = chi2_null - chi2_transit
        detected = bool(delta_bic > 10.0)
        det_rows = [
            dict(parameter="chi2_transit", value=chi2_transit, error=0.0, q_lo=None, q_hi=None),
            dict(parameter="chi2_null", value=chi2_null, error=0.0, q_lo=None, q_hi=None),
            dict(parameter="n_fit", value=n_fit, error=0.0, q_lo=None, q_hi=None),
            dict(parameter="k_transit", value=k_transit, error=0.0, q_lo=None, q_hi=None),
            dict(parameter="k_null", value=k_null, error=0.0, q_lo=None, q_hi=None),
            dict(parameter="delta_chi2", value=delta_chi2, error=0.0, q_lo=None, q_hi=None),
            dict(parameter="delta_bic", value=delta_bic, error=0.0, q_lo=None, q_hi=None),
            dict(parameter="detected_dbic10", value=int(detected), error=0.0, q_lo=None, q_hi=None),
        ]
        rows.extend(det_rows)
        _log(log_file,
             f"  {target_name}: ΔBIC={delta_bic:.1f} (Δchi2={delta_chi2:.1f}, n={n_fit}) "
             f"→ {'검출' if detected else '미검출'}",
             verbose=verbose, log_type="INFO")
    except Exception as e:
        _log(log_file, f"  ✗ ΔBIC 계산 실패(무시): {e!r}", verbose=verbose, log_type="WARNING")

    res_df = pd.DataFrame(rows)
    res_csv = out_dir / f"{out_stem}_transit_fit.csv"
    res_df.to_csv(res_csv, index=False)

    # ---------------------------------------------------------------
    # 처리 통곗값을 logs/ 에도 저장:
    #   (a) 적합 파라미터표(요약), (b) 데이터점별(=프레임별) 잔차 통계
    # ---------------------------------------------------------------
    logs_dir = light_dir / "logs"
    os.makedirs(logs_dir, exist_ok=True)
    res_df.to_csv(logs_dir / f"{out_stem}_transit_fit_stats.csv", index=False)
    try:
        model = np.asarray(getattr(myfit, "model", np.full_like(flux, np.nan)), dtype=float)
        resid = flux - model
        pts = pd.DataFrame(dict(bjd_tdb=time_arr, flux=flux, fluxerr=fluxerr,
                                model=model, residual=resid, airmass=airmass))
        pts.to_csv(logs_dir / f"{out_stem}_transit_points.csv", index=False)
        rms = float(np.sqrt(np.nanmean(resid ** 2)))
        _log(log_file,
             f"  데이터점별 잔차 RMS={rms:.5f} (N={len(flux)}) → logs/{out_stem}_transit_points.csv",
             verbose=verbose, log_type="INFO")
    except Exception as e:
        _log(log_file, f"  (데이터점 잔차 통곗값 저장 실패, 무시): {e!r}",
             verbose=verbose, log_type="WARNING")

    # 트랜짓 깊이(depth) = (Rp/Rs)^2. 오차 전파: d(depth) = 2*(Rp/Rs)*d(Rp/Rs).
    depth = myfit.parameters["rprs"] ** 2
    depth_err = 2 * myfit.parameters["rprs"] * myfit.errors.get("rprs", 0.0)
    _log(log_file,
         f"  ✓ 트랜짓 적합 완료: Rp/Rs={myfit.parameters['rprs']:.5f}±{myfit.errors.get('rprs', 0):.5f}, "
         f"depth={depth * 1e2:.4f}±{depth_err * 1e2:.4f}%, "
         f"Tmid={myfit.parameters['tmid']:.5f}±{myfit.errors.get('tmid', 0):.5f} BJD_TDB "
         f"→ {TRANSIT_DIR}/{res_csv.name}",
         verbose=verbose, log_type="SUCCESS")
    return dict(target=target_name, band=band, n_points=len(df),
               rprs=myfit.parameters["rprs"], tmid=myfit.parameters["tmid"])


#%%
def parse_args(argv=None):
    p = argparse.ArgumentParser(description="C3-EXO EXOTIC(ELCA) 트랜짓 적합 파이프라인 (02_02 광도곡선 사용)")
    p.add_argument("--target", default=None, help="특정 대상만 (예: HAT-P-12b). 미지정 시 전체")
    p.add_argument("--dry-run", default="false", help="적합 없이 우선순위(prior)만 확인")
    p.add_argument("--verbose", default="true")
    p.add_argument("--basedir", default=None, help="데이터 루트 직접 지정")
    p.add_argument("--force", default="false", help="기존 결과 무시하고 재적합")
    p.add_argument("--skip-existing", default="true",
                   help="이미 적합된(결과 CSV 존재) 폴더는 스킵(기본 true). --force true 면 재적합")
    p.add_argument("--min-points", type=int, default=30, help="적합에 필요한 최소 유효 측광점 수")
    p.add_argument("--rprs-hi", type=float, default=0.5,
                   help="rprs 탐색 상한(문헌값과 무관한 고정값). 기본 0.5. "
                        "문헌값에 연동하면 잡음 관측의 사후분포가 경계에 쌓여 "
                        "가짜 정밀도가 생기므로 고정 상한을 쓴다.")
    p.add_argument("--tmid-bound", type=float, default=0.06,
                   help="Tmid 탐색 범위(+-일, 기본 0.06일≈86분)")
    p.add_argument("--fit-inc", default="false", help="궤도 경사각(inc)도 자유 변수로 적합")
    p.add_argument("--mode", default="ns", choices=["ns", "lm"],
                   help="적합 방식: ns=nested sampling(불확실도 포함, 기본), lm=Levenberg-Marquardt(빠른 미리보기)")
    p.add_argument("--phot-source", default="auto", choices=["auto", "ensemble", "ps1"],
                   help="트랜짓 적합 입력: auto=ensemble 있으면 우선, ps1=기존 PS1 표준등급, ensemble=앙상블 상대측광")
    p.add_argument("--band", default="",
                   help="밴드별(single-band) 적합. 쉼표 구분(예: 'R,V'). 지정하면 각 밴드의 "
                        "프레임만으로 따로 적합하고 산출물에 _<band> 접미사를 붙인다. "
                        "비우면(기본) 기존과 동일한 밴드 결합 적합 1회만 수행.")
    # --- ExoClock 권장 처리 (기본 비활성 → 켜지 않으면 기존 결과 그대로) ---
    # #1: 적합 후 잔차 sigma-clip 하고 1회 재적합 (강한 이상치 자동 제거)
    p.add_argument("--clip-resid-nsigma", type=float, default=0.0,
                   help="0보다 크면 초기 적합 잔차에서 |resid|>Nσ(MAD) 점을 제거 후 1회 재적합(예: 4)")
    # #5: 고-airmass/관측 시작·끝 구간 제거 (강한 계통오차 가장자리 트림)
    p.add_argument("--max-airmass", type=float, default=0.0,
                   help="0보다 크면 airmass 가 이 값을 넘는 점을 적합에서 제외(예: 2.5)")
    p.add_argument("--trim-start", type=int, default=0, help="관측 시작에서 제거할 점 수")
    p.add_argument("--trim-end", type=int, default=0, help="관측 끝에서 제거할 점 수")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    dry_run = _str2bool(args.dry_run)
    verbose = _str2bool(args.verbose)
    force = _str2bool(args.force)
    skip_existing = _str2bool(args.skip_existing) and not force
    fit_inc = _str2bool(args.fit_inc)

    # 전역(스크립트 실행 위치 기준) 로그 - 전체 실행 요약이 여기 하나에 모두 쌓인다.
    log_dir = "logs/"
    os.makedirs(log_dir, exist_ok=True)
    stem = os.path.basename(__file__)[:-3]
    log_file = f"{log_dir}{stem}.log"
    err_log_file = f"{log_dir}{stem}_err.log"
    print(f"log_file: {log_file}")

    params = dict(min_points=args.min_points, tmid_bound_days=args.tmid_bound,
                 fit_inc=fit_inc, mode=args.mode, phot_source=args.phot_source,
                 rprs_hi=args.rprs_hi,
                 clip_resid_nsigma=args.clip_resid_nsigma, max_airmass=args.max_airmass,
                 trim_start=args.trim_start, trim_end=args.trim_end)

    # ---------------------------------------------------------------
    # 처리 대상 폴더 수집: BASEDIR/C3-EXO/<타깃>/<타깃>_LIGHT_-_..._폴더 를 전부 찾는다.
    # --target 을 지정하면 해당 타깃 폴더만, 아니면 C3-EXO 아래 모든 타깃 폴더를 훑는다.
    # ---------------------------------------------------------------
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
    # 참고: 같은 타깃을 같은 날짜에 다른 망원경으로 관측했다면, 여기서 서로 다른
    # "_LIGHT_" 폴더 여러 개로 잡히며, 아래 루프에서 각각 "독립적으로" 적합된다.

    write_section_log(log_file, f"EXOTIC 트랜짓 적합 시작 (mode={args.mode}, dry_run={dry_run})", verbose=verbose)
    _log(log_file, f"BASEDIR={BASEDIR} / 관측폴더 {len(light_folders)}개", verbose=verbose, log_type="INFO")
    if dry_run:
        print(">>> DRY-RUN 모드")

    for idx, light_dir in enumerate(light_folders, 1):
        # 관측 폴더(light_dir) 아래에도 logs/ 를 만들어, 전역 로그와 함께 그 폴더 전용
        # 로그(log_files 리스트로 묶어서 _log/_log_error 에 넘김)에도 동일 내용을 남긴다.
        folder_log, folder_err_log = _folder_log_paths(light_dir, stem)
        log_files = [log_file, folder_log]
        err_log_files = [err_log_file, folder_err_log]
        _log(log_files, f"[{idx}/{len(light_folders)}] {light_dir.name}", verbose=verbose, log_type="INFO")

        # 이미 결과 CSV 가 있으면(=이전에 성공적으로 적합됨) 기본적으로 건너뛴다(idempotent).
        # --force 를 주면 다시 계산하고, dry-run 에서는 스킵 로직 자체를 적용하지 않는다.
        # --band 를 주면 밴드별로 각각 적합/스킵을 판정한다(밴드 결합 적합은 수행하지 않음).
        target_name = light_dir.name.split("_")[0]
        bands = [b.strip() for b in str(args.band).split(",") if b.strip()] or [None]
        for band in bands:
            out_stem = f"{target_name}_{band}" if band else target_name
            result_csv = light_dir / TRANSIT_DIR / f"{out_stem}_transit_fit.csv"
            if result_csv.exists() and skip_existing and not dry_run:
                _log(log_files, f"  이미 트랜짓 적합 결과 존재({result_csv.name}) → 스킵(--force 로 재수행)",
                     verbose=verbose, log_type="INFO")
                continue
            try:
                fit_transit(light_dir, params, dry_run=dry_run, verbose=verbose,
                            log_file=log_files, band=band)
            except Exception as err:
                # 폴더 하나가 실패해도 전체 루프는 멈추지 않고 다음 폴더로 계속 진행한다.
                _log_error(err_log_files, err, verbose=verbose)
                _log(log_files, f"  ✗ 처리 오류: {light_dir.name} (band={band or '결합'})",
                     verbose=verbose, log_type="ERROR")

    write_section_log(log_file, "EXOTIC 트랜짓 적합 완료", verbose=verbose)


if __name__ == "__main__":
    main()
