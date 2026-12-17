"""
02_01_preprocess_and_solve_pipeline.py
@author: Kiehyun Park

C3-EXO(외계행성) 관측 폴더에 대해 다음을 한 번에 수행하는 파이프라인:

  1) [qc]     LIGHT 품질 판독(별 미검출/트레일링/구름) → 양품은 Good_fits/, 불량은 Bad_fits/ 로
              '복사'(원본 보존). 이후 reduce 는 Good_fits/ 의 양품만 전처리. (--qc-* 조정, dry-run 권장)
  2) [reduce] A3_CCD_obs_raw 의 cal(bias/dark/flat)을 '복사하지 않고 원본에서 직접 읽어'
              ccdproc 로 master bias/dark/flat 을 <폴더>/master_files/ 에 생성한 뒤 LIGHT 전처리.
              cal 매칭: CCD/bin/광학계/필터 일치 + 노출 정확→최근접, 관측월 최근접.
              reduced = (light - dark) / flat_norm   →  <폴더>/reduced/
  2.5)[nsflat] 자체 하늘평탄화: reduced/ 를 필터별로 median 결합 → 별 마스킹 후 저주파
              조명패턴만 추출(photutils Background2D)해 master_files/nightskyflat-<filt>_norm.fits
              생성 → 각 reduced 를 나눠 reduced_nightsky/ 에 저장. dome/twilight flat 이
              못 뺀 '먼지 도넛/비네팅' 잔차 제거(비디더링 데이터라 별 잔상은 안 생김).
  3) [solve]  플레이트 솔빙: ① ASTAP → ② solve-field(로컬) → ③ astrometry.net API 순.
              이미 풀린 프레임은 스킵. reduced_nightsky/(있으면) 또는 reduced/ 헤더에 WCS 기록.
  (옵션) [copy] --steps 에 copy 를 추가하면 cal 을 광폴더로 복사도 함(기본은 복사 안 함).

* qc/reduce/nsflat/solve 는 프레임 단위로 병렬 처리(--workers N, 기본 CPU-1). 마스터 결합은 순차.
* reduce/nsflat 는 프레임별 통곗값을 <폴더>/logs/reduce_stats.csv, nsflat_stats.csv 로 저장.
* solve 는 파일별 솔빙 결과(방법/성공여부)를 <폴더>/logs/solve_stats.csv 로 저장하고,
  솔빙 성공/실패 파일 목록을 <폴더>/logs 로그에 남긴다.
* 모든 단계는 이미 완료된 작업을 스킵(idempotent). --force 로 강제 재수행.
* ysfitsutilpy / ysphotutilpy(yfu/ypu) 미사용 (ccdproc / photutils 사용).

사용 예:
    python 02_01_preprocess_and_solve_pipeline.py                         # C3-EXO 전체
    python 02_01_preprocess_and_solve_pipeline.py --project C1-Variable   # C1-Variable 전체
    python 02_01_preprocess_and_solve_pipeline.py --cal-max-days 30  # 관측일과 cal 최근접월이 ±30일 이상이면 해당 cal 무시
    # cal 종류별 허용거리(권장): bias/dark 는 멀어도 무해, flat 만 짧게
    python 02_01_preprocess_and_solve_pipeline.py --cal-max-days-bias 0 --cal-max-days-dark 0 --cal-max-days-flat 180
    python 02_01_preprocess_and_solve_pipeline.py --target HAT-P-12b      # 특정 대상
    python 02_01_preprocess_and_solve_pipeline.py --target WASP-38b --target WASP-48b  # 여러 대상 한 번에
    python 02_01_preprocess_and_solve_pipeline.py --dry-run true          # 동작만 확인(권장: 첫 실행)
    python 02_01_preprocess_and_solve_pipeline.py --steps qc --dry-run true   # 품질검사 미리보기
    python 02_01_preprocess_and_solve_pipeline.py --qc-fwhm 6 --qc-cloud-stars 8  # QC 임계값 조정
    python 02_01_preprocess_and_solve_pipeline.py --no-api true           # 온라인 솔빙 미사용
    python 02_01_preprocess_and_solve_pipeline.py --basedir /tmp/test     # 다른 데이터 루트

논문 용도 — 전 논문 공통 기반
-----------------------------
이 파일보다 앞선 단계(01_01 헤더 정리 → 01_02 품질검사 → 01_03 솔빙)와 함께, 모든
논문의 측광이 딛고 있는 바닥이다. 여기서 나오는 reduced/ · reduced_nightsky/ 프레임이
02_02(외계행성)·03_02(변광성)·04_02(소행성)의 입력이 된다.

paper_02 (도심 학교 천문대의 측광 정밀도) — Methods 의 "프레임 단위 품질검사, 검출기·
  비닝·광학계·필터가 일치하는 마스터 bias/dark/flat 보정, 별 마스킹 야간 하늘 평탄,
  천문 좌표 보정" 문장이 [qc]·[reduce]·[nsflat] 세 단계에 그대로 대응한다.
  ★[nsflat](야간 하늘 평탄)은 이 논문에서 특히 중요하다 — 토의 D5 에서 "배경에 비례하는
    계통오차(평탄화 잔차)"를 ASI6200 3bin 의 가파른 기울기(1.17±0.10)의 후보로 지목하기
    때문이다. 그 논의의 대상이 되는 처리가 여기다.
paper_01 (WASP-52b) / paper_03 (BL Cam) / paper_04 (AH Cam) / paper_05 (소행성) — 동일.
"""
#%%
import os
import re
import shutil
import subprocess
import argparse
import multiprocessing as mp
from glob import glob
from pathlib import Path
from datetime import datetime

import numpy as np
from astropy.io import fits

import ccdproc
from ccdproc import combine

import _astro_utilities
import _fits_naming
import _Python_utilities
from _Python_utilities import write_log, write_error_log, write_section_log
from config import get_basedir, get_doing_dirs

PROJECT = "C3-EXO"           # 처리 대상 프로젝트 폴더
GOOD_DIR_NAME = "Good_fits"  # 품질 양품 사본 폴더 (Bad_fits 는 _astro_utilities.Bad_fits_dir)


def _available_ram():
    """가용 물리메모리[byte]. 못 구하면 8GB 로 가정(psutil 없이 동작)."""
    try:
        if os.name == "nt":
            import ctypes

            class _MS(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
            st = _MS()
            st.dwLength = ctypes.sizeof(_MS)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
                return int(st.ullAvailPhys)
        else:
            with open("/proc/meminfo") as fh:
                for line in fh:
                    if line.startswith("MemAvailable:"):
                        return int(line.split()[1]) * 1024
    except Exception:
        pass
    return 8 * 1024 ** 3


def _default_mem_limit():
    """ccdproc combine 메모리 한도[byte].

    ★ 이 값이 작으면 combine 이 이미지를 잘게 청크로 쪼개고, 청크마다 cal 파일 전체를
      '다시 연다'. 원자료가 SMB 네트워크 마운트라 이 재읽기가 치명적이다.
      실측(2026-07-26): ASI6200MMPro 1bin(프레임 122MB) 170장 결합이 2GB 한도에서
      5시간 39분 걸렸고, 그동안 파이썬 프로세스는 1.2GB 밖에 안 썼다(RAM 46GB 유휴).
      → 가용 RAM 의 절반(최대 24GB)까지 쓴다. 결합 결과는 한도와 무관하게 동일하다.
    """
    return float(max(2.0e9, min(24 * 1024 ** 3, _available_ram() * 0.5)))


MEM_LIMIT = _default_mem_limit()   # --mem-limit-gb 로 덮어쓸 수 있다


def _default_workers():
    # 메모리 안전을 위해 기본은 최대 8로 제한 (워커마다 마스터를 메모리에 보관).
    # 코어가 많고 RAM 여유가 있으면 --workers 로 상향 가능.
    return min(8, max(1, (os.cpu_count() or 2) - 1))


def _mp_pool(workers, initializer=None, initargs=()):
    """fork 컨텍스트 풀(임포트 상태 상속 → 빠른 기동). 불가 시 기본 컨텍스트."""
    try:
        ctx = mp.get_context("fork")
    except ValueError:
        ctx = mp.get_context()
    return ctx.Pool(processes=workers, initializer=initializer, initargs=initargs)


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


def _write_frame_stats(light_dir, csv_name, columns, rows, log_file=None, verbose=False):
    """프레임별 통곗값 rows(list of dict)를 관측폴더 logs/<csv_name> 에 CSV로 저장."""
    if not rows:
        return None
    import csv as _csv
    logs_dir = Path(light_dir) / "logs"
    os.makedirs(logs_dir, exist_ok=True)
    csv_path = logs_dir / csv_name
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        w = _csv.DictWriter(fh, fieldnames=columns, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    if log_file:
        _log(log_file, f"  프레임별 통곗값 저장 → logs/{csv_name} ({len(rows)}행)",
                  verbose=verbose, log_type="INFO")
    return str(csv_path)


def _n_fits(d):
    """디렉토리 내 .fit* 파일 수(없으면 0)."""
    return len(glob(str(Path(d) / "*.fit*"))) if Path(d).exists() else 0


def _n_lights(d):
    """디렉토리 최상위의 LIGHT 프레임 수(하위 폴더 제외)."""
    return len([f for f in glob(str(Path(d) / "*.fit*"))
                if "_LIGHT_" in Path(f).name.upper()])


#%%
#########################################
# 폴더명 파싱 / cal 매칭 헬퍼
#########################################
def parse_light_folder(name):
    """'<target>_LIGHT_-_<YYYY-MM-DD>_-_<optic>_<ccd>_-_<bin>' 파싱."""
    el = name.split("_")
    if len(el) < 9 or el[1].upper() != "LIGHT":
        return None
    return dict(target=el[0], date=el[3], optic=el[5], ccd=el[6], bin=el[8])


def _month_of(folder_name):
    m = re.search(r"(\d{4}-\d{2})", folder_name)
    return m.group(1) if m else None


def _parse_cal_fname(fname):
    """cal/light 파일명에서 (filter, exptime) 추출.
    규칙: OBJECT_IMAGETYP_FILTER_DATETIME_<n>sec_OPTIC_CCD_TEMPc_BIN.fit
    """
    el = fname.split("_")
    filt = el[2] if len(el) > 2 else "-"
    exptime = None
    for tok in el:
        # 소수 노출은 '0p5sec' 표기(2026-10-02 파일명 규칙). 정수면 int, 아니면 float.
        m = re.match(r"^(\d+(?:p\d+)?)sec$", tok)
        if m:
            v = float(m.group(1).replace("p", "."))
            exptime = int(v) if v.is_integer() else v
            break
    return filt, exptime


def _cal_roots(basedir, ccd, binn):
    """보정 프레임을 찾을 A3 폴더: 카메라 개체 폴더 → (개체 태그면) 같은 모델 폴더.

    2026-10-02: 같은 모델 카메라를 시리얼로 나눈 뒤에도, 시리얼 없이 기록된 보정 프레임
    (예: STF-8300M-SN1709 의 2024년 FLAT 은 대부분 시리얼 없음)은 모델 폴더에 남는다.
    그래서 개체 폴더에 없을 때만 모델 폴더를 쓰고, 그 사실을 notes 에 남긴다
    (장비 이력이 없어서 모델 폴더의 프레임이 어느 개체 것인지는 알 수 없다).
    """
    a3 = Path(basedir) / _astro_utilities.CCD_obs_raw_dir
    roots = [a3 / f"{ccd}_{binn}"]
    model = _fits_naming.model_of(ccd)
    if model != ccd:
        roots.append(a3 / f"{model}_{binn}")
    return roots


def _index_cal_any(roots, kind, notes):
    """roots 순서대로 '<root>/Cal' 에서 kind 를 찾아 처음 나온 곳의 인덱스를 쓴다."""
    for i, root in enumerate(roots):
        idx = _index_cal(root / "Cal", kind)
        if idx:
            if i > 0:
                notes.append(f"{kind}: 개체 폴더({roots[0].name})에 없음 → 모델 폴더 '{root.name}' 사용"
                             f"(다른 개체의 프레임일 수 있음)")
            return idx
    return []


def _flat_parents(roots, optic):
    """FLAT 후보 폴더 순서: 개체 Cal_<optic> → 모델 Cal_<optic> → 개체 다른 optic → 모델 다른 optic."""
    first = [r / f"Cal_{optic}" for r in roots]
    rest = [Path(p) for r in roots for p in sorted(glob(str(r / "Cal_*")))
            if Path(p) not in first]
    return first + rest


def _index_cal(parent, kind):
    """parent 아래 '-_<kind>_-_<YYYY-MM>_...' 폴더의 모든 파일 인덱싱.
    반환: list of dict(path, month(datetime|None), filt, exptime).
    """
    parent = Path(parent)
    out = []
    if not parent.exists():
        return out
    for d in glob(str(parent / f"-_{kind}_-_*")):
        if not Path(d).is_dir():
            continue
        mk = _month_of(Path(d).name)
        mdt = datetime.strptime(mk + "-15", "%Y-%m-%d") if mk else None
        for f in glob(str(Path(d) / "*.fit*")):
            filt, exp = _parse_cal_fname(Path(f).name)
            out.append(dict(path=f, month=mdt, filt=filt, exptime=exp))
    return out


def _scan_light_needs(light_dir):
    """광폴더의 LIGHT 파일명에서 필요한 (필터 set, 노출 set) 추출(파일명 기반, 빠름).

    상위에 LIGHT 원본이 없고 Good_fits/ 에만 남아 있는 폴더가 있다(원본 정리 이후).
    그 경우 상위만 훑으면 필터 집합이 비어 FLAT 이 통째로 누락되고 DARK 도 '가용 노출 전체'로
    잘못 잡히므로, Good_fits/ → Bad_fits/ 순으로 폴백해 실제 관측 구성을 읽는다.
    """
    def _scan(d):
        filters, exptimes = set(), set()
        for f in glob(str(Path(d) / "*.fit*")):
            n = Path(f).name
            if "_LIGHT_" not in n.upper():
                continue
            filt, exp = _parse_cal_fname(n)
            if filt and filt not in ("-", ""):
                filters.add(filt)
            if exp is not None:
                exptimes.add(exp)
        return sorted(filters), sorted(exptimes)

    light_dir = Path(light_dir)
    for d in (light_dir, light_dir / GOOD_DIR_NAME, light_dir / _astro_utilities.bad_fits_dir):
        if not Path(d).is_dir():
            continue
        filters, exptimes = _scan(d)
        if filters or exptimes:
            return filters, exptimes
    return [], []


#%%
#########################################
# 1) cal 복사
#########################################
def copy_calibration(light_dir, info, basedir, dry_run=False, verbose=False, log_file=None):
    """A3 에서 bias/dark/flat 을 찾아 light_dir 로 복사.

    매칭 우선순위 (완전 일치가 없으면 '가장 가까운' 것 선택):
      - BIAS : 관측월에 가장 가까운 월
      - DARK : 노출시간 정확 일치 우선 → 없으면 가장 가까운 노출시간, 그다음 가까운 월
      - FLAT : 같은 필터 우선 + 가장 가까운 월. 해당 optic(Cal_<optic>)에 그 필터가
               없으면 같은 CCD/bin 의 다른 optic 폴더에서 같은 필터를 가까운 월로 대체.
    이미 광폴더에 있는 파일은 건너뜀.
    """
    ccd, binn, optic, date = info["ccd"], info["bin"], info["optic"], info["date"]
    try:
        obs_dt = datetime.strptime(date, "%Y-%m-%d")
    except ValueError:
        obs_dt = None
    cal_roots = _cal_roots(basedir, ccd, binn)

    need_filters, need_exptimes = _scan_light_needs(light_dir)
    if verbose:
        print(f"    필요 필터={need_filters}, 노출={need_exptimes}")

    def month_dist(mdt):
        if mdt is None or obs_dt is None:
            return 10 ** 9
        return abs((mdt - obs_dt).days)

    def nearest_month_paths(cands):
        """월 정보가 있는 후보 중 관측월에 가장 가까운 월의 파일 경로들."""
        months = [c["month"] for c in cands if c["month"] is not None]
        if not months:
            return [c["path"] for c in cands]
        best = min(months, key=month_dist)
        return [c["path"] for c in cands if c["month"] == best]

    to_copy, notes = [], []

    # --- BIAS: 관측월에 가장 가까운 월 ---
    bias_idx = _index_cal_any(cal_roots, "BIAS", notes)
    if bias_idx:
        to_copy += nearest_month_paths(bias_idx)
    else:
        notes.append("BIAS 후보 없음")

    # --- DARK: 노출 정확 일치 우선 → 없으면 최근접 노출 ---
    dark_idx = _index_cal_any(cal_roots, "DARK", notes)
    if dark_idx:
        avail_exps = sorted({c["exptime"] for c in dark_idx if c["exptime"] is not None})
        targets = need_exptimes if need_exptimes else avail_exps
        for e in targets:
            exact = [c for c in dark_idx if c["exptime"] == e]
            if exact:
                to_copy += nearest_month_paths(exact)
            elif avail_exps:
                e2 = min(avail_exps, key=lambda x: abs(x - e))
                near = [c for c in dark_idx if c["exptime"] == e2]
                to_copy += nearest_month_paths(near)
                notes.append(f"DARK {e}s 정확 일치 없음 → 최근접 {e2}s 사용")
    else:
        notes.append("DARK 후보 없음")

    # --- FLAT: 필터 일치 + 최근월 (optic 폴더 없거나 필터 없으면 타 optic 폴백) ---
    flat_parents = _flat_parents(cal_roots, optic)
    for filt in need_filters:
        chosen = []
        for pi, parent in enumerate(flat_parents):
            match = [c for c in _index_cal(parent, "FLAT") if c["filt"] == filt]
            if match:
                chosen = nearest_month_paths(match)
                if pi > 0:
                    notes.append(f"FLAT {filt}: '{flat_parents[0].parent.name}/Cal_{optic}' 에 없음 → "
                                     f"'{parent.parent.name}/{parent.name}' 대체")
                break
        if chosen:
            to_copy += chosen
        else:
            notes.append(f"FLAT {filt} 후보 없음")

    # 복사 실행 (중복 제거, 기존 파일 건너뜀)
    n_copied, n_skip = 0, 0
    for src in dict.fromkeys(to_copy):
        dst = Path(light_dir) / Path(src).name
        if dst.exists():
            n_skip += 1
            continue
        if not dry_run:
            shutil.copy2(src, dst)
        n_copied += 1
    if log_file:
        pfx = "(dry-run) " if dry_run else ""
        note_s = (" | 비고: " + "; ".join(notes)) if notes else ""
        _log(log_file, f"  {pfx}cal 복사: {n_copied}개 (기존 {n_skip}개 건너뜀){note_s}",
                  verbose=verbose, log_type="SUCCESS")
    return n_copied


#%%
#########################################
# 1.5) 품질 검사 → 불량 프레임 Bad_fits 로 이동
#########################################
def _qc_assess_one(args):
    """워커: 프레임 1장 품질 판독. 반환 (path, is_good, msg, err)."""
    fpath, qc_kwargs = args
    try:
        good, msg, _m = _astro_utilities.assess_fits_quality(
            Path(fpath), verbose=False, plot=False, **qc_kwargs)
        return (fpath, good, msg, None)
    except Exception as e:
        return (fpath, True, "", repr(e))   # 판독 실패 → 안전하게 양품 간주


def quality_check(light_dir, dry_run=False, verbose=False, log_file=None, qc_kwargs=None,
                  workers=1, skip_existing=False):
    """LIGHT 프레임 품질을 판독하여 양품은 Good_fits/, 불량은 Bad_fits/ 로 '복사'한다.
    원본은 광폴더에 그대로 보존하며, 이후 reduce 단계는 Good_fits/ 의 양품만 처리한다.
    판독은 workers 개로 병렬, 복사는 부모에서 직렬(레이스 방지).
    이미 복사된 파일은 건너뛰어 재실행에 안전(idempotent).
    """
    light_dir = Path(light_dir)
    good_dir = light_dir / GOOD_DIR_NAME
    bad_dir = light_dir / _astro_utilities.Bad_fits_dir
    qc_kwargs = qc_kwargs or {}
    # 원본 LIGHT 만 (Good_fits/Bad_fits/reduced 등 하위 사본 제외)
    lights = [f for f in sorted(glob(str(light_dir / "*.fit*")))
              if "_LIGHT_" in Path(f).name.upper()]
    if not lights:
        return 0, 0

    # 폴더 단위 빠른 스킵: 이미 양품+불량 사본이 원본 수 이상이면 재판독 생략
    if skip_existing and not dry_run and good_dir.exists():
        n_done = _n_fits(good_dir) + _n_fits(bad_dir)
        if n_done >= len(lights):
            if log_file:
                _log(log_file, f"  품질검사 이미 완료({n_done}≥{len(lights)}) → 스킵",
                          verbose=verbose, log_type="INFO")
            return _n_fits(good_dir), _n_fits(bad_dir)

    items = [(f, qc_kwargs) for f in lights]
    if workers and workers > 1 and len(items) > 1:
        with _mp_pool(workers) as pool:
            results = pool.map(_qc_assess_one, items)
    else:
        results = [_qc_assess_one(it) for it in items]

    n_good, n_bad = 0, 0
    for fpath, good, msg, err in results:
        fpath = Path(fpath)
        is_good = bool(good or err)   # 판독 실패는 안전하게 양품 취급
        if is_good:
            n_good += 1
            dest_dir, reason = good_dir, None
        else:
            n_bad += 1
            dest_dir, reason = bad_dir, msg.split("사유:")[-1].strip()

        if dry_run:
            if log_file and not is_good:
                _log(log_file, f"  (dry-run) 불량→{bad_dir.name} 복사 예정: {fpath.name} | {reason}",
                          verbose=verbose, log_type="WARNING")
            continue

        os.makedirs(dest_dir, exist_ok=True)
        dst = dest_dir / fpath.name
        if not dst.exists():
            shutil.copy2(str(fpath), str(dst))
        if not is_good:
            with open(bad_dir / f"{fpath.stem}.log", "w", encoding="utf-8") as fh:
                fh.write(msg + "\n")
            if log_file:
                _log(log_file, f"  ✗ 불량→{bad_dir.name} 복사: {fpath.name} | {reason}",
                          verbose=verbose, log_type="WARNING")
    if log_file:
        pfx = "(dry-run) " if dry_run else ""
        _log(log_file,
                  f"  {pfx}품질검사: 양품 {n_good}→{GOOD_DIR_NAME}/, 불량 {n_bad}→{bad_dir.name}/ "
                  f"(원본 보존, workers={workers})",
                  verbose=verbose, log_type="SUCCESS")
    return n_good, n_bad


#%%
#########################################
# 2) 마스터 생성 + 리덕션 (ccdproc)
#########################################
def _probe_shape(path):
    """FITS 데이터 shape 을 헤더만 읽어 얻는다. 열리지 않으면 None(손상 파일 걸러내기용)."""
    try:
        with fits.open(path, memmap=False) as hdul:
            for hdu in hdul:
                if getattr(hdu, "data", None) is not None or hdu.header.get("NAXIS", 0) >= 2:
                    h = hdu.header
                    if int(h.get("NAXIS", 0)) >= 2:
                        return (int(h["NAXIS2"]), int(h["NAXIS1"]))
    except Exception:
        return None
    return None


def _sane_cal_files(files, log_file=None, kind="", verbose=False):
    """결합 전 위생검사: 열리지 않는 파일을 버리고, shape 이 섞여 있으면 최빈 shape 만 남긴다.

    실제로 (a) 잘린 FITS 로 'buffer is too small', (b) bias 와 flat 의 shape 이 전치/1px 어긋나
    'operands could not be broadcast' 로 폴더 전체가 죽는 사례가 있었다.
    """
    ok, shapes = [], {}
    for f in files:
        s = _probe_shape(f)
        if s is None:
            if log_file:
                _log(log_file, f"  cal 손상 파일 제외({kind}): {Path(f).name}",
                     verbose=verbose, log_type="WARNING")
            continue
        ok.append((f, s))
        shapes[s] = shapes.get(s, 0) + 1
    if not ok:
        return [], None
    best = max(shapes, key=lambda s: (shapes[s], -abs(s[0] * s[1])))
    kept = [f for f, s in ok if s == best]
    if len(shapes) > 1 and log_file:
        _log(log_file,
             f"  cal shape 혼재({kind}): {shapes} → {best} {len(kept)}장만 사용",
             verbose=verbose, log_type="WARNING")
    return kept, best


def _combine_median(files):
    """median + 3σ clip 결합. CCDData 반환."""
    return combine(list(files), method="median",
                   sigma_clip=True, sigma_clip_low_thresh=3, sigma_clip_high_thresh=3,
                   sigma_clip_func=np.ma.median, sigma_clip_dev_func=np.ma.std,
                   unit="adu", mem_limit=MEM_LIMIT)


def select_calibration_sources(light_dir, info, basedir, verbose=False, cal_max_days=0,
                               cal_max_days_bias=None, cal_max_days_dark=None,
                               cal_max_days_flat=None):
    """A3 에서 마스터 생성에 쓸 cal '원본 경로'를 선택(복사하지 않음).

    매칭 우선순위(완전 일치 없으면 가장 가까운 것):
      BIAS: 관측월 최근접 / DARK: 노출 정확→최근접, 그다음 월 / FLAT: 필터 일치 + 최근월(optic 폴백)

    거리제한은 cal 종류별로 따로 건다(>0 이면 최근접조차 그 일수를 넘을 때 해당 cal 을 버림,
    0 이면 무제한). 종류별 값이 None 이면 공통값 cal_max_days 를 쓴다.

    ★ 종류별로 나눈 이유(2026-07-26 실측): 최근접 bias/dark 는 390일 떨어진 것을 써도 차등측광
      RMS 가 0.99~1.00 배로 사실상 무해하고 페데스탈·잔여 핫픽셀만 줄었다. 반면 FLAT 은 92일
      된 것은 RMS 를 7% 개선했지만 359일 된 것은 RMS 10% 악화 + 고정패턴 잡음 27% 증가였다.
      → 거리에 민감한 쪽은 다크가 아니라 플랫이므로 같은 값으로 묶으면 손해다.
    반환: dict(bias=[paths], darks={exptime:[paths]}, flats={filter:[paths]}, notes=[...])
    """
    lim_bias = cal_max_days if cal_max_days_bias is None else cal_max_days_bias
    lim_dark = cal_max_days if cal_max_days_dark is None else cal_max_days_dark
    lim_flat = cal_max_days if cal_max_days_flat is None else cal_max_days_flat

    ccd, binn, optic, date = info["ccd"], info["bin"], info["optic"], info["date"]
    try:
        obs_dt = datetime.strptime(date, "%Y-%m-%d")
    except ValueError:
        obs_dt = None
    cal_roots = _cal_roots(basedir, ccd, binn)
    need_filters, need_exptimes = _scan_light_needs(light_dir)
    if verbose:
        print(f"    필요 필터={need_filters}, 노출={need_exptimes}, "
              f"허용일수 bias={lim_bias or '무제한'}/dark={lim_dark or '무제한'}/"
              f"flat={lim_flat or '무제한'}")

    def month_dist(mdt):
        if mdt is None or obs_dt is None:
            return 10 ** 9
        return abs((mdt - obs_dt).days)

    def nearest_month(cands, limit):
        """관측월에 가장 가까운 월의 후보들. limit>0 이고 그 최근접조차
        허용 일수를 넘으면 [] 를 돌려 '너무 먼 cal' 을 버린다."""
        months = [c["month"] for c in cands if c["month"] is not None]
        if not months:
            return list(cands)   # 월 정보 없는 후보는 거리 판단 불가 → 유지
        best = min(months, key=month_dist)
        if limit and month_dist(best) > limit:
            return []
        return [c for c in cands if c["month"] == best]

    notes = []
    bias_paths, dark_groups, flat_groups = [], {}, {}

    bias_idx = _index_cal_any(cal_roots, "BIAS", notes)
    if bias_idx:
        sel = nearest_month(bias_idx, lim_bias)
        bias_paths = [c["path"] for c in sel]
        if not sel:
            notes.append(f"BIAS 최근접 cal이 허용범위(±{lim_bias}일) 밖 → 미사용")
    else:
        notes.append("BIAS 후보 없음")

    dark_idx = _index_cal_any(cal_roots, "DARK", notes)
    if dark_idx:
        avail = sorted({c["exptime"] for c in dark_idx if c["exptime"] is not None})
        targets = need_exptimes if need_exptimes else avail
        for e in targets:
            exact = [c for c in dark_idx if c["exptime"] == e]
            if exact:
                sel, key = nearest_month(exact, lim_dark), e
            elif avail:
                e2 = min(avail, key=lambda x: abs(x - e))
                sel, key = nearest_month([c for c in dark_idx if c["exptime"] == e2],
                                         lim_dark), e2
                notes.append(f"DARK {e}s 정확 일치 없음 → 최근접 {e2}s 사용")
            else:
                sel, key = [], e
            if sel:
                grp = dark_groups.setdefault(key, [])
                for c in sel:
                    if c["path"] not in grp:
                        grp.append(c["path"])
            elif lim_dark and (exact or avail):
                notes.append(f"DARK {key}s 최근접 cal이 허용범위(±{lim_dark}일) 밖 → 미사용")
    else:
        notes.append("DARK 후보 없음")

    flat_parents = _flat_parents(cal_roots, optic)
    for filt in need_filters:
        chosen, dropped_far = [], False
        for pi, parent in enumerate(flat_parents):
            match = [c for c in _index_cal(parent, "FLAT") if c["filt"] == filt]
            if match:
                sel = nearest_month(match, lim_flat)
                chosen = [c["path"] for c in sel]
                if not sel and lim_flat:
                    dropped_far = True
                if pi > 0 and chosen:
                    notes.append(f"FLAT {filt}: '{flat_parents[0].parent.name}/Cal_{optic}' 에 없음 → "
                                     f"'{parent.parent.name}/{parent.name}' 대체")
                break
        if chosen:
            flat_groups[filt] = chosen
        elif dropped_far:
            notes.append(f"FLAT {filt} 최근접 cal이 허용범위(±{lim_flat}일) 밖 "
                         f"→ 미사용(nightsky self-flat 권장)")
        else:
            notes.append(f"FLAT {filt} 후보 없음")

    return dict(bias=bias_paths, darks=dark_groups, flats=flat_groups, notes=notes)


def build_masters(light_dir, info, basedir, dry_run=False, force=False, verbose=False, log_file=None,
                  cal_max_days=0, cal_max_days_bias=None, cal_max_days_dark=None,
                  cal_max_days_flat=None):
    """A3 원본 cal 을 '직접 읽어' master_files/ 를 생성한다(광폴더로 복사하지 않음).
    이미 마스터가 있으면(force=False) 재생성을 생략한다.
    거리제한은 cal 종류별로 걸 수 있다(None 이면 공통값 cal_max_days).

    ★ 마스터 1종이 실패해도 폴더 전체를 죽이지 않는다. 예전에는 flat 결합/차감에서 난
    예외가 그대로 올라가 reduce 까지 통째로 스킵됐다(shape 불일치·손상 FITS 사례)."""
    light_dir = Path(light_dir)
    master_dir = light_dir / _astro_utilities.master_dir

    existing = glob(str(master_dir / "master_*.fits"))
    if existing and not force:
        if log_file:
            _log(log_file, f"  마스터 이미 존재({len(existing)}개) → 생성 생략",
                      verbose=verbose, log_type="INFO")
        return master_dir

    src = select_calibration_sources(light_dir, info, basedir, verbose=verbose,
                                     cal_max_days=cal_max_days,
                                     cal_max_days_bias=cal_max_days_bias,
                                     cal_max_days_dark=cal_max_days_dark,
                                     cal_max_days_flat=cal_max_days_flat)
    nb = len(src["bias"])
    nd = sum(len(v) for v in src["darks"].values())
    nf = sum(len(v) for v in src["flats"].values())
    if log_file:
        note_s = (" | 비고: " + "; ".join(src["notes"])) if src["notes"] else ""
        _log(log_file,
                  f"  A3 원본 cal(직접 읽기): BIAS {nb}, DARK {nd}{sorted(src['darks'])}, "
                  f"FLAT {nf}{list(src['flats'])}{note_s}",
                  verbose=verbose, log_type="INFO")
    if dry_run:
        return None
    if nb == 0 and nd == 0 and nf == 0:
        if log_file:
            _log(log_file, "  A3에서 cal 원본을 찾지 못함 → 마스터 생성 불가",
                      verbose=verbose, log_type="ERROR")
        return None
    os.makedirs(master_dir, exist_ok=True)
    made = []

    # --- master bias ---
    # LIGHT 와 shape 이 같은 cal 만 쓴다(전치/1px 어긋난 cal 이 섞여 있는 CCD 가 있다).
    ref_shape = None
    for probe_dir in (light_dir, light_dir / GOOD_DIR_NAME):
        for f in glob(str(Path(probe_dir) / "*.fit*")):
            if "_LIGHT_" in Path(f).name.upper():
                ref_shape = _probe_shape(f)
                break
        if ref_shape:
            break

    def _clean(paths, kind):
        keep, shape = _sane_cal_files(paths, log_file=log_file, kind=kind, verbose=verbose)
        if keep and ref_shape and shape != ref_shape:
            same = [p for p in keep if _probe_shape(p) == ref_shape]
            if same:
                if log_file:
                    _log(log_file, f"  {kind}: LIGHT shape{ref_shape} 와 다른 {shape} 제외",
                         verbose=verbose, log_type="WARNING")
                return same
            if log_file:
                _log(log_file,
                     f"  {kind}: LIGHT shape{ref_shape} 와 맞는 cal 이 없음{shape} → 사용 안 함",
                     verbose=verbose, log_type="WARNING")
            return []
        return keep

    mbias = None
    bias_files = _clean(src["bias"], "BIAS")
    if bias_files:
        try:
            mbias = _combine_median(bias_files)
            mbias.write(master_dir / "master_bias.fits", overwrite=True)
            made.append("bias")
            if verbose:
                print("    master_bias.fits 생성")
        except Exception as e:
            mbias = None
            if log_file:
                _log(log_file, f"  master_bias 생성 실패 → 건너뜀: {e!r}",
                     verbose=verbose, log_type="ERROR")

    # --- master dark (노출시간별) ---
    for exp, paths in sorted(src["darks"].items()):
        paths = _clean(paths, f"DARK {exp}s")
        if not paths:
            continue
        try:
            md = _combine_median(paths)
            md.write(master_dir / f"master_dark_{int(round(float(exp)))}sec.fits", overwrite=True)
            made.append(f"dark{int(round(float(exp)))}")
            if verbose:
                print(f"    master_dark_{int(round(float(exp)))}sec.fits ({len(paths)}장)")
        except Exception as e:
            if log_file:
                _log(log_file, f"  master_dark_{exp}s 생성 실패 → 건너뜀: {e!r}",
                     verbose=verbose, log_type="ERROR")

    # --- master flat (필터별, bias 차감 후 정규화) ---
    for filt, paths in src["flats"].items():
        paths = _clean(paths, f"FLAT {filt}")
        if not paths:
            continue
        try:
            mflat = _combine_median(paths)
            fdata = mflat.data.astype(np.float32)
            if mbias is not None:
                bdata = mbias.data.astype(np.float32)
                if bdata.shape == fdata.shape:
                    fdata = fdata - bdata
                elif log_file:      # 여기서 예외가 나 폴더가 통째로 죽던 자리
                    _log(log_file,
                         f"  FLAT {filt}: bias shape{bdata.shape} != flat shape{fdata.shape} "
                         f"→ bias 차감 생략(플랫만 정규화)",
                         verbose=verbose, log_type="WARNING")
            med = np.nanmedian(fdata)
            if med != 0:
                fdata = fdata / med
            fits.PrimaryHDU(data=fdata.astype(np.float32),
                            header=mflat.header).writeto(
                master_dir / f"master_flat_{filt}_norm.fits", overwrite=True)
            made.append(f"flat{filt}")
            if verbose:
                print(f"    master_flat_{filt}_norm.fits ({len(paths)}장)")
        except Exception as e:
            if log_file:
                _log(log_file, f"  master_flat_{filt} 생성 실패 → 건너뜀: {e!r}",
                     verbose=verbose, log_type="ERROR")

    if log_file:
        if made:
            _log(log_file,
                 f"  마스터 생성 완료 → {master_dir.name}/ ({', '.join(made)}) (A3 원본 직접 사용)",
                 verbose=verbose, log_type="SUCCESS")
        else:
            _log(log_file, "  마스터를 하나도 만들지 못함 → 무보정 통과로 진행",
                 verbose=verbose, log_type="WARNING")
    return master_dir


def _load_masters(master_dir):
    master_dir = Path(master_dir)
    mbias = None
    bpath = master_dir / "master_bias.fits"
    if bpath.exists():
        mbias = fits.getdata(bpath).astype(np.float32)
    darks = {}
    for f in glob(str(master_dir / "master_dark_*sec.fits")):
        m = re.search(r"master_dark_(\d+)sec", Path(f).name)
        if m:
            darks[int(m.group(1))] = fits.getdata(f).astype(np.float32)
    flats = {}
    for f in glob(str(master_dir / "master_flat_*_norm.fits")):
        m = re.search(r"master_flat_(.+)_norm", Path(f).name)
        if m:
            flats[m.group(1)] = fits.getdata(f).astype(np.float32)
    return mbias, darks, flats


_RED = {}   # 워커 프로세스별 마스터 캐시 (initializer 로 채움)


def _reduce_init(master_dir, reduced_dir, force=False):
    """워커 초기화: 마스터를 1회 로드해 메모리에 보관."""
    mbias, darks, flats = _load_masters(master_dir)
    _RED["mbias"] = mbias
    _RED["darks"] = darks
    _RED["flats"] = flats
    _RED["dark_exps"] = sorted(darks.keys())
    _RED["outdir"] = Path(reduced_dir)
    _RED["force"] = force


def _reduce_one(fpath):
    """워커: LIGHT 1장 전처리. 반환 (status, info, stats_dict)."""
    try:
        fpath = Path(fpath)
        out = _RED["outdir"] / fpath.name
        if out.exists() and not _RED.get("force", False):
            return ("skip", fpath.name, None)
        mbias, darks, flats = _RED["mbias"], _RED["darks"], _RED["flats"]
        dark_exps = _RED["dark_exps"]
        with fits.open(fpath) as hdul:
            hdr = hdul[0].header
            data = hdul[0].data.astype(np.float32)
        try:
            exptime = float(hdr.get("EXPTIME", hdr.get("EXPOSURE", 0)))
        except (TypeError, ValueError):
            exptime = 0.0
        filt = str(hdr.get("FILTER", "")).strip()

        # dark: 노출시간 일치 우선, 없으면 가장 가까운 것을 bias 기준으로 스케일
        dark_use = None
        if dark_exps:
            if int(round(exptime)) in darks:
                dark_use = darks[int(round(exptime))]
            else:
                nearest = min(dark_exps, key=lambda e: abs(e - exptime))
                if mbias is not None and nearest > 0:
                    dark_use = mbias + (darks[nearest] - mbias) * (exptime / nearest)
                else:
                    dark_use = darks[nearest]

        red = data.copy()
        dark_applied = False
        bias_applied = False
        if dark_use is not None:
            red = red - dark_use
            dark_applied = True
        elif mbias is not None:
            red = red - mbias
            bias_applied = True
        flat_applied = False
        if filt in flats:
            fl = flats[filt]
            red = np.where(fl != 0, red / fl, red)
            flat_applied = True

        # 실제 적용된 보정만 이력에 남긴다(부분 cal / 무보정 통과 구분).
        # FITS HISTORY 는 ASCII 만 허용하므로 영문으로 기록한다.
        applied = [n for n, on in (("bias", bias_applied), ("dark", dark_applied),
                                   ("flat", flat_applied)) if on]
        prov = ("+".join(applied) + " applied") if applied else "no calibration (passthrough)"
        hdr["HISTORY"] = f"reduced by 02_01 (ccdproc): {prov}"
        fits.PrimaryHDU(data=red.astype(np.float32), header=hdr).writeto(out, overwrite=True)
        st = _frame_stats(red)
        return ("ok", fpath.name, dict(file=fpath.name, filter=filt, exptime=exptime,
                dark_applied=dark_applied, flat_applied=flat_applied,
                median=st["median"], mean=st["mean"], std=st["std"],
                min=st["min"], max=st["max"]))
    except Exception as e:
        return ("err", f"{Path(fpath).name}: {e!r}", None)


def reduce_lights(light_dir, dry_run=False, force=False, verbose=False, log_file=None, workers=1, skip_existing=False):
    """master_files/ 를 이용해 LIGHT 프레임을 전처리 → reduced/. (workers 개 병렬)
    품질검사(qc)가 수행되어 Good_fits/ 가 있으면 그 양품만 전처리하고,
    없으면 광폴더 원본 LIGHT 를 전처리한다."""
    light_dir = Path(light_dir)
    master_dir = light_dir / _astro_utilities.master_dir
    reduced_dir = light_dir / _astro_utilities.reduced_dir

    good_dir = light_dir / GOOD_DIR_NAME
    src_dir = good_dir if good_dir.exists() else light_dir

    # 폴더 단위 빠른 스킵: reduced/ 가 입력 LIGHT 수 이상이면 make_summary 없이 생략
    if skip_existing and not dry_run:
        n_src = _n_lights(src_dir)
        if n_src > 0 and _n_fits(reduced_dir) >= n_src:
            if log_file:
                _log(log_file, f"  전처리 이미 완료({_n_fits(reduced_dir)}≥{n_src}) → 스킵",
                          verbose=verbose, log_type="INFO")
            return _n_fits(reduced_dir)

    if log_file and src_dir == good_dir:
        _log(log_file, f"  전처리 입력: {GOOD_DIR_NAME}/ (품질 양품만)",
                  verbose=verbose, log_type="INFO")

    summary = _astro_utilities.make_summary(str(src_dir / "*.fit*"), verify_fix=True)
    if summary is None or "IMAGETYP" not in summary.columns:
        return 0
    lights = summary[summary["IMAGETYP"].astype(str).str.contains("LIGHT", case=False, na=False)]
    if len(lights) == 0:
        if log_file:
            _log(log_file, "  LIGHT 프레임 없음", verbose=verbose, log_type="WARNING")
        return 0
    if dry_run:
        if log_file:
            _log(log_file, f"  (dry-run) 전처리 예정 LIGHT {len(lights)}장 → reduced/",
                      verbose=verbose, log_type="INFO")
        return len(lights)

    # cal(bias/dark/flat)이 하나도 없어도 '무보정 통과(passthrough)'로 reduced/ 를 생성한다.
    # 이렇게 하면 뒤따르는 nightsky flat(과학 프레임 자체로 만드는 self-flat)·솔빙·측광이
    # 계속 진행된다. bias/dark/flat 중 일부라도 있으면 _reduce_one 이 그것만 적용한다.
    if not glob(str(master_dir / "master_*.fits")):
        if log_file:
            _log(log_file,
                      "  cal(bias/dark/flat) 없음 → 무보정 통과복사로 reduced/ 생성 "
                      "(이후 nightsky flat·솔빙·측광은 계속 진행)",
                      verbose=verbose, log_type="WARNING")
    os.makedirs(reduced_dir, exist_ok=True)
    light_paths = [str(Path(r["file"])) for _, r in lights.iterrows()]

    if workers and workers > 1 and len(light_paths) > 1:
        with _mp_pool(workers, initializer=_reduce_init,
                      initargs=(str(master_dir), str(reduced_dir), force)) as pool:
            results = pool.map(_reduce_one, light_paths)
    else:
        _reduce_init(str(master_dir), str(reduced_dir), force)
        results = [_reduce_one(p) for p in light_paths]

    n_ok = sum(1 for s, _, _ in results if s in ("ok", "skip"))
    n_err = sum(1 for s, _, _ in results if s == "err")

    # 프레임별 통곗값 CSV → 관측폴더 logs/
    _write_frame_stats(light_dir, "reduce_stats.csv",
                       ["file", "filter", "exptime", "dark_applied", "flat_applied",
                        "median", "mean", "std", "min", "max"],
                       [r[2] for r in results if r[2]], log_file, verbose)

    if log_file:
        for s, info, _ in results:
            if s == "err":
                _log(log_file, f"  ✗ 전처리 실패: {info}", verbose=verbose, log_type="ERROR")
        _log(log_file, f"  전처리 완료 {n_ok}장 (실패 {n_err}) → {reduced_dir.name}/ (workers={workers})",
                  verbose=verbose, log_type="SUCCESS")
    return n_ok


#%%
#########################################
# 2.5) night sky flat (자체 하늘평탄화) — 먼지 도넛/비네팅 잔차 제거
#########################################
# 외계행성 관측은 한 시야 고정(비디더링)이라 단순 median 하늘평탄은 별 위치에
# 어두운 링을 남긴다. 그래서 필터별 median 결합 → 별 검출·마스킹 → 저주파 조명
# 패턴만 추출(photutils Background2D) → 정규화한 nightskyflat 을 만들고,
# reduced/ 를 그것으로 나눠 reduced_nightsky/ 에 저장한다(도넛/비네팅만 제거, 별 잔상 없음).
def _inv_median(a):
    """combine 스케일 함수: 각 프레임을 median≈1 로 맞춰 하늘밝기 차이를 상쇄."""
    m = float(np.ma.median(a))
    return 1.0 / m if (m != 0.0 and np.isfinite(m)) else 1.0


def _combine_scaled_median(files):
    """프레임별 median 정규화 후 median + 3σ clip 결합. CCDData 반환."""
    return combine(list(files), method="median", scale=_inv_median,
                   sigma_clip=True, sigma_clip_low_thresh=3, sigma_clip_high_thresh=3,
                   sigma_clip_func=np.ma.median, sigma_clip_dev_func=np.ma.std,
                   unit="adu", mem_limit=MEM_LIMIT)


def _lowfreq_illum(data, box=64, sigma=3.0, dilate=3):
    """별을 마스킹하고 저주파 조명 패턴(비네팅/먼지 도넛)만 추정하여 반환."""
    from astropy.stats import sigma_clipped_stats, SigmaClip
    from photutils.background import Background2D, MedianBackground
    from scipy.ndimage import binary_dilation
    data = np.asarray(data, dtype=np.float32)
    finite = np.isfinite(data)
    if finite.any():
        _, med, std = sigma_clipped_stats(data[finite], sigma=sigma)
    else:
        med, std = 0.0, 0.0
    star_mask = (data > med + 3 * std) | (~finite)   # 별/불량픽셀 마스크
    if dilate > 0:
        star_mask = binary_dilation(star_mask, iterations=dilate)
    bkg = Background2D(data, box, filter_size=3,
                       sigma_clip=SigmaClip(sigma=sigma),
                       bkg_estimator=MedianBackground(),
                       mask=star_mask, exclude_percentile=90)
    return bkg.background.astype(np.float32)


def build_nightsky_flats(light_dir, dry_run=False, force=False, verbose=False, log_file=None,
                         box=64, minframes=10, maxframes=100):
    """reduced/ 의 프레임을 필터별로 결합해 master_files/nightskyflat-<filt>_norm.fits 생성.
    이미 있으면(force=False) 생략. 프레임이 minframes 미만인 필터는 생략(원본 복사로 대체)."""
    light_dir = Path(light_dir)
    reduced_dir = light_dir / _astro_utilities.reduced_dir
    master_dir = light_dir / _astro_utilities.master_dir
    if not reduced_dir.exists():
        if log_file:
            _log(log_file, "  reduced/ 없음 → nightsky flat 생성 생략", verbose=verbose, log_type="WARNING")
        return {}

    # 필터별 그룹핑(헤더 기반)
    groups = {}
    for f in sorted(glob(str(reduced_dir / "*.fit*"))):
        try:
            filt = str(fits.getheader(f).get("FILTER", "")).strip() or "NONE"
        except Exception:
            continue
        groups.setdefault(filt, []).append(f)
    if not groups:
        return {}

    made = {}
    for filt, fl in sorted(groups.items()):
        outpath = master_dir / f"nightskyflat-{filt}_norm.fits"
        if outpath.exists() and not force:
            made[filt] = str(outpath)
            if log_file:
                _log(log_file, f"  nightskyflat-{filt} 이미 존재 → 생성 생략", verbose=verbose, log_type="INFO")
            continue
        if len(fl) < minframes:
            if log_file:
                _log(log_file, f"  [{filt}] 프레임 {len(fl)}<{minframes} → nightsky flat 생략(원본 복사로 대체)",
                          verbose=verbose, log_type="WARNING")
            continue
        # 밤 전체에 고르게 분포하도록 표본 추출(최대 maxframes 장)
        sel = fl
        if len(fl) > maxframes:
            step = len(fl) / maxframes
            sel = [fl[int(i * step)] for i in range(maxframes)]
        if dry_run:
            if log_file:
                _log(log_file, f"  (dry-run) [{filt}] {len(sel)}장으로 nightskyflat 생성 예정",
                          verbose=verbose, log_type="INFO")
            made[filt] = "(dry-run)"
            continue
        os.makedirs(master_dir, exist_ok=True)
        try:
            M = _combine_scaled_median(sel)
            low = _lowfreq_illum(np.asarray(M.data, dtype=np.float32), box=box)
            low_med = float(np.nanmedian(low))
            nsflat = (low / low_med) if low_med else low
            hdr = M.header if getattr(M, "header", None) is not None else fits.Header()
            hdr["HISTORY"] = f"nightsky flat (star-masked lowfreq, box={box}, n={len(sel)})"
            fits.PrimaryHDU(data=nsflat.astype(np.float32), header=hdr).writeto(outpath, overwrite=True)
            made[filt] = str(outpath)
            if log_file:
                _log(log_file, f"  ✓ nightskyflat-{filt}_norm.fits 생성 ({len(sel)}장)",
                          verbose=verbose, log_type="SUCCESS")
        except Exception as e:
            if log_file:
                _log(log_file, f"  ✗ nightskyflat-{filt} 생성 실패: {e!r}", verbose=verbose, log_type="ERROR")
    return made


_NSF = {}   # 워커 프로세스별 nightskyflat 캐시


def _nsflat_up_to_date(light_dir):
    """reduced_nightsky/ 가 reduced/ 를 온전히·최신으로 반영하고 있는가.

    개수만 보면 낡은 보정본이 그대로 통과한다(2026-07-28: --force 재처리에서
    reduced/ 만 새것이 되고 보정본은 옛 파일이 남은 사고). 최신성까지 본다."""
    light_dir = Path(light_dir)
    red = light_dir / _astro_utilities.reduced_dir
    out = light_dir / _astro_utilities.reduced_nightsky_dir
    src = list(red.glob("*.fit*")) if red.exists() else []
    dst = list(out.glob("*.fit*")) if out.exists() else []
    if not src or len(dst) < len(src):
        return False
    return (max(p.stat().st_mtime for p in dst)
            >= max(p.stat().st_mtime for p in src))


def _nsf_apply_init(master_dir, out_dir, force=False):
    nsf = {}
    for f in glob(str(Path(master_dir) / "nightskyflat-*_norm.fits")):
        m = re.search(r"nightskyflat-(.+)_norm", Path(f).name)
        if m:
            nsf[m.group(1)] = fits.getdata(f).astype(np.float32)
    _NSF["flats"] = nsf
    _NSF["outdir"] = Path(out_dir)
    _NSF["force"] = bool(force)


def _frame_stats(arr):
    """프레임 통곗값(중앙값/평균/표준편차/최소/최대)을 dict 로."""
    a = np.asarray(arr, dtype=np.float32)
    return dict(median=float(np.nanmedian(a)), mean=float(np.nanmean(a)),
                std=float(np.nanstd(a)), min=float(np.nanmin(a)), max=float(np.nanmax(a)))


def _nsf_apply_one(fpath):
    """워커: reduced 1장을 nightskyflat 으로 나눠 reduced_nightsky/ 에 저장.
    반환 (status, name, stats_dict)."""
    try:
        fpath = Path(fpath)
        out = _NSF["outdir"] / fpath.name
        with fits.open(fpath) as hdul:
            hdr = hdul[0].header
            data = hdul[0].data.astype(np.float32)
        filt = str(hdr.get("FILTER", "")).strip() or "NONE"
        sb = _frame_stats(data)
        row = dict(file=fpath.name, filter=filt,
                   med_before=sb["median"], std_before=sb["std"],
                   min_before=sb["min"], max_before=sb["max"])
        # (2026-07-28 수정) 예전에는 force 와 무관하게 기존 파일이 있으면 무조건 스킵했다.
        # 그 탓에 --force 재처리에서 reduced/ 만 새 보정으로 바뀌고 reduced_nightsky/ 는
        # 옛 파일이 남았다. 02_02 측광은 기본이 reduced_nightsky/ 라 재처리가 결과에
        # 전혀 반영되지 않는 조용한 실패였다(C3 65폴더 중 58개, C1 108폴더 중 107개).
        #   ① force 면 무조건 다시 쓴다.
        #   ② force 가 아니어도 원본 reduced/ 가 더 새것이면 낡은 보정본이므로 다시 쓴다.
        #      (마스터 재결합 없이 낡은 폴더만 자동 복구된다)
        if out.exists() and not _NSF.get("force", False):
            stale = out.stat().st_mtime < fpath.stat().st_mtime
            if not stale:
                with fits.open(out) as h2:
                    sa = _frame_stats(h2[0].data)
                row.update(med_after=sa["median"], std_after=sa["std"], status="skip")
                return ("skip", fpath.name, row)
        nsf = _NSF["flats"].get(filt)
        if nsf is None:
            # 해당 필터 하늘평탄 없음 → 집합 완전성을 위해 원본 그대로 복사
            hdr["HISTORY"] = "nightsky flat: none for this filter, copied unchanged"
            fits.PrimaryHDU(data=data, header=hdr).writeto(out, overwrite=True)
            row.update(med_after=sb["median"], std_after=sb["std"], status="copy")
            return ("copy", fpath.name, row)
        corr = np.where((nsf > 0.01) & np.isfinite(nsf), data / nsf, data).astype(np.float32)
        hdr["HISTORY"] = "nightsky flat applied (star-masked low-frequency)"
        fits.PrimaryHDU(data=corr, header=hdr).writeto(out, overwrite=True)
        sa = _frame_stats(corr)
        row.update(med_after=sa["median"], std_after=sa["std"], status="ok")
        return ("ok", fpath.name, row)
    except Exception as e:
        return ("err", f"{Path(fpath).name}: {e!r}", None)


def apply_nightsky_flats(light_dir, dry_run=False, verbose=False, log_file=None, workers=1,
                         skip_existing=False, force=False):
    """reduced/ 를 nightskyflat 으로 나눠 reduced_nightsky/ 생성(workers 병렬, idempotent)."""
    light_dir = Path(light_dir)
    reduced_dir = light_dir / _astro_utilities.reduced_dir
    master_dir = light_dir / _astro_utilities.master_dir
    out_dir = light_dir / _astro_utilities.reduced_nightsky_dir
    if not reduced_dir.exists():
        return 0
    files = sorted(glob(str(reduced_dir / "*.fit*")))
    if not files:
        return 0

    # 폴더 단위 빠른 스킵: reduced_nightsky/ 가 reduced/ 수 이상이면 생략(force 면 안 함).
    if skip_existing and not dry_run and not force and _nsflat_up_to_date(light_dir):
        if log_file:
            _log(log_file, f"  nightsky 보정 이미 완료({_n_fits(out_dir)}≥{len(files)}) → 스킵",
                      verbose=verbose, log_type="INFO")
        return _n_fits(out_dir)

    if dry_run:
        if log_file:
            _log(log_file, f"  (dry-run) nightsky 보정 예정 {len(files)}장 → {out_dir.name}/",
                      verbose=verbose, log_type="INFO")
        return len(files)
    if not glob(str(master_dir / "nightskyflat-*_norm.fits")):
        if log_file:
            _log(log_file, "  nightskyflat 없음 → 보정 생략", verbose=verbose, log_type="WARNING")
        return 0
    os.makedirs(out_dir, exist_ok=True)

    if workers and workers > 1 and len(files) > 1:
        with _mp_pool(workers, initializer=_nsf_apply_init,
                      initargs=(str(master_dir), str(out_dir), bool(force))) as pool:
            results = pool.map(_nsf_apply_one, files)
    else:
        _nsf_apply_init(str(master_dir), str(out_dir), bool(force))
        results = [_nsf_apply_one(f) for f in files]

    n_ok = sum(1 for s, _, _ in results if s in ("ok", "skip", "copy"))
    n_copy = sum(1 for s, _, _ in results if s == "copy")
    n_skip = sum(1 for s, _, _ in results if s == "skip")
    n_err = sum(1 for s, _, _ in results if s == "err")

    # 프레임별 통곗값 CSV → 관측폴더 logs/
    _write_frame_stats(light_dir, "nsflat_stats.csv",
                       ["file", "filter", "med_before", "std_before",
                        "min_before", "max_before", "med_after", "std_after", "status"],
                       [r[2] for r in results if r[2]], log_file, verbose)

    if log_file:
        for s, info, _ in results:
            if s == "err":
                _log(log_file, f"  ✗ nightsky 보정 실패: {info}", verbose=verbose, log_type="ERROR")
        # 기존파일 스킵을 성공에 섞어 적으면 '재처리했다'고 오독된다 → 따로 밝힌다.
        n_new = n_ok - n_skip
        _log(log_file,
                  f"  nightsky 보정 {n_ok}장 (신규작성 {n_new}, 기존유지 {n_skip}, "
                  f"원본복사 {n_copy}, 실패 {n_err}) → {out_dir.name}/ (workers={workers})",
                  verbose=verbose, log_type="SUCCESS")
    return n_ok


def nightsky_flat(light_dir, dry_run=False, force=False, verbose=False, log_file=None, workers=1,
                  box=64, minframes=10, maxframes=100, skip_existing=False):
    """nightsky flat 생성 + 적용을 한 번에 수행."""
    # 폴더 단위 빠른 스킵: 보정본이 reduced/ 를 최신으로 반영하고 있으면 결합/적용 모두 생략.
    # (개수만 세면 낡은 보정본이 통과하므로 _nsflat_up_to_date 로 시각까지 본다)
    if skip_existing and not dry_run and not force:
        out_dir = Path(light_dir) / _astro_utilities.reduced_nightsky_dir
        if _nsflat_up_to_date(light_dir):
            if log_file:
                _log(log_file, f"  nightsky flat 이미 최신({_n_fits(out_dir)}장) → 스킵",
                          verbose=verbose, log_type="INFO")
            return _n_fits(out_dir)
    build_nightsky_flats(light_dir, dry_run=dry_run, force=force, verbose=verbose, log_file=log_file,
                         box=box, minframes=minframes, maxframes=maxframes)
    return apply_nightsky_flats(light_dir, dry_run=dry_run, verbose=verbose, log_file=log_file,
                               workers=workers, skip_existing=skip_existing, force=force)


#%%
#########################################
# 3) 플레이트 솔빙 (ASTAP → solve-field)
#########################################
# nova.astrometry.net API key: never written in code. Read from the environment variable
# ASTROMETRY_NET_API_KEY (your own key from https://nova.astrometry.net); without it the online step is skipped.
# API 키는 코드에 적지 않는다. 환경변수 ASTROMETRY_NET_API_KEY 에서 읽고, 없으면 온라인 단계를 건너뛴다.
ASTROMETRY_API_KEY = os.environ.get("ASTROMETRY_NET_API_KEY", "")


def _solve_astrometry_net(fpath, api_key, solve_timeout=600, verbose=False):
    """astrometry.net 온라인 API 로 솔빙 (네트워크 필요). 성공 시 헤더에 WCS 기록."""
    try:
        from astroquery.astrometry_net import AstrometryNet
    except Exception as e:
        if verbose:
            print("astroquery.astrometry_net import 실패:", e)
        return False
    ast = AstrometryNet()
    ast.api_key = api_key
    try:
        wcs_header = ast.solve_from_image(str(fpath), force_image_upload=True,
                                          solve_timeout=solve_timeout)
    except Exception as e:
        if verbose:
            print("astrometry.net API 실패:", e)
        return False
    if not wcs_header:
        return False
    with fits.open(str(fpath), mode="update") as hdul:
        for card in wcs_header:
            try:
                hdul[0].header.set(card, wcs_header[card], wcs_header.comments[card])
            except Exception:
                pass
        hdul.flush()
    return True


def solve_frame(fpath, downsample=4, cpulimit=60, use_api=True,
                api_key=ASTROMETRY_API_KEY, verbose=False, force=False):
    """플레이트 솔빙을 3단계로 시도. 이미 풀려있으면 즉시 종료(force=True 면 무시하고 재솔빙).
       ① ASTAP → ② solve-field(로컬 astrometry.net) → ③ astrometry.net API
    반환: (성공여부, 방법문자열)
    """
    fpath = Path(fpath)
    if not force:
        SOLVE, _, _ = _astro_utilities.checkPSolve(fpath)
        if SOLVE:
            return True, "already"

    # ① ASTAP (로컬, 빠름). macOS 등에서 .app 번들(GUI) 형태로 설치된 경우가 있어
    # (예: /Applications/ASTAP.app, PATH엔 심볼릭 링크로 연결) os.system 대신
    # subprocess 로 CLI 인자를 직접 넘겨 실행하고, GUI 이벤트 루프로 빠져 응답이
    # 없어지는 경우를 대비해 타임아웃을 둔다.
    if shutil.which("astap"):
        try:
            subprocess.run(["astap", "-f", str(fpath), "-wcs", "-analyse2", "-update"],
                          capture_output=True, timeout=cpulimit * 2, check=False)
        except subprocess.TimeoutExpired:
            if verbose:
                print(f"    ASTAP 타임아웃({cpulimit * 2}s) → 건너뜀: {fpath.name}")
        SOLVE, _, _ = _astro_utilities.checkPSolve(fpath)
        if SOLVE:
            return True, "astap"

    # ② solve-field (로컬 astrometry.net 설치본)
    if shutil.which("solve-field"):
        try:
            subprocess.run(["solve-field", "-O", "--cpulimit", str(cpulimit),
                           "--downsample", str(downsample), "--no-plots", str(fpath)],
                          capture_output=True, timeout=cpulimit + 60, check=False)
        except subprocess.TimeoutExpired:
            if verbose:
                print(f"    solve-field 타임아웃({cpulimit + 60}s) → 건너뜀: {fpath.name}")
        newf = fpath.parent / f"{fpath.stem}.new"
        if newf.exists():
            shutil.move(str(newf), str(fpath))
        SOLVE, _, _ = _astro_utilities.checkPSolve(fpath)
        if SOLVE:
            return True, "solve-field"

    # ③ astrometry.net 온라인 API (네트워크)
    if use_api and api_key:
        if verbose:
            print(f"    astrometry.net API 시도: {fpath.name}")
        if _solve_astrometry_net(fpath, api_key, verbose=verbose):
            SOLVE, _, _ = _astro_utilities.checkPSolve(fpath)
            if SOLVE:
                return True, "astrometry.net"

    return False, "failed"


def _solve_one(args):
    """워커: 프레임 1장 솔빙. 반환 방법 문자열."""
    f, use_api, api_key, force = args
    try:
        _ok, how = solve_frame(f, use_api=use_api, api_key=api_key, verbose=False, force=force)
        return how
    except Exception:
        return "failed"


#########################################
# 같은 파일명끼리 WCS(솔빙정보) 공유
#########################################
# 원본 LIGHT, Good_fits/, reduced/, reduced_nightsky/ 의 같은 이름 프레임은 픽셀 격자가
# 완전히 동일하다(리덕션·nightsky·QC 복사는 픽셀을 이동/재배열하지 않음). 따라서 한 사본에서
# 얻은 WCS 는 같은 이름의 모든 사본에 그대로 유효하다. 이를 이용해 (1) 이미 풀린 사본이 있으면
# 재솔빙 없이 WCS 를 복사하고, (2) 솔빙 후에는 원본 포함 모든 같은 이름 사본에 WCS 를 기록한다.
def _read_wcs_header(fpath):
    """FITS 에서 WCS(SIP 포함) 헤더를 추출. celestial WCS 가 없으면 None."""
    try:
        hdr = fits.getheader(str(fpath))
    except Exception:
        return None
    if "CRVAL1" not in hdr or "CTYPE1" not in hdr:
        return None
    try:
        from astropy.wcs import WCS
        w = WCS(hdr)
        if not w.has_celestial:
            return None
        return w.to_header(relax=True)   # 표준 + SIP 왜곡 카드
    except Exception:
        return None


def _apply_wcs_header(fpath, wcs_hdr):
    """추출한 WCS 카드를 대상 FITS 헤더에 기록(같은 픽셀격자라 그대로 유효)."""
    try:
        with fits.open(str(fpath), mode="update") as hdul:
            h = hdul[0].header
            for card in wcs_hdr.cards:
                try:
                    h[card.keyword] = (card.value, card.comment)
                except Exception:
                    pass
            h["HISTORY"] = "WCS shared from same-named solved frame (02_01)"
            hdul.flush()
        return True
    except Exception:
        return False


def _wcs_share_dirs(light_dir):
    """같은 프레임이 같은 이름으로 존재할 수 있는 폴더들(원본 + 파생 산출물)."""
    light_dir = Path(light_dir)
    cands = [light_dir,                                          # 원본 raw LIGHT
             light_dir / GOOD_DIR_NAME,                          # Good_fits/
             light_dir / _astro_utilities.reduced_dir,           # reduced/
             light_dir / _astro_utilities.reduced_nightsky_dir]  # reduced_nightsky/
    return [d for d in cands if d.exists()]


def share_wcs_by_name(light_dir, log_file=None, verbose=False, overwrite=False):
    """관측폴더 안에서 파일명이 같은 FITS 들끼리 WCS 를 공유한다.
    각 이름별로 이미 풀린 사본의 WCS 를 찾아, WCS 가 없는(overwrite=True 면 소스 외 전부)
    같은 이름 사본에 기록한다(원본 포함). 반환: 갱신된 파일 수."""
    by_name = {}
    for d in _wcs_share_dirs(light_dir):
        for f in glob(str(Path(d) / "*.fit*")):
            by_name.setdefault(Path(f).name, []).append(Path(f))
    n_upd = 0
    for _name, paths in by_name.items():
        cur = {p: _read_wcs_header(p) for p in paths}     # 사본별 WCS 1회씩만 읽기
        src_path = next((p for p in paths if cur[p] is not None), None)
        if src_path is None:
            continue                                       # 아직 아무도 안 풀림
        src = cur[src_path]
        for p in paths:
            if p == src_path:
                continue
            if overwrite or cur[p] is None:
                if _apply_wcs_header(p, src):
                    n_upd += 1
    if log_file and n_upd:
        _log(log_file, f"  같은 파일명 WCS 공유: {n_upd}개 사본에 솔빙정보 기록(원본 포함)",
                  verbose=verbose, log_type="SUCCESS")
    return n_upd


def solve_reduced(light_dir, dry_run=False, use_api=True, api_key=ASTROMETRY_API_KEY,
                  verbose=False, log_file=None, workers=1, skip_existing=False, force=False,
                  share_wcs=True):
    nsky_dir = Path(light_dir) / _astro_utilities.reduced_nightsky_dir
    reduced_dir = Path(light_dir) / _astro_utilities.reduced_dir
    # nightsky 보정본이 있으면 우선 사용
    if nsky_dir.exists() and glob(str(nsky_dir / "*.fit*")):
        src_dir = nsky_dir
    elif reduced_dir.exists():
        src_dir = reduced_dir
    else:
        if log_file:
            _log(log_file, "  reduced/ 없음 → 솔빙 생략", verbose=verbose, log_type="WARNING")
        return 0
    if log_file:
        _log(log_file, f"  솔빙 입력: {src_dir.name}/", verbose=verbose, log_type="INFO")
    files = sorted(glob(str(src_dir / "*.fit*")))

    # 폴더 단위 빠른 스킵: 지난 실행에서 전부 솔빙 성공 마커가 있으면 생략
    solve_marker = src_dir / ".solve_done"
    if skip_existing and not dry_run and solve_marker.exists():
        # 이미 솔빙된 폴더라도, 아직 WCS 없는 같은 이름 사본(원본 등)에는 백필해 준다.
        if share_wcs:
            share_wcs_by_name(light_dir, log_file=log_file, verbose=verbose)
        if log_file:
            _log(log_file, f"  솔빙 이미 완료(마커 존재) → 스킵", verbose=verbose, log_type="INFO")
        return len(files)
    if dry_run:
        if log_file:
            _log(log_file, f"  (dry-run) 솔빙 예정 {len(files)}장", verbose=verbose, log_type="INFO")
        return len(files)

    # 솔빙 전: 이미 풀린 같은 이름 사본(원본/reduced 등)이 있으면 WCS 를 복사해 와
    # 해당 프레임의 재솔빙을 생략시킨다(다음 checkPSolve 에서 'already' 처리).
    if share_wcs and not force:
        n_seed = share_wcs_by_name(light_dir, log_file=None, verbose=False)
        if n_seed and log_file:
            _log(log_file, f"  기존 솔빙정보 재사용: {n_seed}개 사본에 WCS 복사(재솔빙 생략)",
                      verbose=verbose, log_type="INFO")

    items = [(f, use_api, api_key, force) for f in files]
    if workers and workers > 1 and len(items) > 1:
        with _mp_pool(workers) as pool:
            hows = pool.map(_solve_one, items)
    else:
        hows = [_solve_one(it) for it in items]

    stat = {"already": 0, "astap": 0, "solve-field": 0, "astrometry.net": 0, "failed": 0}
    solved_files, unsolved_files = [], []   # (name, method) / name
    for f, how in zip(files, hows):
        stat[how] = stat.get(how, 0) + 1
        name = Path(f).name
        if how == "failed":
            unsolved_files.append(name)
        else:
            solved_files.append((name, how))
    n_ok = len(files) - stat["failed"]
    # 솔빙 후: 새로 얻은 WCS 를 같은 이름의 모든 사본(원본 포함)에 전파.
    if share_wcs:
        share_wcs_by_name(light_dir, log_file=log_file, verbose=verbose, overwrite=force)
    # 전부 성공했으면 완료 마커 기록(다음 실행에서 --skip-existing 시 폴더 스킵)
    if stat["failed"] == 0 and files:
        try:
            (src_dir / ".solve_done").write_text(f"{n_ok}/{len(files)} solved\n")
        except OSError:
            pass

    # 파일별 솔빙 결과 CSV → 관측폴더 logs/solve_stats.csv
    _write_frame_stats(light_dir, "solve_stats.csv",
                       ["file", "method", "solved"],
                       [dict(file=Path(f).name, method=how, solved=(how != "failed"))
                        for f, how in zip(files, hows)],
                       log_file, verbose)

    if log_file:
        _log(log_file,
                  f"  솔빙 {n_ok}/{len(files)} 성공 "
                  f"(이미됨 {stat['already']}, ASTAP {stat['astap']}, "
                  f"solve-field {stat['solve-field']}, API {stat['astrometry.net']}, 실패 {stat['failed']}) "
                  f"(workers={workers})",
                  verbose=verbose, log_type="SUCCESS")
        # 솔빙 성공/실패 파일 목록도 로그에 남긴다.
        # (성공 목록은 개수가 많을 수 있어 콘솔 범람 방지를 위해 로그 파일에만 기록)
        if solved_files:
            _log(log_file, f"  ── 솔빙 성공 파일 {len(solved_files)}개 ──",
                      verbose=False, log_type="INFO")
            for name, how in solved_files:
                _log(log_file, f"    ✓ {name} ({how})", verbose=False, log_type="INFO")
        if unsolved_files:
            _log(log_file, f"  ── 솔빙 실패 파일 {len(unsolved_files)}개 ──",
                      verbose=verbose, log_type="WARNING")
            for name in unsolved_files:
                _log(log_file, f"    ✗ {name}", verbose=verbose, log_type="WARNING")
    return n_ok


#%%
#########################################
# main
#########################################
def parse_args(argv=None):
    p = argparse.ArgumentParser(description="C3-EXO 전처리+플레이트솔빙 파이프라인")
    p.add_argument("--target", action="append", default=None,
                   help="특정 대상만 처리 (예: --target HAT-P-12b). 여러 번 지정 가능"
                        "(--target A --target B ...). 미지정 시 전체")
    p.add_argument("--steps", default="qc,reduce,nsflat,solve",
                   help="수행 단계 (qc,reduce,nsflat,solve). 마스터는 A3 원본을 직접 읽어 생성(복사 안 함). "
                        "copy 를 추가하면 cal 을 광폴더로 복사(선택). qc=품질검사(불량 Bad_fits 이동), "
                        "nsflat=자체 하늘평탄화(먼지/비네팅 제거 → reduced_nightsky/)")
    p.add_argument("--qc-fwhm", type=float, default=6.0,
                   help="qc: 별 검출 FWHM(px). 광각/장초점에 맞게 조정(예: GSON300~6, 장초점~3)")
    p.add_argument("--qc-min-stars", type=int, default=5, help="qc: 이 미만이면 '별 미검출' 불량")
    p.add_argument("--qc-cloud-stars", type=int, default=8, help="qc: 이 미만이면 '구름' 의심 불량")
    p.add_argument("--qc-ellip", type=float, default=0.40, help="qc: 중앙 타원율 임계('별 흐름')")
    p.add_argument("--qc-snr", type=float, default=5.0, help="qc: 밝은 별 median SNR 하한")
    p.add_argument("--nsf-box", type=int, default=64,
                   help="nsflat: 저주파 조명 추정 박스 크기(px). 클수록 넓은 패턴만(비네팅), 작을수록 도넛까지")
    p.add_argument("--nsf-minframes", type=int, default=10,
                   help="nsflat: 필터별 최소 프레임 수(미만이면 하늘평탄 생략, 원본을 그대로 복사)")
    p.add_argument("--nsf-maxframes", type=int, default=100,
                   help="nsflat: 하늘평탄 결합에 사용할 최대 프레임 수(밤 전체에서 고르게 표본추출)")
    p.add_argument("--mem-limit-gb", type=float, default=None,
                   help="ccdproc combine 메모리 한도[GB]. 작으면 청크가 잘게 쪼개져 SMB 원자료를 "
                        f"수십 번 재읽기한다(느림). 기본은 가용 RAM 의 절반, 최대 24GB "
                        f"(현재 {MEM_LIMIT/1024**3:.1f}GB)")
    p.add_argument("--cal-max-days", type=int, default=0,
                   help="cal 최대 허용 시간거리[일] 공통값. 관측일에서 이보다 먼 cal 은 "
                        "사용 안 함(부분보정/무보정 통과 + nightsky self-flat 로 강등). 0=무제한(기본). "
                        "종류별로 따로 주려면 아래 --cal-max-days-bias/dark/flat 사용")
    p.add_argument("--cal-max-days-bias", type=int, default=None,
                   help="BIAS 전용 허용 일수(미지정이면 --cal-max-days). 실측상 bias 는 "
                        "멀어도 측광에 사실상 무해하므로 크게 잡거나 0(무제한) 권장")
    p.add_argument("--cal-max-days-dark", type=int, default=None,
                   help="DARK 전용 허용 일수(미지정이면 --cal-max-days). bias 와 동일한 이유로 "
                        "느슨하게 잡아도 된다")
    p.add_argument("--cal-max-days-flat", type=int, default=None,
                   help="FLAT 전용 허용 일수(미지정이면 --cal-max-days). 먼지/비네팅이 바뀌므로 "
                        "거리에 민감 → 90~180일 권장(1년 된 플랫은 오히려 해로움)")
    p.add_argument("--dry-run", default="false", help="실제 복사/생성/솔빙 없이 동작만 확인")
    p.add_argument("--verbose", default="true", help="상세 출력")
    p.add_argument("--basedir", default=None, help="데이터 루트 직접 지정")
    p.add_argument("--project", default=PROJECT,
                   help=f"처리할 프로젝트 폴더명(BASEDIR 하위, 기본 {PROJECT}). "
                        "예: --project C1-Variable")
    p.add_argument("--workers", type=int, default=_default_workers(),
                   help=f"병렬 워커 수 (qc/reduce/solve, 기본 {_default_workers()} = CPU-1). 1이면 순차")
    p.add_argument("--force", default="false",
                   help="이미 완료된 것도 무시하고 다시 수행(개별 프레임 재전처리·재솔빙 포함)")
    p.add_argument("--skip-existing", default="true",
                   help="이미 처리된(출력 존재) 폴더/프레임은 스킵(기본 true). --force true 면 무시하고 재수행")
    p.add_argument("--no-api", default="false", help="솔빙 시 astrometry.net 온라인 API 미사용")
    p.add_argument("--api-key", default=ASTROMETRY_API_KEY, help="astrometry.net API 키")
    p.add_argument("--share-wcs", default="true",
                   help="솔빙 결과를 같은 파일명 사본(원본 LIGHT 포함)에 공유·전파하고, 이미 풀린 사본이 "
                        "있으면 재솔빙 대신 WCS 를 복사(기본 true). false 면 솔빙 대상만 갱신")
    return p.parse_args(argv)


def main(argv=None):
    global MEM_LIMIT
    args = parse_args(argv)
    if args.mem_limit_gb:
        MEM_LIMIT = float(args.mem_limit_gb) * 1024 ** 3
    dry_run = _str2bool(args.dry_run)
    verbose = _str2bool(args.verbose)
    force = _str2bool(args.force)
    # --skip-existing: 출력이 이미 있으면 스킵(재실행 빠르게). --force 면 무시하고 재수행.
    skip_existing = _str2bool(args.skip_existing) and not force
    use_api = not _str2bool(args.no_api)
    api_key = args.api_key
    workers = max(1, int(args.workers))
    steps = [s.strip() for s in args.steps.split(",") if s.strip()]
    qc_kwargs = dict(fwhm_init=args.qc_fwhm, min_stars=args.qc_min_stars,
                     cloud_min_stars=args.qc_cloud_stars,
                     ellip_thresh=args.qc_ellip, snr_min=args.qc_snr)

    log_dir = "logs/"
    os.makedirs(log_dir, exist_ok=True)
    stem = os.path.basename(__file__)[:-3]
    log_file = f"{log_dir}{stem}.log"
    err_log_file = f"{log_dir}{stem}_err.log"
    print(f"log_file: {log_file}")

    BASEDIR = get_basedir(args.basedir)
    PROJ = BASEDIR / args.project
    if args.target:
        # --target 는 여러 번 지정 가능(action="append") → 대상 폴더 목록으로 확장.
        target_dirs = [PROJ / t for t in args.target]
    else:
        target_dirs = [Path(d) for d in get_doing_dirs(PROJ, recursive=False)]

    # 각 대상 폴더 아래의 '*_LIGHT_*' 관측 폴더 수집
    light_folders = []
    for td in target_dirs:
        if not td.exists():
            continue
        for d in get_doing_dirs(td, recursive=False):
            if "_LIGHT_" in Path(d).name:
                light_folders.append(Path(d))
    light_folders = sorted(light_folders)

    # 로그에 실제 프로젝트명을 남긴다(예전에는 'C3-EXO' 가 하드코딩돼 C1/C2 실행도 C3 로 찍혔다).
    write_section_log(log_file, f"{args.project} 파이프라인 시작 (단계={steps}, dry_run={dry_run})",
                      verbose=verbose)
    _log(log_file, f"BASEDIR={BASEDIR} / 대상 관측폴더 {len(light_folders)}개 / workers={workers}",
              verbose=verbose, log_type="INFO")
    _log(log_file,
         f"cal 허용일수: bias={args.cal_max_days_bias if args.cal_max_days_bias is not None else args.cal_max_days or '무제한'}"
         f" / dark={args.cal_max_days_dark if args.cal_max_days_dark is not None else args.cal_max_days or '무제한'}"
         f" / flat={args.cal_max_days_flat if args.cal_max_days_flat is not None else args.cal_max_days or '무제한'}"
         f" (force={force}) / combine 메모리 한도 {MEM_LIMIT/1024**3:.1f}GB",
         verbose=verbose, log_type="INFO")
    if dry_run:
        print(">>> DRY-RUN 모드")

    for idx, light_dir in enumerate(light_folders, 1):
        info = parse_light_folder(light_dir.name)
        folder_log, folder_err_log = _folder_log_paths(light_dir, stem)
        log_files = [log_file, folder_log]
        err_log_files = [err_log_file, folder_err_log]
        _log(log_files, f"[{idx}/{len(light_folders)}] {light_dir.name}", verbose=verbose, log_type="INFO")
        if info is None:
            _log(log_files, "  폴더명 파싱 실패 → 건너뜀", verbose=verbose, log_type="WARNING")
            continue
        try:
            if "copy" in steps:
                copy_calibration(light_dir, info, BASEDIR, dry_run=dry_run, verbose=verbose, log_file=log_files)
            if "qc" in steps:
                quality_check(light_dir, dry_run=dry_run, verbose=verbose,
                              log_file=log_files, qc_kwargs=qc_kwargs, workers=workers,
                              skip_existing=skip_existing)
            if "reduce" in steps:
                build_masters(light_dir, info, BASEDIR, dry_run=dry_run, force=force,
                              verbose=verbose, log_file=log_files,
                              cal_max_days=args.cal_max_days,
                              cal_max_days_bias=args.cal_max_days_bias,
                              cal_max_days_dark=args.cal_max_days_dark,
                              cal_max_days_flat=args.cal_max_days_flat)
                reduce_lights(light_dir, dry_run=dry_run, force=force, verbose=verbose, log_file=log_files,
                              workers=workers, skip_existing=skip_existing)
            if "nsflat" in steps:
                nightsky_flat(light_dir, dry_run=dry_run, force=force, verbose=verbose,
                              log_file=log_files, workers=workers,
                              box=args.nsf_box, minframes=args.nsf_minframes, maxframes=args.nsf_maxframes,
                              skip_existing=skip_existing)
            if "solve" in steps:
                solve_reduced(light_dir, dry_run=dry_run, use_api=use_api, api_key=api_key,
                              verbose=verbose, log_file=log_files, workers=workers,
                              skip_existing=skip_existing, force=force,
                              share_wcs=_str2bool(args.share_wcs))
        except Exception as err:
            _log_error(err_log_files, err, verbose=verbose)
            _log(log_files, f"  ✗ 처리 중 오류: {light_dir.name}", verbose=verbose, log_type="ERROR")

    write_section_log(log_file, f"{args.project} 파이프라인 완료", verbose=verbose)


if __name__ == "__main__":
    main()
