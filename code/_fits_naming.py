# =============================================================================
# _fits_naming.py — FITS file-name convention and header-name normalization (shared module)
#                   FITS 파일 이름 규칙·헤더 이름 정규화(공용 모듈)
#   Used by 02_01 (camera model of a tagged camera: model_of).
#   Reads code/instruments.toml. Copied unchanged from the observatory code.
#   02_01 이 쓴다(카메라 개체 태그 → 모델, model_of). instruments.toml 을 읽는다. 원본 그대로.
# =============================================================================
"""
_fits_naming.py — A3 원본 저장소의 표준 파일명/폴더명 규칙 (2026-10-02 개정)

규칙 (칸 수·순서는 예전과 같고, 칸 안의 값만 보강했다):

    OBJECT_IMAGETYP_FILTER_DATETIME_EXPsec_OPTIC_CAMERA_TEMPc_BINbin.fit
    예) WASP-52b_LIGHT_V_2024-09-12-13-05-41-230_120sec_GSON300_STF-8300M-SN1709_-20c_1bin.fit

    DATETIME : DATE-OBS(UT). 소수 초가 있으면 밀리초 3자리를 붙인다(YYYY-MM-DD-HH-MM-SS-mmm),
               없으면 예전처럼 초까지(YYYY-MM-DD-HH-MM-SS). 앞 19자는 언제나 초 단위 시각이다.
               이름이 겹치면 '-d2', '-d3' … 을 이 칸 끝에 붙인다.
    EXP      : 정수면 '120sec', 소수면 '.' 대신 'p' (0.5초 → '0p5sec', 소수 셋째 자리까지).
    CAMERA   : 카메라 개체 태그(instruments.toml [cameras]에 시리얼이 등록된 경우, 예 'STF-8300M-SN1709'),
               아니면 모델명(CCDNAME). 헤더에는 CCDNAME(모델)을 그대로 두고 CAMUNIT/CAMSN 을 따로 기록한다.

모든 칸에서 공백은 지우고 '_' 는 '-' 로 바꾸며, 빈 값·None·nan 은 '-' 로 쓴다.
BIAS/DARK/FLAT 의 OBJECT 칸은 '-' 로 고정한다(같은 프레임이 다른 OBJECT 로 두 번 들어오는 것 방지).

옛 이름(초 단위 시각, 정수 노출, 모델명 카메라)도 parse_standard_filename 으로 그대로 읽힌다.
"""
import hashlib
import os
import re
import shutil
import tomllib
from datetime import datetime, timedelta
from pathlib import Path

_INSTRUMENTS_PATH = Path(__file__).with_name("instruments.toml")
with open(_INSTRUMENTS_PATH, "rb") as _f:
    _INSTRUMENTS = tomllib.load(_f)

FNAME_KEYS = list(_INSTRUMENTS.get("filename", {}).get("keys", []))
CAMERAS = {str(k): dict(v) for k, v in _INSTRUMENTS.get("cameras", {}).items()}
CAMERA_HISTORY = list(_INSTRUMENTS.get("camera_history", []))
_ALIASES = _INSTRUMENTS.get("aliases", {})
OBJECT_ALIASES = dict(_ALIASES.get("object", {}))
OPTIC_ALIASES = dict(_ALIASES.get("optic", {}))
CCD_ALIASES = dict(_ALIASES.get("ccd", {}))
FILTER_INVALID = set(_INSTRUMENTS.get("filters", {}).get("invalid", []))

CAL_TYPES = ("BIAS", "DARK", "FLAT")
_EMPTY = {"", "none", "nan", "null", "n/a"}


#%%
#########################################
# 칸 값 정리
#########################################
def clean_token(value):
    """파일명 한 칸에 들어갈 문자열: 공백 제거, '_'→'-', 빈 값→'-'."""
    if value is None:
        return "-"
    s = str(value).strip()
    if s.lower() in _EMPTY:
        return "-"
    s = re.sub(r"\s+", "", s).replace("_", "-").replace("/", "-").replace("\\", "-")
    return s or "-"


def normalize_object(value):
    s = clean_token(value)
    return OBJECT_ALIASES.get(s, s)


def normalize_optic(value):
    s = clean_token(value)
    return OPTIC_ALIASES.get(s, s)


def normalize_ccd(value):
    """CCDNAME(모델명) 정규화. 공백이 섞인 드라이버 이름 등은 [aliases.ccd]로 모델명에 맞춘다."""
    raw = "-" if value is None else str(value).strip()
    if raw in CCD_ALIASES:
        return CCD_ALIASES[raw]
    s = clean_token(raw)
    return CCD_ALIASES.get(s, s)


def normalize_filter(value):
    s = clean_token(value).upper()
    if s in FILTER_INVALID:
        return "-"
    return s


#%%
#########################################
# 카메라 개체(시리얼) 판별
#########################################
_SERIAL_KEYS = ("CAMSN", "SERIALNO", "SERIAL", "CAMERASN")
_SERIAL_RE = re.compile(r"[0-9A-Z]{6,12}")
_INSTRUME_SN_RE = re.compile(r"S/?N\s*[:#]?\s*([0-9A-Z]{5,})", re.I)


def _get(hdr, key):
    try:
        v = hdr.get(key)
    except AttributeError:
        v = hdr[key] if key in hdr else None
    if v is None:
        return None
    s = str(v).strip()
    return None if s.lower() in _EMPTY or s == "-" else s


def camera_serial(hdr):
    """헤더(또는 summary 행)에서 카메라 시리얼을 찾는다. 못 찾으면 None.

    - CAMSN/SERIALNO/SERIAL/CAMERASN 키
    - CAMERAID 가 영숫자 6~12자일 때만 (SBIG 'CAMERAID=83F011709' 등).
      'ZWO ASI6200MM Pro #1'(연결 순서), 'ASCOM.…', 'RisingCam_…'(USB 경로)은 시리얼이 아니다.
    - INSTRUME 안의 'S/N 00602553' (QSI)
    SWSERIAL 은 MaxIm DL 라이선스 키라서 쓰지 않는다.
    """
    for key in _SERIAL_KEYS:
        v = _get(hdr, key)
        if v and _SERIAL_RE.fullmatch(v):
            return v
    v = _get(hdr, "CAMERAID")
    if v and _SERIAL_RE.fullmatch(v):
        return v
    v = _get(hdr, "INSTRUME")
    if v:
        m = _INSTRUME_SN_RE.search(v)
        if m:
            return m.group(1)
    return None


def camera_unit(model, serial=None, date_obs=None, optic=None):
    """카메라 개체 태그와 판정 근거를 돌려준다: (tag, source).

    source: 'serial'(등록된 시리얼) / 'history'(장비 이력 기간·광학계) /
            'serial-unregistered'(시리얼은 있으나 미등록 → 모델명) / 'model'(근거 없음 → 모델명)
    """
    model = normalize_ccd(model)
    if serial and serial in CAMERAS:
        return CAMERAS[serial].get("tag", model), "serial"
    d = str(date_obs or "")[:10]
    for h in CAMERA_HISTORY:
        if normalize_ccd(h.get("model")) != model:
            continue
        if d and h.get("start") and d < str(h["start"]):
            continue
        if d and h.get("end") and d > str(h["end"]):
            continue
        if h.get("optic") and optic and normalize_optic(optic) != normalize_optic(h["optic"]):
            continue
        return h["tag"], "history"
    return model, ("serial-unregistered" if serial else "model")


def model_of(camera):
    """개체 태그('STF-8300M-SN1709') → 모델명('STF-8300M'). 태그가 아니면 그대로."""
    for c in list(CAMERAS.values()) + CAMERA_HISTORY:
        if c.get("tag") == camera:
            return c.get("model", camera)
    return camera


#%%
#########################################
# 칸 서식
#########################################
def format_datetime(date_obs):
    """'2024-04-30T10:11:43.2301' → '2024-04-30-10-11-43-230' (소수 초 없으면 초까지)."""
    s = str(date_obs).strip()
    m = re.match(r"^(\d{4}-\d{2}-\d{2})[T ](\d{2}):(\d{2}):(\d{2})(?:\.(\d+))?", s)
    if not m:
        raise ValueError(f"DATE-OBS 형식을 해석할 수 없음: {date_obs!r}")
    out = f"{m.group(1)}-{m.group(2)}-{m.group(3)}-{m.group(4)}"
    if m.group(5):
        out += "-" + (m.group(5) + "000")[:3]
    return out


def format_exposure(exposure):
    """120 → '120', 0.5 → '0p5', 2.25 → '2p25', 3.2e-05 → '0' (소수 셋째 자리까지)."""
    try:
        e = float(exposure)
    except (TypeError, ValueError):
        return clean_token(exposure)
    s = f"{e:.3f}".rstrip("0").rstrip(".")
    return s.replace(".", "p") if s not in ("", "-0") else "0"


def format_temp(temp):
    try:
        return str(int(float(temp)))
    except (TypeError, ValueError):
        return clean_token(temp)


#%%
#########################################
# 파일명 만들기 / 읽기
#########################################
def make_standard_filename(row, suffix=".fit"):
    """헤더(또는 make_summary 행)로 표준 파일명을 만든다.

    CAMERA 칸은 CAMUNIT 이 있으면 그것을, 없으면 시리얼·이력으로 판정하고, 그래도 없으면 CCDNAME.
    """
    imgtype = clean_token(_get(row, "IMAGETYP")).upper()
    model = normalize_ccd(_get(row, "CCDNAME"))
    unit = _get(row, "CAMUNIT")
    if not unit or unit == model or unit == "-":
        unit, _ = camera_unit(model, camera_serial(row), _get(row, "DATE-OBS"), _get(row, "OPTIC"))

    tokens = {
        "OBJECT": "-" if imgtype in CAL_TYPES else normalize_object(_get(row, "OBJECT")),
        "IMAGETYP": imgtype,
        "FILTER": normalize_filter(_get(row, "FILTER")),
        "DATE-OBS": format_datetime(_get(row, "DATE-OBS")),
        "EXPOSURE": format_exposure(_get(row, "EXPOSURE") or _get(row, "EXPTIME")) + "sec",
        "OPTIC": normalize_optic(_get(row, "OPTIC")),
        "CCDNAME": clean_token(unit),
        "CCD-TEMP": format_temp(_get(row, "CCD-TEMP")) + "c",
        "XBINNING": format_temp(_get(row, "XBINNING")) + "bin",
    }
    return "_".join(tokens[k] for k in FNAME_KEYS) + suffix


_EXP_RE = re.compile(r"^(\d+(?:p\d+)?)sec$")


def parse_exposure_token(token):
    """'120sec' → 120, '0p5sec' → 0.5. 아니면 None. (정수면 int 로 돌려준다)"""
    m = _EXP_RE.match(str(token))
    if not m:
        return None
    v = float(m.group(1).replace("p", "."))
    return int(v) if v.is_integer() else v


def parse_standard_filename(name):
    """표준 파일명 → dict. 옛 이름도 읽는다. 규칙에 안 맞으면 None."""
    stem = Path(name).name
    stem = stem.rsplit(".", 1)[0] if "." in stem else stem
    el = stem.split("_")
    if len(el) != 9:
        return None
    return dict(object=el[0], imagetype=el[1], filter=el[2], datetime=el[3],
                exposure=parse_exposure_token(el[4]), optic=el[5], camera=el[6],
                temp=el[7][:-1] if el[7].endswith("c") else el[7],
                binning=el[8][:-3] if el[8].endswith("bin") else el[8])


def get_new_foldername_from_filename(filename, verbose=False, timez=9, **kwarg):
    """표준 파일명으로부터 A3 안의 분류 폴더(상대경로)를 만든다.

    폴더 날짜는 현지 관측일(UT+timez, 정오 이전이면 전날). 맨 위 폴더는 '<CAMERA>_<bin>' 이다.
    """
    stem = Path(filename).name.rsplit(".", 1)[0]
    el = stem.split("_")
    if verbose:
        print("filename_el: ", el)
    ts = el[3][:19]
    if int(ts[17:19]) >= 60:
        ts = ts[:17] + "59"
    obs_local = datetime.strptime(ts, "%Y-%m-%d-%H-%M-%S") + timedelta(hours=timez)
    if obs_local.hour < 12:
        obs_local = obs_local - timedelta(days=1)
    day = obs_local.strftime("%Y-%m-%d")

    imgtype = el[1].upper()
    if imgtype in ("BIAS", "DARK"):
        return f"{el[6]}_{el[8]}/Cal/-_{el[1]}_-_{day[:7]}_-_-_{el[6]}_-_{el[8]}/"
    if imgtype == "FLAT":
        return f"{el[6]}_{el[8]}/Cal_{el[5]}/-_{el[1]}_-_{day[:7]}_-_{el[5]}_{el[6]}_-_{el[8]}/"
    return f"{el[6]}_{el[8]}/LIGHT_{el[5]}/{el[0]}_{el[1]}_-_{day}_-_{el[5]}_{el[6]}_-_{el[8]}/"


#%%
#########################################
# 충돌 처리 — 어떤 경우에도 기존 파일을 지우거나 덮어쓰지 않는다
#########################################
def with_dup_suffix(name, n):
    """DATETIME 칸 끝에 '-d<n>' 을 붙인 이름. 표준 이름이 아니면 확장자 앞에 붙인다."""
    p = Path(name)
    el = p.stem.split("_")
    if len(el) == 9:
        el[3] = re.sub(r"-d\d+$", "", el[3]) + f"-d{n}"
        return "_".join(el) + p.suffix
    return f"{p.stem}-d{n}{p.suffix}"


def unique_path(path):
    """path 가 이미 있으면 -d2, -d3 … 을 붙여 비어 있는 경로를 찾는다."""
    path = Path(path)
    if not path.exists():
        return path
    n = 2
    while True:
        cand = path.with_name(with_dup_suffix(path.name, n))
        if not cand.exists():
            return cand
        n += 1


def file_digest(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def _same_file(a, b):
    """a, b 가 같은 실제 파일인가(대소문자만 다른 경로 포함).

    NAS(cifs) 마운트는 대소문자만 다른 경로에 서로 다른 inode 를 돌려줘 samefile 로 알 수 없다.
    경로가 대소문자만 다르면, 폴더 목록에 b 의 이름이 '그대로' 있는지로 판단한다
    (대소문자 무시 FS: 목록엔 a 의 이름만 있음 → 같은 파일 / 구분 FS: b 가 따로 있음 → 다른 파일).
    """
    a, b = Path(a), Path(b)
    if str(a).lower() == str(b).lower():
        if str(a) == str(b):
            return True
        try:
            return b.name not in os.listdir(b.parent)
        except OSError:
            return False
    try:
        return os.path.samefile(a, b)
    except OSError:
        return False


def same_content(a, b):
    a, b = Path(a), Path(b)
    if a.stat().st_size != b.stat().st_size:
        return False
    return file_digest(a) == file_digest(b)


def place_file(src, dst, dup_dir, mode="move", overwrite=False, dry_run=False):
    """src 를 표준 경로 dst 에 넣는다. 결과 (action, final_path) 를 돌려준다.

    action:
      'placed'          dst 가 비어 있어 그대로 넣음
      'identical'       dst 에 내용이 같은 파일이 있음 → move 면 src 를 dup_dir 로(덮어쓰지 않음), copy 면 건너뜀
      'renamed'         dst 에 내용이 다른 파일이 있음 → 이름에 -dN 을 붙여 둘 다 보존
      'replaced'        overwrite=True: 기존 dst 를 dup_dir 로 옮겨 보존하고 src 를 dst 에 넣음
    """
    src, dst, dup_dir = Path(src), Path(dst), Path(dup_dir)
    op = shutil.move if mode == "move" else shutil.copy2

    # 대소문자를 구분하지 않는 파일 시스템(NAS/SMB, Windows)에서 이름의 대소문자만 바뀌는 경우:
    # dst.exists() 가 src 자신을 가리키므로 '같은 내용' 으로 오판하지 않도록 따로 처리한다(2026-10-02).
    if dst.exists() and _same_file(src, dst):
        if src.name == dst.name and src.parent == dst.parent:
            return "placed", dst
        if not dry_run:
            if mode == "move":
                tmp = src.with_name(src.name + ".renaming")
                shutil.move(str(src), str(tmp))
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(tmp), str(dst))
            else:
                return "identical", dst
        return "placed", dst

    if not dst.exists():
        if not dry_run:
            dst.parent.mkdir(parents=True, exist_ok=True)
            op(str(src), str(dst))
        return "placed", dst

    if same_content(src, dst):
        if mode == "copy":
            return "identical", dst
        target = unique_path(dup_dir / src.name)
        if not dry_run:
            dup_dir.mkdir(parents=True, exist_ok=True)
            shutil.move(str(src), str(target))
        return "identical", target

    if overwrite:
        backup = unique_path(dup_dir / dst.name)
        if not dry_run:
            dup_dir.mkdir(parents=True, exist_ok=True)
            shutil.move(str(dst), str(backup))
            op(str(src), str(dst))
        return "replaced", dst

    # 이미 -d2, -d3 … 으로 보존된 같은 내용이 있으면(재실행) 새로 만들지 않는다.
    n = 2
    while True:
        target = dst.with_name(with_dup_suffix(dst.name, n))
        if not target.exists():
            break
        if same_content(src, target):
            if mode == "move" and not dry_run:
                dup = unique_path(dup_dir / src.name)
                dup_dir.mkdir(parents=True, exist_ok=True)
                shutil.move(str(src), str(dup))
            return "identical", target
        n += 1
    if not dry_run:
        op(str(src), str(target))
    return "renamed", target
