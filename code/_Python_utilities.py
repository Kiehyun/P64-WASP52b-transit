# -*- coding: utf-8 -*-
"""
_Python_utilities.py — small general helpers (folder listing, log files)
                       일반 도우미: 하위 폴더 목록, 로그 파일 기록

English
-------
Used by
  * config.get_doing_dirs()                 -> getFullnameListOfallsubDirs, getFullnameListOfsubDirs
  * 02_01, 02_02, 02_03                     -> write_log, write_error_log, write_section_log

Nothing to configure. Log folders are created when needed; a log file larger
than 10 MB is copied to `<log>.backup_<time>` and started again.

한국어
------
쓰는 곳
  * config.get_doing_dirs()   → 하위 폴더 목록 함수 두 개
  * 02_01·02_02·02_03 → 로그 함수 세 개
설정할 것은 없다. 로그 폴더가 없으면 만들고, 로그 파일이 10 MB 를 넘으면
`<로그>.backup_<시각>` 으로 복사한 뒤 비우고 다시 쓴다.
"""
import os
import shutil
import traceback
from datetime import datetime


# =============================================================================
# Folder listing / 하위 폴더 목록
# =============================================================================
def getFullnameListOfallsubDirs(dirName):
    """Return every sub-folder below `dirName` (recursive), each ending in "/".

    dirName 아래 모든 하위 폴더(재귀)의 전체 경로 목록. 각 경로 끝에 "/" 가 붙는다.
    """
    allDirs = []
    for it in os.scandir(dirName):
        if it.is_dir():
            allDirs.append(it.path)
            # the recursive call returns paths that already end in "/" and gets one more
            # below — kept as in the original so that folder strings stay identical.
            # 재귀 결과에도 아래에서 "/" 가 한 번 더 붙는다(원래 동작과 같게 둠).
            allDirs.extend(getFullnameListOfallsubDirs(it))
    return [w + "/" for w in allDirs]


def getFullnameListOfsubDirs(dirName):
    """Return the folders directly below `dirName` (one level), each ending in "/".

    dirName 바로 아래(1단계) 폴더의 전체 경로 목록. 각 경로 끝에 "/" 가 붙는다.
    """
    return [it.path + "/" for it in os.scandir(dirName) if it.is_dir()]


# =============================================================================
# Log files / 로그 파일
# =============================================================================
_LOG_TIME_FMT = "%Y-%m-%d %H:%M:%S"


def _ensure_log_dir(logfile):
    """Create the folder of `logfile` if it does not exist.
    로그 파일이 들어갈 폴더가 없으면 만든다."""
    log_dir = os.path.dirname(logfile)
    if log_dir and not os.path.exists(log_dir):
        try:
            os.makedirs(log_dir, exist_ok=True)
        except Exception as e:
            print(f"로그 디렉토리 생성 실패 ({log_dir}): {e}")


def _check_log_size(logfile, max_size_mb=10):
    """If `logfile` is larger than `max_size_mb`, back it up and empty it.
    로그 파일이 max_size_mb 보다 크면 백업 사본을 만들고 원본을 비운다."""
    if not os.path.exists(logfile):
        return
    if os.path.getsize(logfile) > max_size_mb * 1024 * 1024:
        try:
            backup_file = f"{logfile}.backup_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            shutil.copy(logfile, backup_file)
            open(logfile, "w").close()
            print(f"로그 파일 로테이션: {backup_file}")
        except Exception as e:
            print(f"로그 파일 로테이션 실패: {e}")


def _append(logfile, text):
    """Append `text` to `logfile`; return False (and print why) on failure.
    로그 파일 끝에 text 를 덧붙인다. 실패하면 이유를 출력하고 False."""
    try:
        with open(logfile, "a", encoding="utf-8") as f:
            f.write(text)
        return True
    except Exception as e:
        print(f"❌ 로그 파일 쓰기 실패 ({logfile}): {e}")
        return False


def write_log(logfile, message, verbose=True, log_type="INFO"):
    """Write one time-stamped line to `logfile` (and print it if `verbose`).
    시각이 붙은 한 줄을 로그 파일에 쓴다(verbose 면 화면에도).

    Parameters
    ----------
    logfile : str   log file path / 로그 파일 경로
    message : str   text of the line / 기록할 내용
    verbose : bool  also print to the screen / 화면에도 출력
    log_type : str  "INFO", "WARNING", "ERROR" or "SUCCESS" (prefix of the line / 줄 머리표)

    Returns
    -------
    bool  True if written / 기록에 성공하면 True
    """
    _ensure_log_dir(logfile)
    _check_log_size(logfile)
    prefix = {"INFO": "[INFO]", "WARNING": "[⚠️ WARNING]",
              "ERROR": "[❌ ERROR]", "SUCCESS": "[✓ SUCCESS]"}.get(log_type, "[LOG]")
    line = f"{datetime.now().strftime(_LOG_TIME_FMT)} {prefix} {message}"
    if not _append(logfile, line + "\n"):
        return False
    if verbose:
        print(line)
    return True


def write_error_log(logfile, exception, verbose=True):
    """Write an exception with its traceback to `logfile`
    (call it inside an `except` block so that the traceback is available).
    예외의 종류·메시지·traceback 을 로그 파일에 쓴다(except 블록 안에서 부를 것).

    Returns
    -------
    bool  True if written / 기록에 성공하면 True
    """
    _ensure_log_dir(logfile)
    _check_log_size(logfile)
    error_log = f"""
{'='*80}
[{datetime.now().strftime(_LOG_TIME_FMT)}] ❌ ERROR 발생
{'='*80}
에러 타입: {type(exception).__name__}
에러 메시지: {exception}
{'─'*80}
Traceback:
{traceback.format_exc()}
{'='*80}
"""
    if not _append(logfile, error_log):
        return False
    if verbose:
        print(error_log)
    return True


def write_section_log(logfile, section_title, verbose=True):
    """Write a section heading (between two rows of "=") to `logfile`.
    구분선으로 둘러싼 절 제목을 로그 파일에 쓴다.

    Returns
    -------
    bool  True if written / 기록에 성공하면 True
    """
    _ensure_log_dir(logfile)
    _check_log_size(logfile)
    section_log = f"\n{'='*80}\n[{datetime.now().strftime(_LOG_TIME_FMT)}] ▶ {section_title}\n{'='*80}\n"
    if not _append(logfile, section_log):
        return False
    if verbose:
        print(section_log)
    return True
