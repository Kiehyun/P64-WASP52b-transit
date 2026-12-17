"""
config.py — where the raw FITS archive is, and how to list its folders
            원시 FITS 자료(데이터 루트)의 위치와 하위 폴더 목록

English
-------
The raw frames are not in this repository. Scripts that read them
(02_01, 02_02, 02_03) ask `get_basedir()` for the "data root", the folder that
holds the observation folders (<data root>/C3-EXO/<planet>/<target>_LIGHT_-_<date>_-_<telescope>_<camera>_-_<N>bin/,
with the raw LIGHT frames and the master_files/, reduced/, Phot_PS1/, logs/, Transit_EXOTIC/
sub-folders the pipeline creates).

Tell the scripts where it is, in this order of priority:
  1. the command-line option `--basedir <folder>` of the script, or
  2. the environment variable ASTRO_DATA_DIR
       Linux/macOS:  export ASTRO_DATA_DIR=/path/to/archive
       Windows:      set ASTRO_DATA_DIR=D:\\archive      (PowerShell: $env:ASTRO_DATA_DIR="D:\\archive")
If neither is given, get_basedir() stops with a message saying so.

Folders of this repository itself (results/, figures/, output/) are in paths.py.

한국어
------
원시 영상은 저장소에 없다. 원시 영상을 읽는 스크립트(02_01~02_03)는 get_basedir() 로
"데이터 루트"(관측 폴더 <데이터 루트>/C3-EXO/<행성>/<대상>_LIGHT_-_<날짜>_-_... 가 있는 곳)를 얻는다.
위치는 다음 순서로 정한다: (1) 스크립트의 --basedir 인자, (2) 환경변수 ASTRO_DATA_DIR.
둘 다 없으면 안내 문구를 내고 멈춘다. 저장소 안 폴더(results/, figures/, output/)는 paths.py 에 있다.

Example / 사용 예
    from config import get_basedir, get_doing_dirs
    BASEDIR = get_basedir(args.basedir)
    obs_dirs = get_doing_dirs(BASEDIR / "C3-EXO", filters=["_LIGHT_"])
"""
import os
from pathlib import Path

import _Python_utilities


def get_basedir(cli_basedir=None):
    """Return the data root (folder of the raw FITS archive).
    데이터 루트(원시 FITS 자료 폴더)를 돌려준다.

    Priority / 우선순위: `cli_basedir` (the script's --basedir) > environment variable ASTRO_DATA_DIR.

    Parameters
    ----------
    cli_basedir : str or Path or None   value of --basedir, if given / --basedir 값

    Returns
    -------
    pathlib.Path

    Raises
    ------
    SystemExit  if neither is set / 둘 다 없을 때
    """
    if cli_basedir:
        return Path(cli_basedir)
    env = os.environ.get("ASTRO_DATA_DIR")
    if env:
        return Path(env)
    raise SystemExit(
        "Data root is not set. Give --basedir <folder> or set the environment variable "
        "ASTRO_DATA_DIR to the folder that holds your observation folders.\n"
        "데이터 루트가 지정되지 않았습니다. --basedir <폴더> 를 주거나 환경변수 ASTRO_DATA_DIR 에 "
        "관측 폴더들이 있는 폴더를 넣으세요."
    )


def get_doing_dirs(base, recursive=True, filters=None, rm_filters=None, sort=True):
    """List (and filter) the sub-folders of `base`.
    base 아래 하위 폴더 목록을 모으고 거른다.

    Parameters
    ----------
    base : path-like   folder to start from / 탐색 시작 폴더
    recursive : bool   True: all levels below; False: one level only
                       True 면 모든 하위 폴더, False 면 바로 아래 1단계만
    filters : list[str] or None     keep a folder only if its path contains one of these
                                    이 문자열 가운데 하나라도 경로에 있으면 남김
    rm_filters : list[str] or None  drop a folder if its path contains one of these
                                    이 문자열 가운데 하나라도 경로에 있으면 뺌
    sort : bool        sort the result / 정렬 여부

    Returns
    -------
    list[str]  folder paths, each ending in "/" / 끝에 "/" 가 붙은 폴더 경로 목록
    """
    base = str(base)
    walk = (_Python_utilities.getFullnameListOfallsubDirs if recursive
            else _Python_utilities.getFullnameListOfsubDirs)
    dirs = walk(base)
    if filters:
        dirs = [d for d in dirs if any(f in str(d) for f in filters)]
    if rm_filters:
        dirs = [d for d in dirs if not any(f in str(d) for f in rm_filters)]
    return sorted(dirs) if sort else dirs
