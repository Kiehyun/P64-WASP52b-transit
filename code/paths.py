"""
paths.py — where things are in this repository / 저장소 안 경로를 한 곳에서 정한다

English
-------
The scripts in code/paper/ import their folders from here, so they run from any
working directory and nobody has to edit paths inside them.

    REPO_ROOT     the repository root (the folder that holds README.md)
    CODE_DIR      code/                 Python pipeline and shared modules
    RESULTS_DIR   results/              processed results behind the paper (read only)
    FIGURES_DIR   figures/              figures of the paper as published
    OUTPUT_DIR    output/               anything a re-run produces (output/rev1_analysis/,
                                        output/figures/); not tracked by git

The raw and calibrated FITS frames are NOT in the repository. Their location (the
"data root") is given by `--basedir` or the environment variable ASTRO_DATA_DIR;
see `config.get_basedir()`.

한국어
------
code/paper/ 의 스크립트는 폴더 위치를 이 파일에서 가져온다. 그래서 어느 폴더에서
실행해도 되고, 스크립트 안의 경로를 고칠 필요가 없다.

    RESULTS_DIR  results/  논문의 표·그림을 만든 처리 결과(읽기 전용)
    FIGURES_DIR  figures/  논문에 실린 그림
    OUTPUT_DIR   output/   재실행 산출물(output/rev1_analysis/, output/figures/). git 에 넣지 않는다.

원시·보정 FITS 영상은 저장소에 없다. 그 위치(데이터 루트)는 `--basedir` 인자나
환경변수 ASTRO_DATA_DIR 로 알려 준다(`config.get_basedir()`).
"""
import sys
from pathlib import Path

# Korean output on a Windows console (cp949) / 윈도 콘솔에서도 한글 출력이 깨지지 않게
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass

CODE_DIR = Path(__file__).resolve().parent
REPO_ROOT = CODE_DIR.parent
RESULTS_DIR = REPO_ROOT / "results"
FIGURES_DIR = REPO_ROOT / "figures"
OUTPUT_DIR = REPO_ROOT / "output"


def output_dir(*parts: str) -> Path:
    """Return OUTPUT_DIR/<parts...>, creating it if needed. / output/<parts...> 를 만들어 돌려준다."""
    p = OUTPUT_DIR.joinpath(*parts)
    p.mkdir(parents=True, exist_ok=True)
    return p
