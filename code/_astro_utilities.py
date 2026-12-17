"""
_astro_utilities.py — excerpt of the observatory's shared helper module for this repository
                      관측소 공용 모듈 _astro_utilities.py 의 이 저장소용 발췌

English
-------
The observatory's _astro_utilities.py is a large collection of helpers. The WASP-52b
pipeline (02_01, 02_02, 02_03) uses only the parts below, copied unchanged:
  * folder-name constants (reduced, reduced_nightsky, master_files, Bad_fits, ...)
  * CCDDIC / OPTICDIC (pixel size, gain, focal length, ...) read from instruments.toml
  * calPixScale            nominal pixel scale from focal length and pixel size
  * assess_fits_quality    per-frame quality check (star count, FWHM, elongation)
  * checkPSolve            does a frame carry a valid celestial WCS?
  * make_summary (+ helpers) table of FITS headers of a folder
  * NASAExoplanetArchive   orbital and stellar parameters from the NASA Exoplanet Archive (TAP, no key)
  * znorm / zimshow        quick-look display used by make_summary(show=True)
Database, asteroid, plotting and online plate-solving helpers of the original module were left out.

한국어
------
관측소 공용 모듈 가운데 02_01·02_02·02_03 이 쓰는 부분만 그대로 옮겼다(폴더 이름 상수, 장비 제원,
픽셀 스케일, 프레임 품질 검사, 플레이트 솔빙 확인, FITS 헤더 요약, NASA Exoplanet Archive 조회).
데이터베이스·소행성·온라인 솔빙 등 나머지 함수는 뺐다.
"""
import os
import re
import glob
import json
import time
import shutil
import warnings
import urllib.parse
from io import StringIO
from pathlib import Path, PosixPath, WindowsPath
from warnings import warn

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import requests
import astropy.constants as const
from astropy import units as u
from astropy.io import fits
from astropy.io.fits import VerifyError
from astropy.nddata import CCDData, Cutout2D
from astropy.stats import sigma_clipped_stats
from astropy.table import Table
from astropy.wcs import WCS
from astropy.visualization import ImageNormalize, LinearStretch, ZScaleInterval

try:  # optional dependency of make_summary (pip install astro-ndslice)
    from astro_ndslice import is_list_like, listify
except ImportError:  # minimal equivalents / 간단한 대체
    def is_list_like(obj):
        return isinstance(obj, (list, tuple, set, np.ndarray, pd.Series))

    def listify(*objs):
        out = []
        for o in objs:
            if o is None:
                continue
            out.extend(list(o) if is_list_like(o) else [o])
        return out

CCD_obs_raw_dir = "A3_CCD_obs_raw"
CCD_NEW_dir = "A1_CCD_new_files"
CCD_NEWUP_dir = "A2_CCD_newUpdated_files"
CCD_duplicate_dir = "A4_CCD_duplicate_files"

bad_fits_dir = "Bad_fits"
master_dir = "master_files"
master_dir_ys = "master_files_ys"
reduced_dir = "reduced"
reduced_dir2 = "reduced2"
reduced_nightsky_dir = "reduced_nightsky"
solved_dir = "solved"
solved_dir2 = "solved2"
DAOfinder_result_dir = "DAOfinder_result"
IRAFfinder_result_dir = "IRAFfinder_result"
APh_result_dir = "APh_result"
Asteroid_result_dir = "Asteroid_result"
Asteroid_diff_Phot_dir = "Asteroid_diff_Phot"
Inst_Mag_dir = "Inst_Mag_result"
Diff_Phot_dir = "Diff_Phot_result"
Exoplanet_diff_Phot_dir = "Exoplanet_diff_Phot"
Bad_fits_dir = "Bad_fits"

master_file_dir = 'master_file_Python/'
processing_dir = 'processing_Python/'
integration_dir = 'integration_Python/'
alignment_dir = 'alignment_Python/'

#######################################################
# OBS instruments information
#######################################################
# 관측지/카메라/광학계 제원은 코드가 아니라 별도 데이터 파일(instruments.toml)에
# 두고 여기서 읽어 들인다. 기존과 동일한 이름/구조(CCDDIC, OPTICDIC)로
# 노출하므로 _astro_utilities.CCDDIC 등을 쓰던 코드는 그대로 동작한다.
# 장비를 추가/수정할 때는 instruments.toml 만 고치면 되고 코드는 건드릴 필요가 없다.
import tomllib as _tomllib

_INSTRUMENTS_PATH = Path(__file__).with_name("instruments.toml")
try:
    with open(_INSTRUMENTS_PATH, "rb") as _f:
        _INSTRUMENTS = _tomllib.load(_f)
except FileNotFoundError as _e:
    raise FileNotFoundError(
        f"장비 제원 파일을 찾을 수 없습니다: {_INSTRUMENTS_PATH}\n"
        f"  instruments.toml 이 _astro_utilities.py 와 같은 폴더에 있어야 합니다."
    ) from _e

# 카메라 제원. RESOLUTION 은 기존 코드 호환을 위해 리스트→튜플로 되돌린다.
CCDDIC = {}
for _name, _spec in _INSTRUMENTS.get("ccd", {}).items():
    _spec = dict(_spec)
    if "RESOLUTION" in _spec:
        _spec["RESOLUTION"] = tuple(_spec["RESOLUTION"])
    CCDDIC[_name] = _spec

# 카메라 개체 태그(예: 'STF-8300M-SN1709', instruments.toml [cameras]/[[camera_history]])로
# 조회해도 모델 제원이 나오도록 같은 사양을 태그 이름으로도 등록한다.
for _cam in list(_INSTRUMENTS.get("cameras", {}).values()) + list(_INSTRUMENTS.get("camera_history", [])):
    if _cam.get("model") in CCDDIC and _cam.get("tag"):
        CCDDIC.setdefault(_cam["tag"], CCDDIC[_cam["model"]])

# 광학계 제원 (APATURE[mm], FOCALLEN[mm])
OPTICDIC = {_name: dict(_spec)
            for _name, _spec in _INSTRUMENTS.get("optic", {}).items()}

# 파일명 생성용 헤더 키 순서 (장비 제원은 아니지만 instruments.toml 에서 함께 관리)
fnameKEYs = list(_INSTRUMENTS.get("filename", {}).get("keys", []))


ASTROPY_CCD_TYPES = (CCDData, fits.PrimaryHDU, fits.ImageHDU)  # fits.CompImageHDU ?


def _parse_extension(*args, ext=None, extname=None, extver=None):
    """
    Open the input file, return the `HDUList` and the extension.

    This supports several different styles of extension selection.  See the
    :func:`getdata()` documentation for the different possibilities.

    Direct copy from astropy, but removing "opening HDUList" part
    https://github.com/astropy/astropy/blob/master/astropy/io/fits/convenience.py#L988

    This is essential for fits_ccddata_reader, because it only has `hdu`, not
    all three of ext, extname, and extver.

    Notes
    -----
    extension parser itself is not a time-consuming process:

    %timeit yfu._parse_extension()
    # 1.52 µs +- 69.3 ns per loop (mean +- std. dev. of 7 runs, 1000000 loops each)
    """

    err_msg = "Redundant/conflicting extension arguments(s): {}".format(
        {"args": args, "ext": ext, "extname": extname, "extver": extver}
    )

    # This code would be much simpler if just one way of specifying an
    # extension were picked.  But now we need to support all possible ways for
    # the time being.
    if len(args) == 1:
        # Must be either an extension number, an extension name, or an
        # (extname, extver) tuple
        if (isinstance(args[0], (int, np.integer))
                or (isinstance(ext, tuple) and len(ext) == 2)):
            if ext is not None or extname is not None or extver is not None:
                raise TypeError(err_msg)
            ext = args[0]
        elif isinstance(args[0], str):
            # The first arg is an extension name; it could still be valid to
            # provide an extver kwarg
            if ext is not None or extname is not None:
                raise TypeError(err_msg)
            extname = args[0]
        else:
            # Take whatever we have as the ext argument; we'll validate it below
            ext = args[0]
    elif len(args) == 2:
        # Must be an extname and extver
        if ext is not None or extname is not None or extver is not None:
            raise TypeError(err_msg)
        extname = args[0]
        extver = args[1]
    elif len(args) > 2:
        raise TypeError("Too many positional arguments.")

    if ext is not None and not (
        isinstance(ext, (int, np.integer))
        or (
            isinstance(ext, tuple)
            and len(ext) == 2
            and isinstance(ext[0], str)
            and isinstance(ext[1], (int, np.integer))
        )
    ):
        raise ValueError(
            "The ext keyword must be either an extension number (zero-indexed) "
            + "or a (extname, extver) tuple."
        )
    if extname is not None and not isinstance(extname, str):
        raise ValueError("The extname argument must be a string.")
    if extver is not None and not isinstance(extver, (int, np.integer)):
        raise ValueError("The extver argument must be an integer.")

    if ext is None and extname is None and extver is None:
        ext = 0
    elif ext is not None and (extname is not None or extver is not None):
        raise TypeError(err_msg)
    elif extname:
        if extver:
            ext = (extname, extver)
        else:
            ext = (extname, 1)
    elif extver and extname is None:
        raise TypeError("extver alone cannot specify an extension.")

    return ext


def inputs2list(
        inputs,
        sort=True,
        accept_ccdlike=True,
        path_to_text=False,
        check_coherency=False
):
    """ Convert glob pattern or list-like of path-like to list of Path

    Parameters
    ----------
    inputs : str, path-like, CCDData, fits.PrimaryHDU, fits.ImageHDU, DataFrame-convertable.
        If DataFrame-convertable, e.g., dict, `~pandas.DataFrame` or
        `~astropy.table.Table`, it must have column named ``"file"``, such that
        ``outlist = list(inputs["file"])`` is possible. Otherwise, please use,
        e.g., ``inputs = list(that_table["filenamecolumn"])``. If a str starts
        with ``"@"`` (e.g., ``"@darks.list"``), it assumes the file contains a
        list of paths separated by ``"\n"``, as in IRAF.

    sort : bool, optional.
        Whether to sort the output list.
        Default: `True`.

    accept_ccdlike: bool, optional.
        Whether to accept `~astropy.nddata.CCDData`-like objects and simpley
        return ``[inputs]``.
        Default: `True`.

    path_to_text: bool, optional.
        Whether to convert the `pathlib.Path` object to `str`.
        Default: `True`.

    check_coherence: bool, optional.
        Whether to check if all elements of the `inputs` have the identical
        type.
        Default: `False`.
    """
    contains_ccdlike = False
    if inputs is None:
        return None
    elif isinstance(inputs, str):
        if inputs.startswith("@"):
            with open(inputs[1:]) as ff:
                outlist = ff.read().splitlines()
        else:
            # If str, "dir/file.fits" --> [Path("dir/file.fits")]
            #         "dir/*.fits"    --> [Path("dir/file.fits"), ...]
            outlist = glob.glob(inputs)
    elif isinstance(inputs, (PosixPath, WindowsPath)):
        # If Path, ``TOP/"file*.fits"`` --> [Path("top/file1.fits"), ...]
        outlist = glob.glob(str(inputs))
    elif isinstance(inputs, ASTROPY_CCD_TYPES):
        if accept_ccdlike:
            outlist = [inputs]
        else:
            raise TypeError(f"{type(inputs)} is given as `inputs`. "
                            + "Turn off accept_ccdlike or use path-like.")
    elif isinstance(inputs, (Table, dict, pd.DataFrame)):
        # Do this before is_list_like because DataFrame returns True in
        # is_list_like as it is iterable.
        try:
            outlist = list(inputs["file"])
        except KeyError:
            raise KeyError(
                "If inputs is DataFrame convertible, it must have column named 'file'."
            )
    elif is_list_like(inputs):
        type_ref = type(inputs[0])
        outlist = []
        for i, item in enumerate(inputs):
            if check_coherency and not isinstance(item, type_ref):
                raise TypeError(
                    f"The 0-th item has {type_ref} while {i}-th has {type(item)}."
                )
            if isinstance(item, ASTROPY_CCD_TYPES):
                contains_ccdlike = True
                if accept_ccdlike:
                    outlist.append(item)
                else:
                    raise TypeError(f"{type(item)} is given in the {i}-th element. "
                                    + "Turn off accept_ccdlike or use path-like.")
            else:  # assume it is path-like
                if path_to_text:
                    outlist.append(str(item))
                else:
                    outlist.append(Path(item))
    else:
        raise TypeError(f"inputs type ({type(inputs)})not accepted.")

    if sort and not contains_ccdlike:
        outlist.sort()

    return outlist


def df_selector(
        summarytab,
        fullmatch=None,
        flags=0,
        negate_fullmatch=False,
        querystr=None,
        columns=None,
        columns_drop=None,
        reset_index=True,
):
    """Select rows from a summary table.

    Parameters
    ----------
    summarytab : `~pandas.DataFrame`
        The summary table to select from. Normally the table made from header
        information.
    fullmatch : dict, optional
        The ``{column: regex}`` style dict to be used for selecting rows by
        ``summarytab[column].str.fullmatch(regex, case=True)``. An example:
        ``{"OBJECT": "Ves.*"}``. All corresponding columns must have dtype of
        `str` to apply regex.
        Default: `None`
    negate_fullmatch: bool, optional.
        Whether to negate the mask by `fullmatch`, in case the user does not
        want to think much about regex to negate it.
    flags: int, optional.
        Regex module flags, e.g. re.IGNORECASE. Default: 0
    querystr : str, optional
        The query string used for ``summarytab.query(querystr)``. See
        `~pandas.DataFrame.query`.
    columns, columns_drop: str, list, optional.
        The list of columns to be returned/dropped after selection. No need to
        setup both, but no Error will be raised even the user does so.

    Returns
    -------
    summarytab
        The final summary table after selection. If everything is `None` (the
        default), the original summary table is returned.

    Raises
    ------
    AttributeError
        The column dtype is not `str`
    TypeError
        fullmatch must be in `dict`.

    Examples
    --------
    Select all rows with ``OBJECT`` starts with "DA":
    >>> # fullmatch = {"OBJECT": "DA.*"}
    Select all rows with ``OBJECT`` starts with "Ves", ``FILTER`` is "J", and
    ``EXPTIME`` is 2 or 3:
    >>> # fullmatch = {"OBJECT": "Ves.*", "FILTER": "J"},
    >>> # querystr="EXPTIME in [2, 3]"

    """
    df = summarytab.copy()

    if fullmatch is not None:
        if not isinstance(fullmatch, dict):
            raise TypeError("fullmatch must be a dict.")

        select_mask = np.ones(len(df), dtype=bool)
        for k, v in fullmatch.items():
            try:
                select_mask &= df[k].str.fullmatch(v, flags=flags, case=True)
            except AttributeError:
                try:
                    select_mask &= (df[k] == v)
                except (ValueError, TypeError, AttributeError):
                    raise TypeError(
                        "Both ``summarytab[k].str.fullmatch(v)`` and "
                        + f"``summarytab[{k}] == {v}`` failed.\n"
                        + "Maybe use `querystr` instead?"
                    )
        df = df[~select_mask] if negate_fullmatch else df[select_mask]

    if querystr is not None:
        df = df.query(querystr)

    if columns is not None:
        df = df[listify(columns)]

    if columns_drop is not None:
        df.drop(listify(columns_drop), axis=1, inplace=True)

    if reset_index:
        df = df.reset_index(drop=True)

    return df.copy()


def make_summary(
        inputs=None,
        extension=None,
        verify_fix=False,
        fname_option='relative',
        output=None,
        keywords=None,
        example_header=None,
        sort_by='file',
        sort_map=None,
        fullmatch=None,
        flags=0,
        querystr=None,
        negate_fullmatch=False,
        nonunique_keys=False,
        verbose=True,
        **kwargs
    ):
    """ Extracts summary from the headers of FITS files.

    Parameters
    ----------
    inputs : glob pattern, list-like of path-like, list-like of CCDData, `~pandas.DataFrame` convertible
        The `~glob` pattern for files (e.g., ``"2020*[012].fits"``) or list of
        files (each element must be path-like or CCDData). Although it is not a
        good idea, a mixed list of CCDData and paths to the files is also
        acceptable. If a `~pandas.DataFrame` or convertible (especially
        `~astropy.table.Table`) is given, it finds the ``"file"`` column and
        use it as the input files, make a summary table from the headers of
        those files.
        If `inputs` is `None`, any `output` is ignored and `None` is returned.

    extension: int, str, (str, int)
        The extension of FITS to be used. It can be given as integer
        (0-indexing) of the extension, ``EXTNAME`` (single str), or a tuple of
        str and int: ``(EXTNAME, EXTVER)``. If `None` (default), the *first
        extension with data* will be used.

    verify_fix : bool, optional.
        Whether to do ``.verify('fix')`` to all FITS files to avoid
        VerifyError. It may take some time if turned on. Default is `False`.

    fname_option : str {'absolute', 'relative', 'name'}, optional
        Whether to save full absolute/relative path or only the filename.

    output : str or path-like, optional
        The directory and file name of the output summary file.

    keywords : list or str(``"*"``), optional
        The list of the keywords to extract (keywords should be in str).

    example_header : None or path-like, optional
        The path including the filename of the output summary text file. If
        specified, the header of the 0-th element of `inputs` will be extracted
        (if glob-pattern is given, the 0-th element is random, so be careful)
        and saved to `example_header`. Use `None` (default) to skip this.

    sort_by : str, optional
        The column name to sort the results. It can be any element of
        `keywords` or `'file'`, which sorts the table by the file name.

    sort_map: dict, optional
        A subset of `key` parameter in `pandas.DataFrame.sort_values()`. If a
        dict is given, then ``key = lambda x: x.map(sort_map)`` is passed into
        `.sort_values()`.

    fullmatch : dict, optional
        The ``{column: regex}`` style dict to be used for selecting rows by
        ``summarytab[column].str.fullmatch(regex, case=True)``.
        Default: `None`

    negate_fullmatch: bool, optional.
        Whether to negate the mask by `fullmatch`, in case the user does not
        want to think much about regex to negate it.

    flags: int, optional.
        Regex module flags, e.g. re.IGNORECASE. Default: 0

    querystr : str, optional
        The query string used for ``summarytab.query(querystr)``. See
        `~pandas.DataFrame.query`.

    nonunique_keys : bool, optional
        Whether to remove the keys that have only one unique value throughout
        *ALL* input objects. Even if it is unique, keys specified in `keywords`
        will not be removed.
        Default is `False`.

    verbose : bool, optional
        Whether to print the progress. Default is `True`.

    **kwargs :
        The keyword arguments to be passed to `~astropy.io.fits.open`.

    Returns
    -------
    summarytab: astropy.Table

    Notes
    -----
    I want to use ccdproc.ImageFileCollection instead of this, but it is about
    4 times slower than my make_summary, so I cannot use it yet.

    Example
    -------
    >>> from pathlib import Path
    >>> # import ysfitsutilpy as yfu
    >>> keys = ["OBS-TIME", "FILTER", "OBJECT"]
    >>> # actually it is case-insensitive
    >>> # The keywords you want to extract
    >>> # (from the headers of FITS files)
    >>> TOPPATH = Path(".", "observation_2018-01-01")
    >>> # The toppath
    >>> savepath = TOPPATH / "summary_20180101.csv"
    >>> # list of all the fits files in TOPPATH/rawdata:
    >>> summary = yfu.make_summary(
    >>>     TOPPATH/"rawdata/*.fits",
    >>>     keywords=keys,
    >>>     fname_option='name',
    >>>     pandas=True,
    >>>     sort_by="DATE-OBS",
    >>>     output=savepath
    >>> )

    Select all rows with ``OBJECT`` starts with "DA":
    >>> # fullmatch = {"OBJECT": "DA.*"}
    Select all rows with ``OBJECT`` starts with "Ves", ``FILTER`` is "J", and
    ``EXPTIME`` is 2 or 3:
    >>> # fullmatch = {"OBJECT": "Ves.*", "FILTER": "J"},
    >>> # querystr="EXPTIME in [2, 3]
    """
    if inputs is None:
        return None

    if nonunique_keys:
        summ = make_summary(
            inputs=inputs,
            extension=extension,
            verify_fix=verify_fix,
            fname_option=fname_option,
            output=None,
            keywords=keywords,
            example_header=example_header,
            sort_by=sort_by,
            sort_map=sort_map,
            fullmatch=fullmatch,
            flags=flags,
            querystr=querystr,
            negate_fullmatch=negate_fullmatch,
            nonunique_keys=False,
            verbose=verbose,
            **kwargs
        )
        if verbose:
            print("Unique keys that will be removed:")
        for key in summ.keys():
            if keywords is not None and key in keywords:
                continue
            if len(_uniq := summ[key].unique()) == 1:
                if verbose:
                    print(f" * {key:8s}: {_uniq[0]}")
                summ.pop(key)
        if output is not None:
            output = Path(output)
            if verbose:
                print(f'Saving the summary to "{str(output)}"')
            summ.to_csv(output, index=False)
        return summ

    # Although there's no need to sort here because the real "sort" will be
    # done later based on ``sort_by`` column, I did it here because the full
    # header keys will be inferred from the 0-th element (if `keywords` is not
    # given)
    fitslist = inputs2list(inputs, sort=True, accept_ccdlike=True, check_coherency=False)

    if len(fitslist) == 0:
        if verbose:
            print("No FITS file found.")
        return None

    def _get_fname_fsize_hdr(item, idx, extension):
        if isinstance(item, CCDData):
            # NOTE: CCDData does not support extension (only available when it
            #   is being read)!
            fname = f"CCDData in fitslist[{idx:d}]"
            fsize = None
            hdr = item.header
        else:
            if fname_option == 'relative':
                fname = str(item)
            elif fname_option == 'absolute':
                fname = str(item.absolute())
            elif fname_option == 'name':
                fname = item.name
            else:
                raise ValueError(f"fname_option `{fname_option}`not understood.")
            fsize = Path(item).stat().st_size
            # Don't change to MB/GB, which will make it float...
            try:
                hdul = fits.open(item, **kwargs)
                if verify_fix:
                    # Try to fix minor header issues
                    try:
                        hdul.verify('fix')
                    except Exception:
                        pass
                hdr = hdul[extension].header
                hdul.close()
            except Exception as e:
                # Malformed header (e.g., invalid BZERO/BSCALE). Skip but keep file in summary.
                warn(f"[WARN] Failed to open FITS: {item} ({e}). Skipping header, filling None for keys.")
                hdr = fits.Header()

        return fname, fsize, hdr

    skip_keys = ['COMMENT', 'HISTORY']

    if verbose and keywords is not None:
        if keywords == '*':
            print("Extracting all keywords...")
        else:
            print("Extracting keys: ", keywords)

    extension = _parse_extension(extension)

    # Save example header (only if a valid header is available)
    if example_header is not None:
        fname0, _, hdr0 = _get_fname_fsize_hdr(fitslist[0], 0, extension=extension)
        if len(hdr0.cards) > 0:
            if verbose:
                print(f"Header of 0-th: {fname0} -> {example_header}")
            hdr0.totextfile(example_header, overwrite=True)
        else:
            warn(f"[WARN] Example header not saved: first file has no readable header.")

    # load ALL keywords for special cases
    if (keywords is None) or (keywords is not None and keywords == '*'):
        # Try first file; if header invalid, find next valid header
        fname0, _, hdr0 = _get_fname_fsize_hdr(fitslist[0], 0, extension=extension)
        if len(hdr0.cards) == 0:
            for j in range(1, len(fitslist)):
                _, _, hdrj = _get_fname_fsize_hdr(fitslist[j], j, extension=extension)
                if len(hdrj.cards) > 0:
                    hdr0 = hdrj
                    fname0 = str(fitslist[j])
                    break

        keywords = []
        num_hkeys = len(hdr0.cards)
        if num_hkeys > 0:
            for i in range(num_hkeys):
                try:
                    key_i = hdr0.cards[i][0]
                except VerifyError:
                    raise VerifyError("Use verify_fix=True.")
                if (key_i in skip_keys):
                    continue
                elif (key_i in keywords):
                    warn(f"Key {key_i} is duplicated! Only the first one will be saved.")
                    continue
                keywords.append(key_i)
            if verbose:
                print(f"All {len(keywords)} keywords (guessed from {fname0}) will be loaded.")
        else:
            # Fallback defaults when no valid header exists in the list
            keywords = [
                'IMAGETYP','EXPTIME','CCDNAME','FILTER','XBINNING','YBINNING','OPTIC','DATE-OBS'
            ]
            warn("[WARN] No readable headers found. Using default keyword set.")

    # Initialize
    summarytab = dict(file=[], filesize=[])
    for k in keywords:
        summarytab[k] = []

    # Run through all the fits files
    for i, item in enumerate(fitslist):
        fname, fsize, hdr = _get_fname_fsize_hdr(item, i, extension=extension)
        summarytab["file"].append(fname)
        summarytab["filesize"].append(fsize)
        for k in keywords:
            try:
                summarytab[k].append(hdr[k])
            except KeyError:
                if verbose:
                    str_keyerror_fill = "Key {:s} not found for {:s}, filling with None."
                    if isinstance(item, CCDData):
                        warn(str_keyerror_fill.format(k, f"fitslist[{i}]"))
                    else:
                        warn(str_keyerror_fill.format(k, str(item)))
                summarytab[k].append(None)

    summarytab = pd.DataFrame.from_dict(summarytab)
    summarytab = df_selector(summarytab, fullmatch=fullmatch, flags=flags,
                             querystr=querystr, negate_fullmatch=negate_fullmatch)
    if sort_by is not None:
        key = None if sort_map is None else lambda x: x.map(sort_map)
        summarytab.sort_values(sort_by, inplace=True, key=key)
    summarytab.reset_index(drop=True, inplace=True)

    if output is not None:
        output = Path(output)
        if verbose:
            print(f'Saving the summary to "{str(output)}"')
        summarytab.to_csv(output, index=False)

    return summarytab


def znorm(image, stretch=LinearStretch(), **kwargs):
    return ImageNormalize(image, interval=ZScaleInterval(**kwargs), stretch=stretch)


def zimshow(
        ax,
        image,
        stretch=LinearStretch(),
        cmap=None,
        origin="lower",
        zscale_kw={},
        **kwargs
    ):
    im = ax.imshow(
        image,
        norm=znorm(image, stretch=stretch, **zscale_kw),
        origin=origin,
        cmap=cmap,
        
    )
    return im


def calPixScale (
        F_length,
        Pix_size,
        binn,
        verbose = False,
        **kwargs
    ) :
    '''
        Parameters
        ----------
        F_length : float or int
            Focal Length of Telescope with out accesery (mm)
        
        Pix_Size : float
            pixel size of detector (um), 
        
        binn : int
            binning number, 
    
        Pixel scale : Pix_Size  /   Telescope Focal Length   )   X 206.265  
            (arcsec / pixel)        
    '''

    PIXScale = Pix_size * binn / (F_length ) *  206.265
    if verbose == True :
        print("PIXScale :",PIXScale)
    return PIXScale


def _measure_star_shape(cutout_data, bkg):
    """2차 모멘트로 별 하나의 타원율/FWHM 측정.
    반환 (ellipticity, fwhm_px, a, b) 또는 측정 불가 시 None.
    ellipticity = 1 - b/a (0=원형, 1에 가까울수록 길게 흐름)."""
    z = np.asarray(cutout_data, dtype=float) - bkg
    z = np.clip(z, 0, None)
    tot = z.sum()
    if tot <= 0:
        return None
    ny, nx = z.shape
    yy, xx = np.mgrid[0:ny, 0:nx]
    xc = (xx * z).sum() / tot
    yc = (yy * z).sum() / tot
    x2 = (z * (xx - xc) ** 2).sum() / tot
    y2 = (z * (yy - yc) ** 2).sum() / tot
    xy = (z * (xx - xc) * (yy - yc)).sum() / tot
    common = np.sqrt(((x2 - y2) / 2.0) ** 2 + xy ** 2)
    a2 = (x2 + y2) / 2.0 + common
    b2 = max((x2 + y2) / 2.0 - common, 0.0)
    if a2 <= 0:
        return None
    a = np.sqrt(a2)
    b = np.sqrt(b2)
    ellip = 1.0 - (b / a if a > 0 else 1.0)
    fwhm = 2.3548 * np.sqrt((a2 + b2) / 2.0)
    return ellip, fwhm, a, b


def assess_fits_quality(fits_path, fwhm_init=4.0, nsigma=5.0, min_stars=10,
                        cloud_min_stars=20, snr_min=8.0, ellip_thresh=0.30,
                        trail_frac_thresh=0.35, n_bright=30, cutout_size=15,
                        verbose=True, plot=False, **kwargs):
    """FITS 이미지 품질을 판독한다.

    감지 항목
      1) 별 미검출/부족   : 검출 별 수 < min_stars (미관측/심한 흐림/구름)
      2) 별 흐름(트레일링): 밝은 별 중앙 타원율 > ellip_thresh 또는 초과 비율 > trail_frac_thresh
      3) 구름/투명도 저하 : 검출 별 < cloud_min_stars 또는 밝은 별 median SNR < snr_min

    반환: (is_good: bool, msg: str, metrics: dict)
    """
    from photutils.detection import DAOStarFinder
    reasons = []
    metrics = dict(n_stars=0, median_ellip=np.nan, median_fwhm=np.nan,
                   trail_frac=np.nan, median_snr=np.nan)

    with fits.open(fits_path) as hdul:
        data = np.asarray(hdul[0].data, dtype=float)
        mean, median, std = sigma_clipped_stats(data, sigma=3.0)

        if (not np.isfinite(std)) or std == 0:
            msg = f"{Path(fits_path).name}: 불량 | 신호 없음/평탄(std=0)"
            if verbose:
                print(msg)
            return False, msg, metrics

        sources = DAOStarFinder(fwhm=fwhm_init, threshold=nsigma * std)(data - median)
        n_stars = 0 if sources is None else len(sources)
        metrics["n_stars"] = n_stars

        if n_stars < min_stars:
            reasons.append(f"별 미검출/부족 ({n_stars} < {min_stars}) → 미관측/구름/심한 흐림")
        else:
            cols = sources.colnames
            xcol = "x_centroid" if "x_centroid" in cols else "xcentroid"
            ycol = "y_centroid" if "y_centroid" in cols else "ycentroid"
            fluxcol = "flux" if "flux" in cols else cols[-1]
            src = sources.copy()
            src.sort(fluxcol)
            src.reverse()
            src = src[:n_bright]

            ellips, fwhms, snrs = [], [], []
            for s in src:
                x0, y0 = float(s[xcol]), float(s[ycol])
                try:
                    cut = Cutout2D(data, (x0, y0), size=cutout_size, mode="partial", fill_value=median)
                except Exception:
                    continue
                shape = _measure_star_shape(cut.data, median)
                if shape is not None and np.isfinite(shape[0]):
                    ellips.append(shape[0])
                    if np.isfinite(shape[1]) and shape[1] > 0:
                        fwhms.append(shape[1])
                peak = float(s["peak"]) if "peak" in s.colnames else float(np.nanmax(cut.data) - median)
                snrs.append(peak / std)

            if ellips:
                metrics["median_ellip"] = float(np.median(ellips))
                metrics["trail_frac"] = float(np.mean(np.array(ellips) > ellip_thresh))
            if fwhms:
                metrics["median_fwhm"] = float(np.median(fwhms))
            if snrs:
                metrics["median_snr"] = float(np.median(snrs))

            if (np.isfinite(metrics["median_ellip"]) and metrics["median_ellip"] > ellip_thresh) \
                    or (np.isfinite(metrics["trail_frac"]) and metrics["trail_frac"] > trail_frac_thresh):
                reasons.append(f"별 흐름(트레일링): 중앙 타원율 {metrics['median_ellip']:.2f}"
                               f"(>{ellip_thresh}), 흐른 별 비율 {metrics['trail_frac']:.0%}")
            if n_stars < cloud_min_stars:
                reasons.append(f"구름/투명도 저하 의심: 검출 별 {n_stars}개 < {cloud_min_stars}")
            elif np.isfinite(metrics["median_snr"]) and metrics["median_snr"] < snr_min:
                reasons.append(f"구름/투명도 저하 의심: 밝은 별 median SNR {metrics['median_snr']:.1f} < {snr_min}")

        is_good = (len(reasons) == 0)
        head = f"{Path(fits_path).name}: " + ("양호" if is_good else "불량")
        detail = (f"n_stars={metrics['n_stars']}, ellip={metrics['median_ellip']:.2f}, "
                  f"fwhm={metrics['median_fwhm']:.1f}px, trail={metrics['trail_frac']:.0%}, "
                  f"snr={metrics['median_snr']:.1f}")
        msg = head + " | " + detail + ("" if is_good else " | 사유: " + "; ".join(reasons))
        if verbose:
            print(msg)
        if plot:
            fig, axs = plt.subplots(1, 1)
            zimshow(axs, data)
            axs.set_title(head, fontsize=9)
            plt.show()
            plt.close()

    return is_good, msg, metrics


def checkPSolve(fpath,
                verbose=False,
                min_pixscale=0.01,
                max_pixscale=3600.0,
                **kwargs,
                ):
    """
    FITS 파일이 이미 (신뢰할 수 있게) 플레이트 솔빙되어 있는지 검사한다.

    단순히 WCS 관련 키워드 개수만 세지 않고 astropy.wcs.WCS 로 헤더를 실제
    파싱하여 (1) 천구 좌표계(has_celestial)가 성립하는지, (2) 그 WCS 의 픽셀
    스케일이 유한하고 상식적인 범위(min~max arcsec/pixel)인지까지 확인한다.
    따라서 NaN/특이행렬 등으로 퇴화한 가짜 WCS 를 "솔빙됨"으로 오판하지 않는다.
    astropy 가 헤더를 천구 WCS 로 인식하지 못하면 핵심 키워드 개수로 보수적으로
    대체 판정한다(단, CTYPE1/CTYPE2 는 반드시 있어야 함).

    Parameters
    ----------
    fpath : path-like
        검사할 FITS 파일 경로.
    verbose : bool
        진행 로그 출력 여부.
    min_pixscale, max_pixscale : float
        정상으로 인정할 픽셀 스케일(arcsec/pixel)의 하한/상한.

    Returns
    -------
    SOLVE, ASTAP, LOCAL : bool, bool, bool
        SOLVE : 유효한 천구 WCS 존재 여부.
        ASTAP : ASTAP 로 풀린 흔적(PLTSOLVD 논리값 참) 여부.
        LOCAL : 로컬 solve-field 로 풀린 흔적(헤더 COMMENT 의 "scale:") 여부.
    """
    fpath = Path(fpath)
    if verbose:
        print(str(fpath))

    # solve-field 산출물(.new)이 남아 있으면 원본 파일로 되돌린다(기존 동작 유지).
    newf = fpath.parent / f"{fpath.stem}.new"
    if fpath.exists() and newf.exists():
        shutil.move(str(newf), str(fpath))
        if verbose:
            print(str(newf), str(fpath))

    SOLVE = False
    ASTAP = False
    LOCAL = False

    # 헤더만 안전하게 읽는다(손상/절단 파일이어도 예외로 죽지 않고 미솔빙 처리).
    header = None
    try:
        with fits.open(fpath) as hdul:
            header = hdul[0].header.copy()
    except Exception as e:
        if verbose:
            print(f"    checkPSolve: FITS 열기 실패 → 미솔빙 처리: {e!r}")

    if header is not None:
        # ── 1차: astropy.wcs 로 실제 WCS 유효성 검증 ────────────────────
        wcs_celestial = False   # 천구 WCS 로 인식되는가
        wcs_valid = False       # 그 WCS 의 픽셀 스케일이 상식적인가
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")   # FITSFixedWarning 등 잡음 억제
                w = WCS(header)
            if w.has_celestial:
                wcs_celestial = True
                try:
                    from astropy.wcs.utils import proj_plane_pixel_scales
                    scales = np.asarray(
                        proj_plane_pixel_scales(w.celestial)) * 3600.0  # deg→arcsec
                    wcs_valid = bool(
                        np.all(np.isfinite(scales))
                        and np.all(scales > min_pixscale)
                        and np.all(scales < max_pixscale))
                except Exception:
                    # 스케일 계산이 불가하면 has_celestial 만으로 인정한다.
                    wcs_valid = True
        except Exception as e:
            if verbose:
                print(f"    checkPSolve: WCS 파싱 실패, 키워드 개수로 대체: {e!r}")

        if wcs_celestial:
            # 천구 WCS 로 인식됐다면 스케일 유효성으로 최종 판정(가짜 WCS 걸러냄).
            SOLVE = wcs_valid
        else:
            # ── 2차(대체): astropy 가 WCS 로 못 읽을 때 핵심 키워드로 보수 판정 ──
            PSKeys = ["CTYPE1", "CTYPE2", "CRVAL1", "CRVAL2", "CRPIX1", "CRPIX2",
                      "CD1_1", "CD1_2", "CD2_1", "CD2_2",
                      "PC1_1", "PC1_2", "PC2_1", "PC2_2",
                      "CDELT1", "CDELT2",
                      "A_0_0", "A_0_1", "A_1_0", "A_1_1"]
            chk = sum(1 for k in PSKeys if k in header)
            has_ctype = ("CTYPE1" in header) and ("CTYPE2" in header)
            SOLVE = bool(has_ctype and chk > 6)

        if SOLVE:
            # LOCAL: 로컬 solve-field 는 "scale: ... arcsec/pix" COMMENT 를 남긴다.
            try:
                for comment in header["COMMENT"]:
                    if "scale:" in str(comment):
                        LOCAL = True
                        break
            except Exception:
                LOCAL = False
            # ASTAP: PLTSOLVD 논리 카드(T/F)를 bool 로 정규화.
            if "PLTSOLVD" in header:
                val = header["PLTSOLVD"]
                if isinstance(val, str):
                    ASTAP = val.strip().upper() in ("T", "TRUE", "1")
                else:
                    ASTAP = bool(val)

    # 솔빙 부산물(.axy/.wcs/.corr 등) 정리(기존 동작 유지).
    remove_ext = [".ini", ".axy", ".corr", ".match", ".rdls", ".tmp",
                  ".solved", "-indx.xyls", "-objs.png", "-ngc.png",
                  "-indx.png", ".wcs"]
    for ext in remove_ext:
        aux = fpath.parent / f"{fpath.stem}{ext}"
        if aux.exists():
            try:
                os.remove(aux)
                if verbose:
                    print(f"{fpath.parent}/{fpath.stem}{ext} is removed...")
            except OSError:
                pass

    # 뒤늦게 생긴 .new 가 있으면 원본으로 반영(기존 동작 유지).
    if fpath.exists() and newf.exists():
        if verbose:
            print(str(newf), str(fpath))
        shutil.move(str(newf), str(fpath))

    return SOLVE, ASTAP, LOCAL


AU = const.au # m


R_SUN = const.R_sun # m


R_JUP = const.R_jup # m


G = const.G.to(AU**3 / (const.M_sun * u.day**2))                    # AU^3 /(msun * day^2)


SA = lambda m, p: (G * m * p ** 2. / (4. * np.pi ** 2.)) ** (1. / 3.)  # Keplerian semi-major axis (au)


class NASAExoplanetArchive:
    def __init__(self, planet=None):
        self.planet = planet
        self.pl_dict = None
        self.requests_timeout = 16, 512  # connection timeout, response timeout in secs.

    def _tap_query(self, base_url, query, dataframe=True):
        # Build the ADQL query string
        adql_query = ' '.join(f"{k} {v}" for k, v in query.items() if k != "format")
        adql_query = adql_query.strip()  # Remove any trailing space

        # URL-encode the entire ADQL query
        encoded_query = urllib.parse.quote(adql_query)

        # Build the full URL with the encoded query
        # Since base_url already ends with 'query=', we append the encoded query directly
        uri_full = f"{base_url}{encoded_query}&format={query.get('format', 'csv')}"

        # Send the request
        response = requests.get(uri_full, timeout=self.requests_timeout)

        if response.status_code == 200:
            if dataframe:
                return pd.read_csv(StringIO(response.text))
            else:
                return response.text
        else:
            print(f"Failed to retrieve data from NASA Exoplanet Archive. Status code: {response.status_code}")
            return None

    def planet_names(self, filename="pl_names.json"):
        uri_ipac_base = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync?query="
        uri_ipac_query = {
            "select": "pl_name",
            "from": "ps",
            "where": "tran_flag = 1 and default_flag = 1",
            "order by": "pl_pubdate desc",
            "format": "csv"
        }
        default = self._tap_query(uri_ipac_base, uri_ipac_query)

        if default is not None:
            new_index = [re.sub(r'[^a-zA-Z0-9]', '', planet.lower()) for planet in default.pl_name.values]
            planets = dict(zip(new_index, default.pl_name.values))
            with open(filename, "w") as f:
                f.write(json.dumps(planets, indent=4))
        else:
            print("Failed to retrieve planet names.")

    def _new_scrape(self, filename="eaConf.json"):
        uri_ipac_base = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync?query="
        uri_ipac_query = {
            "select": "pl_name,hostname,tran_flag,pl_massj,pl_radj,pl_radjerr1,pl_radjerr2,"
                      "pl_ratdor,pl_ratdorerr1,pl_ratdorerr2,pl_orbincl,pl_orbinclerr1,pl_orbinclerr2,"
                      "pl_orbper,pl_orbpererr1,pl_orbpererr2,pl_orbeccen,"
                      "pl_orblper,pl_tranmid,pl_tranmiderr1,pl_tranmiderr2,"
                      "pl_trandep,pl_trandeperr1,pl_trandeperr2,"
                      "pl_ratror,pl_ratrorerr1,pl_ratrorerr2,"
                      "st_teff,st_tefferr1,st_tefferr2,st_met,st_meterr1,st_meterr2,"
                      "sy_pmra,sy_pmdec,sy_dist,"
                      "st_logg,st_loggerr1,st_loggerr2,st_mass,st_rad,st_raderr1,st_raderr2,ra,dec,pl_pubdate",
            "from": "ps",
            "where": "tran_flag = 1 and default_flag = 1",
            "order by": "pl_pubdate desc",
            "format": "csv"
        }

        if not os.path.exists('pl_names.json') or time.time() - os.path.getmtime('pl_names.json') > 2592000:
            self.planet_names(filename="pl_names.json")
        if os.path.exists('pl_names.json'):
            with open("pl_names.json", "r") as f:
                planets = json.load(f)
                planet_key = re.sub(r'[^a-zA-Z0-9]', '', self.planet.lower())

                planet_exists = planets.get(planet_key, False)

                if planet_exists:
                    self.planet = planet_exists

        print(f"\nLooking up {self.planet} on the NASA Exoplanet Archive. Please wait....")

        if self.planet:
            uri_ipac_query["where"] += f" and pl_name = '{self.planet}'"

        default = self._tap_query(uri_ipac_base, uri_ipac_query)

        if default is None or default.empty:
            print(f"No data found for {self.planet}.")
            return None

        # fill in missing columns
        uri_ipac_query['where'] = 'tran_flag=1'

        if self.planet:
            uri_ipac_query["where"] += f" and pl_name = '{self.planet}'"

        extra = self._tap_query(uri_ipac_base, uri_ipac_query)

        if extra is None or extra.empty:
            print(f"No additional data found for {self.planet}.")
            return None

        # replaces NEA default with most recent publication
        default.iloc[0] = extra.iloc[0]

        # for each planet
        for i in default.pl_name:

            # extract rows for each planet
            ddata = default.loc[default.pl_name == i]
            edata = extra.loc[extra.pl_name == i]

            # for each nan column in default
            nans = ddata.isna()
            for k in ddata.keys():
                if nans[k].iloc[0]:  # if col value is nan
                    if not edata[k].isna().all():  # if replacement data exists
                        # replace with first index
                        default.loc[default.pl_name == i, k] = edata[k][edata[k].notna()].values[0]
                    else:
                        # permanent nans - require manual entry
                        if k == 'pl_orblper':  # omega
                            default.loc[default.pl_name == i, k] = 0
                        elif k == 'pl_ratdor':  # a/R*
                            # Kepler's 3rd law
                            semi = SA(ddata.st_mass.values[0], ddata.pl_orbper.values[0])
                            default.loc[default.pl_name == i, k] = semi * AU / (
                                    ddata.st_rad.values[0] * R_SUN)
                        elif k == 'pl_orbincl':  # inclination
                            default.loc[default.pl_name == i, k] = 90
                        elif k == "pl_orbeccen":  # eccentricity
                            default.loc[default.pl_name == i, k] = 0
                        elif k == "st_met":  # [Fe/H]
                            default.loc[default.pl_name == i, k] = 0
                        else:
                            default.loc[default.pl_name == i, k] = 0

        self.dataframe_to_jsonfile(default, filename)
        self.pl_dict = default.to_dict(orient='records')[0]
        return self.planet, False

    def get_exoplanet_orbital_info(self, planet_name):
        """
        Retrieves the orbital information of an exoplanet from the NASA Exoplanet Archive.

        Parameters
        ----------
        planet_name : str
            The name of the exoplanet.

        Returns
        -------
        dict
            A dictionary containing the orbital information of the exoplanet.
        """
        self.planet = planet_name
        self._new_scrape(filename="eaConf.json")

        if self.pl_dict:
            return self.pl_dict
        else:
            print(f"No orbital information found for {planet_name}.")
            return None

    @staticmethod
    def dataframe_to_jsonfile(dataframe, filename):
        jsondata = json.loads(dataframe.to_json(orient='table', index=False))
        with open(filename, "w") as f:
            f.write(json.dumps(jsondata['data'], indent=4))
