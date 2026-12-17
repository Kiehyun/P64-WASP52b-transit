# P64 WASP-52b transits — pipeline, results and figures

Code and processed results for the paper

> **Transit Photometry and Timing of WASP-52b with a 0.3 m Telescope at an Urban Site**
> (0.3 m 망원경으로 도심에서 관측한 WASP-52b의 트랜짓 측광과 통과시각)
> *Journal of the Korean Earth Science Society* **47**(4), 379–394 (2026).

The data are two transits of the hot Jupiter WASP-52b (UT 2024-08-30 and 2024-09-27) observed at an urban school observatory in Suwon, Korea (MPC code P64) with the 0.3 m GSON300 telescope and an SBIG STF-8300M camera, alternating the Johnson–Cousins *R*<sub>C</sub> and *V* filters frame by frame. The pipeline calibrates and plate-solves the frames, measures differential aperture photometry against an ensemble of Pan-STARRS1 comparison stars, and fits a transit model (Mandel & Agol, quadratic limb darkening, airmass trend *a*<sub>1</sub> exp(*a*<sub>2</sub>*X*)) with an affine-invariant MCMC, giving *R*<sub>p</sub>/*R*<sub>s</sub>, the mid-transit time and its *O*−*C*.

한국어 설명은 [아래](#한국어-안내)에 있습니다.

---

## 1. What is in this repository

| Folder / file | Contents |
|---|---|
| `code/` | Observatory pipeline for exoplanet transits: `02_01` calibration, frame QC and plate solving, `02_02` differential photometry with Pan-STARRS1 comparison stars, `02_03` transit fit; `_transit_model.py` (transit model, limb darkening, MCMC); shared modules `config.py`, `paths.py`, `_astro_utilities.py` (excerpt), `_Python_utilities.py`, `_fits_naming.py`; instrument tables `instruments.toml` |
| `code/paper/` | Analysis and figure scripts of the paper: the definitive band-combined fit with convergence and red-noise diagnostics (`rev1_definitive_fit.py`), Table 3 (`make_table3.py`), secondary and sensitivity checks, the fixed-aperture scan, and the figure scripts |
| `results/WASP-52b/<night>/` | Per night: `Phot_PS1/WASP-52b_lightcurve_ensemble.csv` (one row per frame: BJD<sub>TDB</sub>, filter, QC flags, target and ensemble fluxes, relative flux and error), `logs/` (fit parameters `*_transit_fit_stats.csv`, model and residual per point `*_transit_points.csv`, for the combined and the per-band fits; run log of `02_03`), `Transit_EXOTIC/` (fit tables and the quick-look best-fit and corner plots of `02_03`) |
| `results/rev1_analysis/` | Stored results of the paper's analysis: `rev1_definitive_fit.json` (definitive fits and diagnostics), `chain_<night>.npz` (MCMC chains, 4.8×10<sup>5</sup> samples), `rev1_derived_numbers.json` (Table 3 numbers), `rev1_secondary_checks.json`, `rev1_sensitivity_checks.json`, `rev1_bandnorm_quickfit.json`, aperture scan (`aperture_scan_raw_<night>.npz`, `rev1_aperture_scan_<night>.csv`), frame headers (`raw_frame_headers.csv`) and flat-field statistics (`flat_stats_2024-08_GSON300_STF8300M.csv`) |
| `figures/` | The figures of the paper as published (PDF and PNG) |
| `requirements.txt`, `environment.yml` | Software environment (section 3) |

**Not included:** the raw and calibrated FITS frames (several GB). Every script that needs them takes the data root from `--basedir` or the environment variable `ASTRO_DATA_DIR`. Everything in the paper's tables and figures except the field image (Fig. 1) and the per-frame re-photometry of the aperture scan can be made from `results/` alone (section 4).

### Figures and tables of the paper

| Paper | File in `figures/` | Made by | Input |
|---|---|---|---|
| Table 1 GSON300 observing system | — | text of the manuscript (instrument specifications; nominal values also in `code/instruments.toml`) | — |
| Fig. 1 field of WASP-52 | `fig_wasp52b_field_mono_black.{pdf,png}` | `code/paper/plot_fits_field.py --paper` | calibrated frames under the data root (not included) and `Phot_PS1/` tables of `02_02`; see note 2 |
| Table 2 observing circumstances | — | `rev1_secondary_checks.py` (`table2`: frames in fit, cadence, time on sky, airmass range, comparison stars), `rev1_pierside_scan.py` (meridian flip from the frame headers), `rev1_definitive_fit.py` (SNR and peak counts) | `results/WASP-52b/*/Phot_PS1/`, `results/rev1_analysis/raw_frame_headers.csv`; see note 3 |
| Fig. 2 transit light curves | `fig_wasp52b_transits_mono.{pdf,png}` | `code/paper/generate_fig_wasp52b_transits.py` | `results/WASP-52b/*/Phot_PS1/WASP-52b_lightcurve_ensemble.csv`, `logs/WASP-52b_transit_fit_stats.csv` |
| Table 3 transit parameters | — | `code/paper/make_table3.py` | `results/rev1_analysis/rev1_definitive_fit.json` (written by `rev1_definitive_fit.py`) |
| Fig. 3 joint posteriors (corner plots) | `fig_wasp52b_corner_20240830.*`, `fig_wasp52b_corner_20240927.*` | `code/paper/rev1_corner_replot.py` | `results/rev1_analysis/chain_<night>.npz` |
| Fig. 4 fixed-aperture size scan | `fig_wasp52b_aperture_scan.{pdf,png}` | `rev1_aperture_scan.py` (photometry, needs frames) → `rev1_aperture_scan_fit.py` (fits) → `rev1_aperture_scan_plot.py` (figure) | `results/rev1_analysis/aperture_scan_raw_<night>.npz`, `rev1_aperture_scan_<night>.csv` |
| Numbers in Sections 2–3 (convergence, β, per-band fits, sensitivity to *a*/*R*<sub>s</sub> and *i*, band normalization, flats) | — | `rev1_definitive_fit.py`, `rev1_secondary_checks.py`, `rev1_sensitivity_checks.py`, `rev1_bandnorm_quickfit.py`, `rev1_flat_stats.py` | the JSON/CSV files in `results/rev1_analysis/` |

Notes

1. Figures are numbered here in the order they appear in the published paper.
2. The published field figure is the grey-scale variant `fig_wasp52b_field_mono_black`. `plot_fits_field.py --paper` writes `fig_wasp52b_field_mono`; the display constants at the top of the script (colour map, marker and annotation colours) were set by hand for the published variant, and that exact setting was not recorded. The figure cannot be re-made without the calibrated frames.
3. Table 2's Moon age, illumination and separation and the frames-acquired / frames-passed-QC counts were taken from the observation logs and the frame lists of the pipeline run; no script in this repository writes them.
4. The scripts in `code/paper/` were written while the manuscript was revised (`rev1_*` = first revision); their comments are in Korean.

---

## 2. Pipeline

| Step | Script | What it does | Output (per night folder under the data root) |
|---|---|---|---|
| 1 calibration, QC, plate solving | `code/02_01_preprocess_and_solve_pipeline.py` | per-frame quality check (stars not detected, trailing, cloud) → `Good_fits/` / `Bad_fits/`; master bias/dark/flat with ccdproc from the calibration frames of the same camera, binning, telescope and filter (nearest in time; limits `--cal-max-days-*`), calibration; night-sky flat (star-masked, low-frequency); plate solving with ASTAP → local `solve-field` → nova.astrometry.net (optional) | `master_files/`, `reduced/`, `reduced_nightsky/`, `logs/` |
| 2 photometry | `code/02_02_exoplanet_diff_photometry_PS1.py` | WCS refinement with Gaia, aperture photometry with centroiding and sigma-clipped sky annulus, Pan-STARRS1 comparison stars (magnitude, error, detection and star/galaxy cuts, blend rejection), PS1 → Johnson–Cousins transformation, per-frame zero point, ensemble light curve, saturation flags (58,000 ADU) | `Phot_PS1/WASP-52b_lightcurve_ensemble.csv` (paper: `results/WASP-52b/<night>/Phot_PS1/`) |
| 3 transit fit | `code/02_03_exoplanet_transit_fit_EXOTIC.py` | orbital and stellar priors from the NASA Exoplanet Archive, Claret & Bloemen (2011) limb darkening (VizieR, cached in `~/.parks_astro_cache` or `$PARKS_ASTRO_CACHE`), band-combined and per-band fits with `_transit_model.py`, ΔBIC against the trend-only model | `logs/*_transit_fit_stats.csv`, `logs/*_transit_points.csv`, `Transit_EXOTIC/` (paper: `results/WASP-52b/<night>/`) |
| 4 definitive fit | `code/paper/rev1_definitive_fit.py` | same model on the ensemble light curve with long chains (32 walkers, 5,000 burn-in, 15,000 steps), split-R̂, autocorrelation time, ESS, seed stability, binned-residual β, *O*−*C*, corner plots | `output/rev1_analysis/rev1_definitive_fit.json`, `chain_<night>.npz`, `output/figures/` (paper: `results/rev1_analysis/`) |
| 5 paper | `code/paper/make_table3.py`, `generate_fig_wasp52b_transits.py`, `rev1_corner_replot.py`, `rev1_aperture_scan_plot.py` | Table 3 and figures | `output/` |

`_transit_model.py` is a pure numpy/scipy port of the algorithms of EXOTIC's `lc_fitter` and pylightcurve that the paper uses (transit model, quadratic limb darkening, affine-invariant MCMC); EXOTIC itself is not needed.

Data-root layout expected by `02_01`–`02_03`:

```
<data root>/C3-EXO/WASP-52b/WASP-52b_LIGHT_-_2024-08-30_-_GSON300_STF-8300M_-_1bin/*.fit    (LIGHT frames)
<data root>/A3_CCD_obs_raw/<camera>_<N>bin/Cal/... and Cal_<telescope>/...                 (bias, dark / flat frames; read in place)
```

Frame names follow `OBJECT_IMAGETYP_FILTER_DATETIME_<exp>sec_OPTIC_CAMERA_<temp>c_<N>bin.fit` (`code/_fits_naming.py`). Run e.g.

```bash
export ASTRO_DATA_DIR=/path/to/data_root           # Windows PowerShell: $env:ASTRO_DATA_DIR="D:\data_root"
python code/02_01_preprocess_and_solve_pipeline.py --target WASP-52b
python code/02_02_exoplanet_diff_photometry_PS1.py --target WASP-52b
python code/02_03_exoplanet_transit_fit_EXOTIC.py --target WASP-52b
python code/paper/rev1_definitive_fit.py           # reads results/WASP-52b/ (copy your own 02_02 output there to use new photometry)
```

`python <script> --help` lists the options (help texts are in Korean). `code/02_01_run_targets.sh` runs step 1 for a list of targets.

**What was changed for the public version.** The pipeline scripts `02_01`–`02_03` and `_transit_model.py` are the observatory's scripts; the photometry and the fits of the paper were made with them in July–August 2026 (`02_02`, `02_03` and `_transit_model.py` have had no change in calculation since). Changed: the online plate-solving key is read only from the environment variable `ASTROMETRY_NET_API_KEY` (no default; without it that step is skipped), author e-mail addresses were removed from the headers, and the paths of the paper scripts now go through `code/paths.py` (inputs from `results/`, outputs to `output/`, data root from `ASTRO_DATA_DIR`) — `rev1_definitive_fit.py` used to write its fit tables back into the data folder and now writes them to `output/rev1_analysis/<night>/`. `config.py`, `_Python_utilities.py`, `_fits_naming.py` and `instruments.toml` are the same public versions as in the observatory's other repositories; `_astro_utilities.py` is an excerpt (only the functions the three pipeline scripts call, unchanged). `make_table3.py` is new. No calculation or constant was changed. Comments in the pipeline headers that refer to manuscripts by number (paper_01 … paper_06) refer to the observatory's internal numbering.

---

## 3. Software environment

| | Version tested | Needed for |
|---|---|---|
| Python | 3.12 (≥ 3.11) | everything |
| numpy, pandas, scipy, astropy, astroquery, photutils, ccdproc, matplotlib, requests, reproject | see `requirements.txt` | |

```bash
conda env create -f environment.yml && conda activate p64-wasp52b
# or
pip install -r requirements.txt
```

### Programs and services outside Python

| What | Needed by | Notes |
|---|---|---|
| ASTAP and a star database, or astrometry.net `solve-field` | `02_01` (plate solving) | <https://www.hnsky.org/astap.htm>; on PATH |
| nova.astrometry.net | `02_01`, optional last resort | your own API key in `ASTROMETRY_NET_API_KEY` |
| Internet: Pan-STARRS1 and Gaia (MAST / CDS), NASA Exoplanet Archive (TAP), VizieR (Claret & Bloemen 2011) | `02_02`, `02_03` | free, no account |

---

## 4. Reproduce the tables and figures (no FITS frames needed)

Run from the repository root:

```bash
python code/paper/make_table3.py                     # Table 3, compared with results/rev1_analysis/rev1_derived_numbers.json
python code/paper/generate_fig_wasp52b_transits.py   # Fig. 2  -> output/figures/fig_wasp52b_transits_{mono,color}.{pdf,png}
python code/paper/rev1_corner_replot.py              # Fig. 3  -> output/figures/fig_wasp52b_corner_<night>.{pdf,png}
python code/paper/rev1_aperture_scan_plot.py         # Fig. 4  -> output/figures/fig_wasp52b_aperture_scan.{pdf,png}
python code/paper/rev1_aperture_scan_fit.py          # re-fit the aperture scan from the stored photometry (npz), then Fig. 4
python code/paper/rev1_definitive_fit.py --quick     # short-chain check of the fits (16 walkers x 2,000 steps)
python code/paper/rev1_definitive_fit.py             # full definitive fit (long chains; slow)
```

Checked on Windows 11 (Python 3.12.16, numpy 2.5.4, astropy 8.0.1, matplotlib 3.11.2) in December 2026 against the files of the manuscript:

- Table 3: every number identical to `rev1_derived_numbers.json` (largest relative difference 1.5×10<sup>−16</sup>) and to the published table.
- Figs. 2, 3, 4: PNG files pixel-identical to `figures/`; PDF files of the same size, differing only in the creation-date bytes.
- `rev1_definitive_fit.py --quick` (short chains): R<sub>p</sub>/R<sub>s</sub> = 0.1720 ± 0.0157 and 0.1919 ± 0.0223, ΔBIC = 25.0 and 9.9, per-point RMS 0.0231 and 0.0641 (definitive long-chain values 0.1722 ± 0.0156 and 0.1910 ± 0.0231); SNR, peak counts and comparison-star counts identical to the text. The `expected` values printed by `--quick` are those of an earlier reduction (2026-08-03) and are not the paper values. The full long-chain run and `rev1_aperture_scan_fit.py` were not re-run for the public version.

---

## 5. Personal settings

No password, address or e-mail is needed or stored. The only key the code can use is your own nova.astrometry.net API key, read from the environment variable `ASTROMETRY_NET_API_KEY` (optional).

---

## 한국어 안내

이 저장소는 한국지구과학회지 47(4), 379–394 (2026) 「0.3 m 망원경으로 도심에서 관측한 WASP-52b의 트랜짓 측광과 통과시각」의 코드와 처리 결과입니다.

- `code/` — 관측소 트랜짓 파이프라인: `02_01` 보정·프레임 품질검사·플레이트 솔빙, `02_02` Pan-STARRS1 비교성 차등측광, `02_03` 트랜짓 적합, `_transit_model.py`(EXOTIC·pylightcurve 의 필요한 알고리즘을 numpy/scipy 로 옮긴 모듈).
- `code/paper/` — 논문 분석·그림 스크립트(1차 수정 때 만든 `rev1_*`, 표 3 의 `make_table3.py`).
- `results/` — 논문 수치·그림의 입력: 밤별 광도곡선·적합표(`results/WASP-52b/`), 정본 적합·MCMC 체인·조리개 스캔·점검 결과(`results/rev1_analysis/`).
- `figures/` — 논문에 실린 그림.

원시·보정 FITS 영상은 넣지 않았습니다. 영상이 필요한 스크립트는 `--basedir` 인자나 환경변수 `ASTRO_DATA_DIR` 로 데이터 루트를 받습니다. 표 3 과 그림 2·3·4 는 영상 없이 `results/` 만으로 다시 만들 수 있고(4절), 2026-12 Windows 11 에서 원고 파일과 같음을 확인했습니다(표 3 수치 동일, 그림 PNG 픽셀 동일). 그림 1(시야)과 조리개 스캔의 재측광은 보정 영상이 있어야 합니다.

공개판에서 바꾼 것: 온라인 솔빙 API 키는 환경변수 `ASTROMETRY_NET_API_KEY` 에서만 읽음(기본값 없음), 머리말의 전자우편 삭제, 논문 스크립트의 경로를 `code/paths.py` 로(입력 `results/`, 출력 `output/`), `_astro_utilities.py` 는 세 파이프라인이 부르는 함수만 그대로 발췌, `make_table3.py` 추가. 계산과 상수는 바꾸지 않았습니다.

## License

Code: MIT (see `LICENSE`). Processed results (`results/`) and figures (`figures/`): CC BY 4.0.
