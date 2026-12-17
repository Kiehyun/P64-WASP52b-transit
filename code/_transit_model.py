"""
_transit_model.py
@author: Kiehyun Park (ported)

exotic(exotic.api.elca.lc_fitter) + pylightcurve(exotethys) 의 "필요한 알고리즘만"
순수 native(numpy/scipy/astropy)로 이식한 경량 트랜짓 적합 모듈. 외부 의존성 없음.

제공:
  - claret_quad_ld(teff, logg, feh, band): VizieR Claret&Bloemen(2011) 표에서 quadratic
    limb darkening 계수(u1,u2)를 (Teff,logg,[Fe/H])로 보간. 최초 1회 다운로드 후 캐시.
  - lc_fitter(time, flux, fluxerr, airmass, prior, bounds, mode): exotic lc_fitter 호환.
      * 트랜짓 모델: 이심궤도 z(t)(Kepler 풀이) + quadratic LD 원반 수치적분(Mandel-Agol 등가)
      * 대기추세: model = a1 * transit * exp(a2 * airmass)
      * mode='ns' → native affine-invariant MCMC(사후분포/신뢰구간/corner)
        mode='lm' → scipy.least_squares 점추정(+공분산 오차)
      * 반환 객체: .parameters/.errors/.quantiles/.model/.residuals/
                   .phase_upsample/.transit_upsample/.plot_bestfit()/.plot_triangle()
"""
import os
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

import matplotlib
if matplotlib.get_backend().lower() not in ("agg", "module://matplotlib_inline.backend_inline"):
    try:
        matplotlib.use("Agg")
    except Exception:
        pass

CACHE_DIR = Path(os.environ.get("PARKS_ASTRO_CACHE", str(Path.home() / ".parks_astro_cache")))


# ===================================================================
# 1) 궤도: 투영 거리 z(t) [단위: 항성 반지름]
# ===================================================================
def _kepler_E(M, ecc, tol=1e-9, itmax=100):
    """Kepler 방정식 E - e sinE = M 를 Newton 법으로 벡터화하여 푼다."""
    M = np.mod(M, 2 * np.pi)
    E = M + ecc * np.sin(M)
    for _ in range(itmax):
        dE = (E - ecc * np.sin(E) - M) / (1.0 - ecc * np.cos(E))
        E = E - dE
        if np.max(np.abs(dE)) < tol:
            break
    return E


def projected_distance(t, per, tmid, ars, inc_deg, ecc=0.0, omega_deg=0.0):
    """관측시각 t 에서 행성-항성 투영거리 z (Rs 단위). 트랜짓(전면 통과) 아닐 땐 큰 값."""
    t = np.asarray(t, dtype=float)
    inc = np.radians(inc_deg)
    if ecc is None or ecc < 1e-6:
        phase = 2.0 * np.pi * (t - tmid) / per
        z = ars * np.sqrt(np.sin(phase) ** 2 + (np.cos(inc) * np.cos(phase)) ** 2)
        return np.where(np.cos(phase) > 0, z, 1e9)   # 전면(inferior conjunction) 근처만
    w = np.radians(omega_deg)
    f_tra = np.pi / 2.0 - w
    E_tra = 2.0 * np.arctan(np.sqrt((1 - ecc) / (1 + ecc)) * np.tan(f_tra / 2.0))
    M_tra = E_tra - ecc * np.sin(E_tra)
    tperi = tmid - M_tra / (2.0 * np.pi) * per
    M = 2.0 * np.pi * (t - tperi) / per
    E = _kepler_E(M, ecc)
    f = 2.0 * np.arctan2(np.sqrt(1 + ecc) * np.sin(E / 2.0),
                         np.sqrt(1 - ecc) * np.cos(E / 2.0))
    r_orb = ars * (1.0 - ecc * np.cos(E))
    z = r_orb * np.sqrt(1.0 - np.sin(w + f) ** 2 * np.sin(inc) ** 2)
    return np.where(np.sin(w + f) > 0, z, 1e9)


# ===================================================================
# 2) quadratic limb-darkening 원반 가림(occultation) — 수치적분(벡터화)
# ===================================================================
def occult_quad(z, rp, u1, u2, nr=200):
    """투영거리 z(배열), 행성반지름 rp(=Rp/Rs), quadratic LD(u1,u2)에 대한 상대플럭스.
    항성 원반을 nr 개 환으로 나눠 각 환이 행성원반에 덮인 각도비율을 적분한다.
    (해석해 Mandel&Agol 2002 와 동일 결과, 구현/검증이 단순)."""
    z = np.atleast_1d(np.abs(np.asarray(z, dtype=float)))
    rp = abs(float(rp))
    r = (np.arange(nr) + 0.5) / nr                 # 환 중심 반지름 0..1
    mu = np.sqrt(np.clip(1.0 - r ** 2, 0, 1))
    I = 1.0 - u1 * (1.0 - mu) - u2 * (1.0 - mu) ** 2   # quadratic LD 세기
    dr = 1.0 / nr
    w = I * 2.0 * np.pi * r * dr                    # 환별 플럭스 가중
    total = w.sum()
    Z = z[:, None]
    R = r[None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        v = (R ** 2 + Z ** 2 - rp ** 2) / (2.0 * R * Z)
    frac = np.arccos(np.clip(v, -1.0, 1.0)) / np.pi      # 환이 행성에 덮인 비율
    frac = np.where(Z == 0, (R < rp).astype(float), frac)
    blocked = (frac * w[None, :]).sum(axis=1)
    return 1.0 - blocked / total


def transit_model(t, airmass, p, nr=200):
    """전체 관측 모델: a1 * transit(t) * exp(a2 * airmass)."""
    z = projected_distance(t, p["per"], p["tmid"], p["ars"], p["inc"],
                           p.get("ecc", 0.0), p.get("omega", 0.0))
    tr = occult_quad(z, p["rprs"], p["u1"], p["u2"], nr=nr)
    return p["a1"] * tr * np.exp(p["a2"] * np.asarray(airmass, dtype=float))


def null_fit_chi2(time, flux, fluxerr, airmass):
    """무트랜짓(null) 모형의 최적 chi2 와 자유변수 수를 반환.

    검출 판정(ΔBIC)용. 트랜짓이 없다는 가설, 즉 광도곡선이 대기추세(airmass) 하나로만
    설명된다는 모형을 적합한다: model = a1 * exp(a2 * airmass), rprs=0 에 해당.
    (transit_model 에서 rprs=0 이면 occult_quad 가 1 을 돌려주므로 정확히 이 형태가 된다.)

    자유변수는 a1(정규화), a2(대기추세)뿐이다. airmass 가 전부 0(좌표 없음)이면 a2 가
    무의미해져 사실상 상수(a1)만 남고, 그 경우 k=1 로 보고한다. 트랜짓 모형과 동일한
    가우시안 우도(오차 기지)를 쓰므로 두 모형의 chi2 를 직접 BIC 로 비교할 수 있다.
    """
    time = np.asarray(time, float)
    flux = np.asarray(flux, float)
    fluxerr = np.asarray(fluxerr, float)
    airmass = np.asarray(airmass, float)
    med = float(np.nanmedian(flux)) if np.isfinite(np.nanmedian(flux)) else 1.0
    if med <= 0:
        med = 1.0
    airmass_active = np.any(np.abs(airmass) > 0)

    def resid(theta):
        a1, a2 = theta
        return (a1 * np.exp(a2 * airmass) - flux) / fluxerr

    x0 = np.array([med, 0.0])
    lo = np.array([0.5 * med, -1.0])
    hi = np.array([1.5 * med, 1.0])
    try:
        sol = least_squares(resid, x0, bounds=(lo, hi), method="trf", max_nfev=2000)
        chi2 = float(np.sum(sol.fun ** 2))
    except Exception:
        chi2 = float(np.sum(((med - flux) / fluxerr) ** 2))
    k = 2 if airmass_active else 1
    return chi2, k


# ===================================================================
# 3) limb darkening: Claret & Bloemen (2011) VizieR 표 보간
# ===================================================================
# 관측 필터 → Claret 표(J/A+A/529/A75)의 Filt 값.
#   Johnson-Cousins: U B V R I  |  Sloan: u* g* r* i* z*  |  Kepler: Kp
_BAND2CLARET = {
    "U": "U", "B": "B", "V": "V", "R": "R", "I": "I",
    "RC": "R", "IC": "I", "L": "V", "C": "V", "CLEAR": "V", "W": "V", "N": "V", "": "V",
    "SU": "u*", "SG": "g*", "SR": "r*", "SI": "i*", "SZ": "z*",
    "G": "g*", "g": "g*", "r": "r*", "i": "i*", "z": "z*", "Y": "z*",
    "TESS": "Kp", "KEPLER": "Kp", "KP": "Kp",
}


def _claret_table(cache_dir=CACHE_DIR):
    """Claret&Bloemen(2011) quadratic LD 표(J/A+A/529/A75/table-af) 로드.
    없으면 VizieR 에서 받아 캐시(csv). 컬럼: logg, Teff, Z([M/H]), a(u1), b(u2), Filt, Met, Mod.
    a,b 는 least-square(Met=L)/flux(Met=F), ATLAS(Mod=A)/PHOENIX(Mod=P) 별로 존재."""
    cache_dir = Path(cache_dir)
    cache = cache_dir / "claret2011_quad_ld.csv"
    import pandas as pd
    if cache.exists():
        return pd.read_csv(cache)
    from astroquery.vizier import Vizier
    v = Vizier(row_limit=-1, columns=["logg", "Teff", "Z", "a", "b", "Filt", "Met", "Mod"])
    res = v.get_catalogs("J/A+A/529/A75/table-af")
    out = res[0].to_pandas()
    cache_dir.mkdir(parents=True, exist_ok=True)
    out.to_csv(cache, index=False)
    return out


def claret_quad_ld(teff, logg, feh, band, model="A", method="L", cache_dir=CACHE_DIR):
    """(Teff, logg, [Fe/H]) 와 관측 필터에 대한 quadratic LD (u1, u2) 반환.
    Claret 격자에서 (Teff,logg,Z) 최근접 가중(역거리) 보간. 실패 시 (u1,u2,err) 로 알림.
    반환: (u1, u2, 사용필터, 오류메시지|None)."""
    cband = _BAND2CLARET.get(str(band).strip().upper(), "V")
    try:
        import pandas as pd
        tab = _claret_table(cache_dir)
        cols = {c.lower(): c for c in tab.columns}
        fc, tc, gc, zc = cols["filt"], cols["teff"], cols["logg"], cols["z"]
        ac = cols.get("a", "a")
        bc = cols.get("b", "b")
        sub = tab[tab[fc].astype(str).str.strip() == cband]
        if "mod" in cols:
            m = sub[sub[cols["mod"]].astype(str).str.upper().str.startswith(model.upper())]
            sub = m if len(m) else sub
        if "met" in cols:
            m = sub[sub[cols["met"]].astype(str).str.upper().str.startswith(method.upper())]
            sub = m if len(m) else sub
        sub = sub.dropna(subset=[tc, gc, ac, bc])
        if len(sub) == 0:
            return 0.3, 0.3, cband, f"Claret 격자에 필터 {cband} 없음 → 기본값"
        T = sub[tc].to_numpy(float)
        G = sub[gc].to_numpy(float)
        Z = sub[zc].to_numpy(float) if zc in sub else np.zeros(len(sub))
        # 정규화 거리(각 축 스케일)로 역거리가중(가까운 8점)
        d = ((T - teff) / 500.0) ** 2 + ((G - logg) / 0.5) ** 2 + ((Z - feh) / 0.5) ** 2
        k = min(8, len(d))
        idx = np.argsort(d)[:k]
        wgt = 1.0 / (d[idx] + 1e-6)
        u1 = float(np.sum(wgt * sub[ac].to_numpy(float)[idx]) / np.sum(wgt))
        u2 = float(np.sum(wgt * sub[bc].to_numpy(float)[idx]) / np.sum(wgt))
        return u1, u2, cband, None
    except Exception as e:
        return 0.3, 0.3, cband, repr(e)


# ===================================================================
# 4) native affine-invariant MCMC (Goodman & Weare 2010, emcee stretch move)
# ===================================================================
def _run_mcmc(log_prob, p0, nwalkers, nsteps, nburn, rng_seed=42, a=2.0):
    """p0: (nwalkers, ndim) 초기 위치. 반환: (nwalkers*nsteps, ndim) 표본."""
    p0 = np.asarray(p0, dtype=float)
    nw, ndim = p0.shape
    rng = np.random.default_rng(rng_seed)
    lp = np.array([log_prob(x) for x in p0])
    # 유한하지 않은 초기 워커는 유한한 워커 근처로 재배치
    good = np.isfinite(lp)
    if not good.all():
        src = np.where(good)[0]
        for i in np.where(~good)[0]:
            j = src[rng.integers(len(src))] if len(src) else 0
            p0[i] = p0[j] + 1e-4 * rng.standard_normal(ndim)
            lp[i] = log_prob(p0[i])
    chain = np.empty((nsteps, nw, ndim))
    total = nburn + nsteps
    for step in range(total):
        for k in range(nw):
            j = rng.integers(nw - 1)
            if j >= k:
                j += 1
            zz = ((a - 1.0) * rng.random() + 1.0) ** 2 / a
            q = p0[j] + zz * (p0[k] - p0[j])
            lq = log_prob(q)
            if np.log(rng.random() + 1e-300) < (ndim - 1) * np.log(zz) + lq - lp[k]:
                p0[k] = q
                lp[k] = lq
        if step >= nburn:
            chain[step - nburn] = p0
    return chain.reshape(-1, ndim)


# ===================================================================
# 5) lc_fitter : exotic.api.elca.lc_fitter 호환 래퍼
# ===================================================================
class LCFitter:
    def __init__(self, time, data, dataerr, airmass, parameters, errors,
                 quantiles, samples, free_names):
        self.time = np.asarray(time, float)
        self.data = np.asarray(data, float)
        self.dataerr = np.asarray(dataerr, float)
        self.airmass = np.asarray(airmass, float)
        self.parameters = parameters
        self.errors = errors
        self.quantiles = quantiles
        self.samples = samples
        self.free_names = free_names
        self.model = transit_model(self.time, self.airmass, parameters)
        self.residuals = self.data - self.model
        self._make_upsample()

    def _make_upsample(self):
        p = self.parameters
        per, tmid = p["per"], p["tmid"]
        tt = np.linspace(tmid - per / 2, tmid + per / 2, 2000)
        pp = dict(p); pp["a1"] = 1.0; pp["a2"] = 0.0
        tr = transit_model(tt, np.zeros_like(tt), pp)
        ph = ((tt - tmid + 0.25 * per) / per % 1) - 0.25
        si = np.argsort(ph)
        self.phase_upsample = ph[si]
        self.transit_upsample = tr[si]

    def phase(self, t=None):
        p = self.parameters
        t = self.time if t is None else t
        return ((np.asarray(t, float) - p["tmid"] + 0.25 * p["per"]) / p["per"] % 1) - 0.25

    def plot_bestfit(self, title="", figsize=(8, 6)):
        import matplotlib.pyplot as plt
        ph = self.phase()
        si = np.argsort(ph)
        detr = self.data / (self.parameters["a1"]
                            * np.exp(self.parameters["a2"] * self.airmass))
        fig, axs = plt.subplots(2, 1, figsize=figsize, sharex=True,
                                gridspec_kw={"height_ratios": [3, 1]})
        axs[0].errorbar(ph, detr, yerr=self.dataerr, fmt=".", alpha=0.5,
                        color="0.5", label="data (detrended)")
        axs[0].plot(self.phase_upsample, self.transit_upsample, "r-", lw=2, label="best fit")
        axs[0].set_ylabel("Relative flux")
        axs[0].legend(loc="best", fontsize=8)
        axs[0].set_title(title)
        axs[0].grid(True, ls="--", alpha=0.4)
        axs[1].errorbar(ph, self.residuals, yerr=self.dataerr, fmt=".", alpha=0.5, color="0.5")
        axs[1].axhline(0, color="r", lw=1)
        axs[1].set_ylabel("Resid.")
        axs[1].set_xlabel("Phase")
        axs[1].grid(True, ls="--", alpha=0.4)
        fig.tight_layout()
        return fig, axs

    def plot_triangle(self, figsize=None):
        import matplotlib.pyplot as plt
        names = self.free_names
        S = self.samples[:, [self.free_names.index(n) for n in names]]
        nd = len(names)
        figsize = figsize or (2.2 * nd, 2.2 * nd)
        fig, axes = plt.subplots(nd, nd, figsize=figsize)
        axes = np.atleast_2d(axes)
        for i in range(nd):
            for j in range(nd):
                ax = axes[i, j]
                if j > i:
                    ax.axis("off"); continue
                if i == j:
                    ax.hist(S[:, i], bins=40, color="0.5")
                    q = np.percentile(S[:, i], [16, 50, 84])
                    for qq in q:
                        ax.axvline(qq, color="r", ls="--", lw=0.8)
                    ax.set_title(f"{names[i]}={q[1]:.4g}", fontsize=8)
                    ax.set_yticks([])
                else:
                    ax.hist2d(S[:, j], S[:, i], bins=40, cmap="Greys")
                if i == nd - 1:
                    ax.set_xlabel(names[j], fontsize=8)
                else:
                    ax.set_xticklabels([])
                if j == 0 and i > 0:
                    ax.set_ylabel(names[i], fontsize=8)
                else:
                    ax.set_yticklabels([])
                ax.tick_params(labelsize=6)
        fig.tight_layout()
        return fig


def lc_fitter(time, flux, fluxerr, airmass, prior, bounds, mode="ns", verbose=False,
              nwalkers=None, nsteps=2000, nburn=1000, nr=200):
    """exotic lc_fitter 호환. prior 의 u0,u1 을 quadratic LD(u1,u2)로 사용.
    자유변수 = bounds 키 ∪ {a1, a2}. 나머지는 prior 로 고정."""
    time = np.asarray(time, float)
    flux = np.asarray(flux, float)
    fluxerr = np.asarray(fluxerr, float)
    airmass = np.asarray(airmass, float)

    fixed = dict(per=float(prior["per"]), ars=float(prior["ars"]), inc=float(prior["inc"]),
                 ecc=float(prior.get("ecc", 0.0)), omega=float(prior.get("omega", 0.0)),
                 rprs=float(prior["rprs"]), tmid=float(prior["tmid"]),
                 u1=float(prior.get("u0", 0.3)), u2=float(prior.get("u1", 0.3)),
                 a1=float(prior.get("a1", 1.0)), a2=float(prior.get("a2", 0.0)))
    fixed["a1"] = float(np.nanmedian(flux)) if np.isfinite(np.nanmedian(flux)) else 1.0

    med = fixed["a1"] if fixed["a1"] > 0 else 1.0
    lo_hi = dict(bounds)
    lo_hi.setdefault("a1", [0.5 * med, 1.5 * med])
    lo_hi.setdefault("a2", [-1.0, 1.0])
    free_names = list(dict.fromkeys(list(bounds.keys()) + ["a1", "a2"]))
    lo = np.array([lo_hi[n][0] for n in free_names])
    hi = np.array([lo_hi[n][1] for n in free_names])

    def build_p(theta):
        p = dict(fixed)
        for n, val in zip(free_names, theta):
            p[n] = val
        return p

    x0 = np.array([min(max(fixed[n], lo[i]), hi[i]) for i, n in enumerate(free_names)])

    # --- (a) LM 초기 적합 ---
    def resid(theta):
        p = build_p(theta)
        return (transit_model(time, airmass, p, nr=nr) - flux) / fluxerr
    try:
        sol = least_squares(resid, x0, bounds=(lo, hi), method="trf", max_nfev=2000)
        x0 = sol.x
    except Exception:
        pass

    if mode == "lm":
        # 공분산 기반 오차
        p = build_p(x0)
        params = dict(fixed); params.update({n: x0[i] for i, n in enumerate(free_names)})
        try:
            J = sol.jac
            dof = max(1, len(flux) - len(x0))
            chi2 = np.sum(resid(x0) ** 2)
            cov = np.linalg.pinv(J.T @ J) * (chi2 / dof)
            perr = np.sqrt(np.clip(np.diag(cov), 0, None))
        except Exception:
            perr = np.zeros(len(x0))
        errors = {n: 0.0 for n in fixed}
        quantiles = {}
        for i, n in enumerate(free_names):
            errors[n] = float(perr[i])
            quantiles[n] = [float(x0[i] - perr[i]), float(x0[i]), float(x0[i] + perr[i])]
        samples = x0[None, :]
        return LCFitter(time, flux, fluxerr, airmass, params, errors, quantiles,
                        samples, free_names)

    # --- (b) native MCMC ---
    def log_prob(theta):
        if np.any(theta < lo) or np.any(theta > hi):
            return -np.inf
        p = build_p(theta)
        m = transit_model(time, airmass, p, nr=nr)
        if not np.all(np.isfinite(m)):
            return -np.inf
        return -0.5 * np.sum(((m - flux) / fluxerr) ** 2)

    ndim = len(free_names)
    nw = nwalkers or max(2 * ndim + 2, 16)
    rng = np.random.default_rng(0)
    span = np.maximum((hi - lo) * 1e-3, 1e-6)
    p0 = x0[None, :] + span[None, :] * rng.standard_normal((nw, ndim))
    p0 = np.clip(p0, lo, hi)

    samples = _run_mcmc(log_prob, p0, nw, nsteps, nburn)

    q = np.percentile(samples, [16, 50, 84], axis=0)
    params = dict(fixed)
    errors = {n: 0.0 for n in fixed}
    quantiles = {}
    for i, n in enumerate(free_names):
        params[n] = float(q[1, i])
        errors[n] = float((q[2, i] - q[0, i]) / 2.0)
        quantiles[n] = [float(q[0, i]), float(q[1, i]), float(q[2, i])]
    return LCFitter(time, flux, fluxerr, airmass, params, errors, quantiles,
                    samples, free_names)
