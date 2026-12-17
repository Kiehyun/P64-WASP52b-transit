# -*- coding: utf-8 -*-
"""Fig. 3 코너플롯을 저장된 MCMC 체인(results/rev1_analysis/chain_<date>.npz)에서 다시 그린다.
rev1_definitive_fit.py 의 corner_plot 과 같은 내용이되, 논문 조판 폭(0.49\\textwidth ≈ 86 mm)에서
틱·축 레이블이 읽히도록 그림 크기를 줄이고 글꼴을 키웠다(MCMC 재실행 없음).

사용: parks_EXOPlanet 파이썬으로 실행. 출력: images/fig_wasp52b_corner_<yyyymmdd>.pdf/.png
"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # <repo>/code
from paths import RESULTS_DIR, OUTPUT_DIR  # noqa: E402
# chains: output/rev1_analysis/ if re-run, else the stored paper chains in results/rev1_analysis/
# 체인: 재실행본(output/) 이 있으면 그것, 없으면 논문 저장본(results/)
RES = RESULTS_DIR / "rev1_analysis"
OUT = OUTPUT_DIR / "rev1_analysis"
IMAGES = OUTPUT_DIR / "figures"
IMAGES.mkdir(parents=True, exist_ok=True)

# rev1_definitive_fit.py 의 EPOCHS 와 동일한 기준시각(tmid_guess)·라벨
EPOCHS = {
    "2024-08-30": dict(tref=2460553.08663, label="WASP-52b UT 2024-08-30 (band-combined)"),
    "2024-09-27": dict(tref=2460581.08313, label="WASP-52b UT 2024-09-27 (band-combined)"),
}

# 조판 폭 86 mm(=3.4 in)에 맞춘 글꼴: figsize 5.2 in → 축소율 0.65 → 실효 크기 = 아래 값 × 0.65
FIG_IN = 5.2
FS_TICK, FS_LABEL, FS_RHO, FS_TITLE = 10, 13, 13, 13
FS_LABEL_TMID = 11  # 긴 T_mid 레이블만 한 단계 작게 → 이웃 R_p/R_s 레이블과 맞닿지 않음
XROT = 60  # a2 열의 6자리 틱(−0.025 등)이 45°에서 겹쳐 60°로


def corner_plot(chain, free_names, tref, label, path_stem):
    flat = chain.reshape(-1, chain.shape[-1]).copy()
    it = free_names.index("tmid")
    flat[:, it] = (flat[:, it] - tref) * 24.0 * 60.0  # 분 단위 offset
    labels = {"rprs": r"$R_{\rm p}/R_{\rm s}$",
              "tmid": rf"$T_{{\rm mid}}-{tref:.0f}$" + "\n(min)",
              "a1": r"$a_1$", "a2": r"$a_2$"}
    corr = np.corrcoef(flat, rowvar=False)
    nd = len(free_names)
    fig, axes = plt.subplots(nd, nd, figsize=(FIG_IN, FIG_IN))
    for i in range(nd):
        for j in range(nd):
            ax = axes[i, j]
            if j > i:
                ax.axis("off")
                ax.text(0.5, 0.5, rf"$\rho={corr[i, j]:+.2f}$",
                        transform=ax.transAxes, ha="center", va="center", fontsize=FS_RHO)
                continue
            if i == j:
                ax.hist(flat[:, i], bins=50, color="0.55", histtype="stepfilled")
                for qq in np.percentile(flat[:, i], [16, 50, 84]):
                    ax.axvline(qq, color="k", ls="--", lw=0.7)
                ax.set_yticks([])
            else:
                h, xe, ye = np.histogram2d(flat[:, j], flat[:, i], bins=45)
                hs = np.sort(h.ravel())[::-1]
                cs = np.cumsum(hs) / hs.sum()
                lv = sorted({hs[np.searchsorted(cs, f)] for f in (0.393, 0.865, 0.989)})
                xc, yc = 0.5 * (xe[:-1] + xe[1:]), 0.5 * (ye[:-1] + ye[1:])
                ax.hist2d(flat[:, j], flat[:, i], bins=45, cmap="Greys")
                if len(lv) >= 2:
                    ax.contour(xc, yc, h.T, levels=lv, colors="k", linewidths=0.6)
            ax.xaxis.set_major_locator(MaxNLocator(3, prune="both"))
            if i != j:
                ax.yaxis.set_major_locator(MaxNLocator(3, prune="both"))
            if i == nd - 1:
                ax.set_xlabel(labels[free_names[j]],
                              fontsize=FS_LABEL_TMID if free_names[j] == "tmid" else FS_LABEL)
                ax.tick_params(axis="x", labelsize=FS_TICK, rotation=XROT)
                # 회전 틱 라벨을 틱 위치에 오른쪽 끝으로 고정(anchor) → 열마다 틱 라벨 깊이가 들쭉날쭉하지 않음
                for t in ax.get_xticklabels():
                    t.set_ha("right")
                    t.set_rotation_mode("anchor")
            else:
                ax.set_xticklabels([])
            if j == 0 and i > 0:
                ax.set_ylabel(labels[free_names[i]],
                              fontsize=FS_LABEL_TMID if free_names[i] == "tmid" else FS_LABEL)
                ax.tick_params(axis="y", labelsize=FS_TICK)
            else:
                ax.set_yticklabels([])
            ax.tick_params(labelsize=FS_TICK, length=3, width=0.8)
    # 맨 아래 행의 x 레이블, 맨 왼쪽 열의 y 레이블을 각각 한 줄(같은 y / 같은 x)로 정렬
    # (틱 라벨 폭·높이가 열마다 달라 레이블 위치가 어긋나던 것을 바로잡음)
    fig.align_labels()
    fig.suptitle(label, y=0.995, fontsize=FS_TITLE)
    fig.tight_layout(rect=(0, 0, 1, 0.975))
    fig.savefig(f"{path_stem}.pdf")
    fig.savefig(f"{path_stem}.png", dpi=200)
    plt.close(fig)
    return corr


if __name__ == "__main__":
    for date, cfg in EPOCHS.items():
        z = np.load(OUT / f"chain_{date}.npz" if (OUT / f"chain_{date}.npz").exists() else RES / f"chain_{date}.npz")
        chain, names = z["chain"], [str(n) for n in z["names"]]
        stem = IMAGES / f"fig_wasp52b_corner_{date.replace('-', '')}"
        corr = corner_plot(chain, names, cfg["tref"], cfg["label"], str(stem))
        ir, ia2, it = names.index("rprs"), names.index("a2"), names.index("tmid")
        print(f"{date}: {stem.name}.pdf/.png  rho(rprs,a2)={corr[ir, ia2]:+.2f}  rho(rprs,tmid)={corr[ir, it]:+.2f}")
