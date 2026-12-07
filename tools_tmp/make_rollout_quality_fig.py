"""Fig.6 rollout quality from FigCam shots. Usage: python make_rollout_quality_fig.py <out.pdf> <example_shot.npz> <shots_dir_scn16> <shots_dir_scn17>"""
import glob, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap as LSC
from matplotlib.patches import RegularPolygon

BLUE = LSC.from_list("b", [(1, 1, 1, 0), (0.12, 0.35, 0.75, 1)]); ORNG = LSC.from_list("o", [(1, 1, 1, 0), (0.93, 0.45, 0.10, 1)])
GREY = LSC.from_list("g", [(1, 1, 1, 0), (0.25, 0.25, 0.25, 1)]); H = (8.0 / 31.0) / 2.0; EXT = (-4 - H, 4 + H, -4 - H, 4 + H)


def errors(shots_dir):
    pe, ce = [], []
    for f in sorted(glob.glob(shots_dir + "/shot_*.npz")):
        d = np.load(f); C = d["C"].reshape(32, 32); P = d["P"].reshape(5, 32, 32); T = d["T"].reshape(5, 32, 32)
        mask = (T > 0.05) | (P > 0.05) | (C[None] > 0.05)
        pe.append([np.abs(P[k] - T[k])[mask[k]].mean() for k in range(5)])
        ce.append([np.abs(C - T[k])[mask[k]].mean() for k in range(5)])
    return np.array(pe), np.array(ce)


def panel(ax, m, cmap, title):
    ax.imshow(m, origin="lower", cmap=cmap, vmin=0, vmax=1, extent=EXT, interpolation="nearest")
    ax.add_patch(RegularPolygon((0, 0), 3, radius=0.28, orientation=-np.pi / 2, color="k"))
    ax.set_xlim(EXT[0], EXT[1]); ax.set_ylim(EXT[2], EXT[3]); ax.set_xticks([]); ax.set_yticks([]); ax.set_title(title, fontsize=8)


out, ex = sys.argv[1], sys.argv[2]
fig = plt.figure(figsize=(7.2, 2.6)); gs = fig.add_gridspec(1, 5, width_ratios=[2.2, 1, 1, 1, 1], wspace=0.15)
ax = fig.add_subplot(gs[0, 0]); hz = 0.2 * np.arange(1, 6)
for sd, lab, col in ((sys.argv[3], "diagonal (in-dist.)", "#2e7d32"), (sys.argv[4], "head-on (OOD)", "#c62828")):
    pe, ce = errors(sd)
    if len(pe) == 0: continue
    ax.plot(hz, pe.mean(0), "-o", color=col, ms=4, label=f"rollout, {lab} (n={len(pe)})")
    ax.fill_between(hz, pe.mean(0) - pe.std(0), pe.mean(0) + pe.std(0), color=col, alpha=0.15, lw=0)
    ax.plot(hz, ce.mean(0), "--", color=col, lw=1.2, label=f"persistence, {lab}")
ax.set_xlabel("horizon (s)", fontsize=8); ax.set_ylabel("mean abs. error in occupied cells", fontsize=8); ax.grid(alpha=0.25); ax.legend(fontsize=6)
d = np.load(ex); C = d["C"].reshape(32, 32); P = d["P"].reshape(5, 32, 32); T = d["T"].reshape(5, 32, 32)
panel(fig.add_subplot(gs[0, 1]), C, GREY, "observed t")
panel(fig.add_subplot(gs[0, 2]), P[2], BLUE, "predicted t+0.6 s"); panel(fig.add_subplot(gs[0, 3]), P[4], BLUE, "predicted t+1.0 s")
panel(fig.add_subplot(gs[0, 4]), T[4], ORNG, "ground truth t+1.0 s")
fig.savefig(out, bbox_inches="tight"); print("[fig6] ->", out)
