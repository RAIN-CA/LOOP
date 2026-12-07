"""Render FigCam shot_*.npz -> photo | observed C | predicted P k=1..5 | ground truth T k=1..5"""
import glob, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap as LSC
from matplotlib.patches import RegularPolygon

BLUE = LSC.from_list("b", [(1, 1, 1, 0), (0.12, 0.35, 0.75, 1)])
ORNG = LSC.from_list("o", [(1, 1, 1, 0), (0.93, 0.45, 0.10, 1)])
GREY = LSC.from_list("g", [(1, 1, 1, 0), (0.25, 0.25, 0.25, 1)])
H = (8.0 / 31.0) / 2.0
EXT = (-4.0 - H, 4.0 + H, -4.0 - H, 4.0 + H)


def draw(ax, m, cmap, title):
    ax.imshow(m.reshape(32, 32), origin="lower", cmap=cmap, vmin=0, vmax=1, extent=EXT,
              interpolation="nearest")
    ax.add_patch(RegularPolygon((0, 0), 3, radius=0.28, orientation=-np.pi / 2, color="k"))
    ax.set_xlim(EXT[0], EXT[1]); ax.set_ylim(EXT[2], EXT[3])
    ax.set_xticks([]); ax.set_yticks([]); ax.set_title(title, fontsize=8)


def main(shot_dir, out):
    os.makedirs(out, exist_ok=True)
    for f in sorted(glob.glob(os.path.join(shot_dir, "shot_*.npz"))):
        d = np.load(f); K = d["P"].shape[0]
        fig, axs = plt.subplots(3, K + 1, figsize=(2.0 * (K + 1), 6.2))
        axs[0, 0].imshow(d["PHOTOS"][0][..., :3].astype(np.uint8)); axs[0, 0].axis("off")
        axs[0, 0].set_title("scene (camera)", fontsize=8)
        draw(axs[0, 1], d["C"], GREY, "observed t")
        for k in range(2, K + 1): axs[0, k].axis("off")
        axs[1, 0].axis("off"); axs[2, 0].axis("off")
        T = d["T"].reshape(K, -1)
        for k in range(K):
            draw(axs[1, k + 1], d["P"][k], BLUE, "predicted t+%.1fs" % (0.2 * (k + 1)))
            draw(axs[2, k + 1], T[k], ORNG, "ground truth t+%.1fs" % (0.2 * (k + 1)))
        fig.suptitle(os.path.basename(f), fontsize=8); fig.tight_layout()
        fig.savefig(os.path.join(out, os.path.basename(f)[:-4] + "_panel.png"), dpi=140)
        plt.close(fig)
    print("[render_shots] ->", out)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
