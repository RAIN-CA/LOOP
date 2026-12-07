"""Export clean Fig.1 assets from FigCam shots. Usage: python export_fig1_assets.py <out_root> <shot.npz> [<shot.npz> ...]"""
import json, os, sys
import numpy as np
from PIL import Image
from matplotlib import cm
from matplotlib.colors import LinearSegmentedColormap as LSC

CM = {"obs": LSC.from_list("g", [(1, 1, 1, 0), (0.25, 0.25, 0.25, 1)]),
      "pred": LSC.from_list("b", [(1, 1, 1, 0), (0.12, 0.35, 0.75, 1)]),
      "gt": LSC.from_list("o", [(1, 1, 1, 0), (0.93, 0.45, 0.10, 1)])}
YY, XX = np.meshgrid(np.linspace(-4, 4, 32), np.linspace(-4, 4, 32), indexing="ij")
FRONT = (XX > 0.2) & (XX < 1.4) & (np.abs(YY) < 0.6)


def save_map(m, kind, path, size=512):
    rgba = (CM[kind](np.clip(m, 0, 1)) * 255).astype(np.uint8)      # white -> alpha 0
    img = Image.fromarray(rgba, "RGBA").transpose(Image.FLIP_TOP_BOTTOM)  # row 0 = -y at bottom
    img.resize((size, size), Image.NEAREST).save(path)


def centroid(m):
    w = np.clip(m, 0, None); s = w.sum()
    return [float((w * XX).sum() / s), float((w * YY).sum() / s)] if s > 1e-6 else None


def main():
    root = sys.argv[1]; os.makedirs(root, exist_ok=True)
    for f in sys.argv[2:]:
        d = np.load(f); name = os.path.basename(f)[:-4]
        out = os.path.join(root, name); os.makedirs(out, exist_ok=True)
        C = d["C"].reshape(32, 32); P = d["P"].reshape(5, 32, 32); T = d["T"].reshape(5, 32, 32)
        Image.fromarray(d["PHOTOS"][0][..., :3].astype(np.uint8)).save(os.path.join(out, "photo_t.png"))
        Image.fromarray(d["PHOTOS"][5][..., :3].astype(np.uint8)).save(os.path.join(out, "photo_t_plus.png"))
        save_map(C, "obs", os.path.join(out, "obs_bev.png"))
        for k in range(5):
            save_map(P[k], "pred", os.path.join(out, "pred_k%d.png" % (k + 1)))
            save_map(T[k], "gt", os.path.join(out, "gt_k%d.png" % (k + 1)))
        meta = {"shot": name, "frame": "robot-centred, +x = robot heading (image right), +y = left, window +-4 m, 32x32",
                "horizon_s": [0.2 * (k + 1) for k in range(5)],
                "front_mass_pred": [float((P[k] * FRONT).sum()) for k in range(5)],
                "front_mass_gt": [float((T[k] * FRONT).sum()) for k in range(5)],
                "collision_course_pred_k": [k + 1 for k in range(5) if (P[k] * FRONT).sum() > 0.25],
                "moving_obstacle_centroid_gt": {"k1": centroid(np.clip(T[0] - C, 0, None)),
                                                "k5": centroid(np.clip(T[4] - C, 0, None))},
                "colours": {"observed": "#404040", "predicted": "#1f59bf", "ground_truth": "#ed731a"}}
        json.dump(meta, open(os.path.join(out, "meta.json"), "w"), indent=2)
        print("[assets]", out, "collision_course_pred_k =", meta["collision_course_pred_k"])


if __name__ == "__main__":
    main()


def save_map_pdf(m, kind, path):
    """vector version: one filled rectangle per cell (crisp at any zoom), transparent background"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(2.0, 2.0)); fig.patch.set_alpha(0)
    ax.pcolormesh(np.arange(33), np.arange(33), np.clip(m, 0, 1), cmap=CM[kind], vmin=0, vmax=1, edgecolors="none", rasterized=False)
    ax.set_aspect("equal"); ax.axis("off"); fig.subplots_adjust(0, 0, 1, 1)
    fig.savefig(path, transparent=True); plt.close(fig)


if __name__ == "__main__" and "--pdf" in sys.argv:
    root = sys.argv[1]
    for f in [a for a in sys.argv[2:] if a.endswith(".npz")]:
        d = np.load(f); name = os.path.basename(f)[:-4]; out = os.path.join(root, name)
        C = d["C"].reshape(32, 32); P = d["P"].reshape(5, 32, 32); T = d["T"].reshape(5, 32, 32)
        save_map_pdf(C, "obs", os.path.join(out, "obs_bev.pdf"))
        for k in range(5):
            save_map_pdf(P[k], "pred", os.path.join(out, "pred_k%d.pdf" % (k + 1))); save_map_pdf(T[k], "gt", os.path.join(out, "gt_k%d.pdf" % (k + 1)))
        print("[assets-pdf]", out)
