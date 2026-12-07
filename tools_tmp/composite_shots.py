"""photo_A (t) ghosted onto crisp photo_B (t+1s): ghost = moved(A vs B) & not object(B). Usage: python composite_shots.py <dir> [alpha]"""
import glob, sys
import numpy as np
from PIL import Image, ImageFilter


def morph(mask, kind, r):
    im = Image.fromarray((mask * 255).astype(np.uint8))
    return np.array(im.filter(ImageFilter.MaxFilter(r) if kind == "dilate" else ImageFilter.MinFilter(r))) > 0


def objects(img):                      # colour-based, only used to PROTECT photo B's own objects
    x = img.astype(np.float32); mx, mn = x.max(2), x.min(2)
    obj = ((mx - mn) / np.maximum(mx, 1.0) > 0.30) | (mn > 185)
    return morph(morph(obj, "erode", 5), "dilate", 9)


alpha = float(sys.argv[2]) if len(sys.argv) > 2 else 0.45
for f in sorted(glob.glob(sys.argv[1] + "/shot_*.npz")):
    ph = np.load(f)["PHOTOS"]; A = ph[0][..., :3].astype(np.uint8); B = ph[5][..., :3].astype(np.uint8)
    Image.fromarray(A).save(f[:-4] + "_photoA_t0.png"); Image.fromarray(B).save(f[:-4] + "_photoB_t1s.png")
    moved = np.abs(A.astype(np.int16) - B.astype(np.int16)).max(2) > 25      # anything that changed between t and t+1s
    moved = morph(morph(moved, "dilate", 7), "erode", 7)                    # closing: fill holes inside the silhouette
    moved = morph(morph(moved, "erode", 3), "dilate", 3)                    # opening: drop isolated specks
    ghost = moved & ~objects(B)                                             # never paint over B's objects/arrows
    out = B.astype(np.float32); out[ghost] = alpha * A[ghost] + (1 - alpha) * out[ghost]
    Image.fromarray(out.astype(np.uint8)).save(f[:-4] + "_composite.png")
print("[composite] done, alpha=%.2f" % alpha)
