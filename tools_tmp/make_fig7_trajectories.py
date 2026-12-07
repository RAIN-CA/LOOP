"""Fig.7 qualitative trajectories from dense V8 dumps (NUM_ENVS=1, DUMP_EVERY=1).
Usage: python make_fig7_trajectories.py <out.pdf> <dump16> <dump17> <dump18> [--pick 0,0,0] [--list]"""
import glob, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

R_ROBOT, GOAL_DX = 0.30, 6.5
LABEL = {16: "diagonal crosser (in-dist.)", 17: "head-on approacher (OOD)", 18: "curved crosser (OOD)"}


def load_episodes(dump_dir):
    fs = sorted(glob.glob(dump_dir + "/v8_dump_*.npz"), key=lambda f: int(np.load(f)["step"]))
    eps, cur, last_len = [], [], -1
    for f in fs:
        d = np.load(f); el = int(d["episode_len"][0])
        if el < last_len and cur:
            eps.append(cur); cur = []
        last_len = el
        rx, ry, yaw = [float(v) for v in d["root_xy_yaw"][0]]
        c, s = np.cos(yaw), np.sin(yaw); cb = d["centers_b"][0]; ok = d["centers_valid"][0].astype(bool)
        cw = np.stack([rx + c * cb[:, 0] - s * cb[:, 1], ry + s * cb[:, 0] + c * cb[:, 1]], 1)
        cur.append(dict(t=el * 0.02, rx=rx, ry=ry, yaw=yaw, cw=cw, ok=ok, radii=d["radii"], scn=int(d["scenario"][0])))
    if cur:
        eps.append(cur)
    out = []
    for e in eps:
        if len(e) < 25:
            continue
        r = np.array([[q["rx"], q["ry"]] for q in e]); o = np.array([q["cw"][0] for q in e])
        ok0 = np.array([q["ok"][0] for q in e])
        sep = np.hypot(*(r - o).T); sep[~ok0] = np.inf; dmin = float(sep.min())
        col = dmin < float(e[0]["radii"][0]) + R_ROBOT
        succ = (not col) and (r[-1, 0] - r[0, 0] >= GOAL_DX)
        k = int(np.argmin(sep)); vo = o[min(k + 5, len(o) - 1)] - o[max(k - 5, 0)]
        side = "front" if float(np.dot(r[k] - o[k], vo)) > 0 else "behind"
        out.append(dict(frames=e, robot=r, obst=o, ok=ok0, dmin=dmin, side=side,
                        outcome="collision" if col else ("success" if succ else "other"), scn=e[0]["scn"]))
    return out


def draw(ax, ep):
    r, o, ok = ep["robot"], ep["obst"], ep["ok"]; t = np.array([q["t"] for q in ep["frames"]]); f0 = ep["frames"][0]
    for j in range(1, f0["cw"].shape[0]):
        if f0["ok"][j]:
            ax.add_patch(Circle(f0["cw"][j], float(f0["radii"][j]), color="#bdbdbd", ec="#8a8a8a", lw=0.6))
    sc = ax.scatter(r[:, 0], r[:, 1], c=t, cmap="Greens", s=10, zorder=3)
    ax.plot(o[ok, 0], o[ok, 1], "-", color="#ed731a", lw=1.4, zorder=2)
    idx = np.where(ok)[0]                                   # direction arrows along the obstacle path every ~0.8 s
    for a0 in idx[::40]:
        a1 = min(a0 + 6, idx[-1])
        if ok[a1] and np.hypot(*(o[a1] - o[a0])) > 0.05:
            ax.annotate("", xy=o[a1], xytext=o[a0], arrowprops=dict(arrowstyle="-|>", color="#ed731a", lw=1.2, mutation_scale=9), zorder=5)
    kx = int(np.argmin(np.abs(r[:, 0] - o[int(np.argmin(np.where(ok, np.abs(o[:, 1] - r[0, 1]), np.inf))), 0])))
    if ok[kx]:                                              # obstacle position at the moment the robot crosses its path
        ax.add_patch(Circle(o[kx], float(f0["radii"][0]), color="#ed731a", alpha=0.85, zorder=4))
        ax.text(o[kx, 0], o[kx, 1] + 0.55, "obstacle when\nrobot crosses", fontsize=7, ha="center", color="#b3540e")
    for k in range(0, len(t), 25):
        if ok[k]:
            ax.add_patch(Circle(o[k], float(f0["radii"][0]), fill=False, ec="#ed731a", lw=0.6, alpha=0.6))
        ax.plot(r[k, 0], r[k, 1], marker=(3, 0, np.degrees(ep["frames"][k]["yaw"]) - 90), ms=9, color="#1b5e20", zorder=4)
    ax.plot(r[0, 0], r[0, 1], "ko", ms=4); ax.text(r[0, 0], r[0, 1] - 0.5, "start", fontsize=7.5, ha="center")
    ax.plot(r[0, 0] + 8.0, r[0, 1], "k*", ms=8); ax.text(r[0, 0] + 8.0, r[0, 1] - 0.5, "goal", fontsize=7.5, ha="center")
    k = int(np.argmin(np.where(ok, np.hypot(*(r - o).T), np.inf)))
    ax.plot([r[k, 0], o[k, 0]], [r[k, 1], o[k, 1]], ":", color="#c62828", lw=1)
    ax.text(0.02, 0.97, "%s\nmin. separation %.2f m at t=%.1f s\n%s" % (LABEL.get(ep["scn"], "scn%d" % ep["scn"]), ep["dmin"], t[k], ep["outcome"] + ", passes " + ep["side"]),
            transform=ax.transAxes, fontsize=8, va="top")
    ax.set_aspect("equal"); ax.set_xlim(r[0, 0] - 1.5, r[0, 0] + 9.5); ax.set_ylim(r[0, 1] - 4.2, r[0, 1] + 4.2)
    ax.grid(alpha=0.2); ax.set_xticks([]); ax.set_yticks([])
    return sc


def main():
    a = sys.argv; out = a[1]; dirs = a[2:5]
    pick = [int(x) for x in a[a.index("--pick") + 1].split(",")] if "--pick" in a else None
    allep = [load_episodes(d) for d in dirs]
    if "--list" in a:
        for d, eps in zip(dirs, allep):
            print("==", d)
            for i, e in enumerate(eps):
                print("  [%d] scn%d %-9s %-6s dmin=%.2f steps=%d" % (i, e["scn"], e["outcome"], e["side"], e["dmin"], len(e["frames"])))
        return
    fig, axs = plt.subplots(1, 3, figsize=(10.8, 3.9))
    for j, (ax, eps) in enumerate(zip(axs, allep)):
        want = a[a.index("--side") + 1].split(",")[j] if "--side" in a else "any"
        cands = [i for i, e in enumerate(eps) if e["outcome"] == "success" and (want == "any" or e["side"] == want)] or [i for i, e in enumerate(eps) if e["outcome"] == "success"] or list(range(len(eps)))
        i = pick[j] if pick else min(cands, key=lambda i: eps[i]["dmin"])
        sc = draw(ax, eps[i])
    cb = fig.colorbar(sc, ax=axs, fraction=0.02, pad=0.01); cb.set_label("time (s)", fontsize=7); cb.ax.tick_params(labelsize=6)
    fig.savefig(out, bbox_inches="tight"); print("[fig7] ->", out)


if __name__ == "__main__":
    main()
