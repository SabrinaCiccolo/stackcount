"""Figures of the README from results/ and the validation scenes. Run: .venv/bin/python src/figures.py -> figures/*.png"""

import csv
import json
import os
import zlib

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pybullet as pb
from matplotlib.collections import PolyCollection
from scipy.spatial import ConvexHull, HalfspaceIntersection
from scipy.spatial.transform import Rotation

import interlock
import pour
import silhouettes as sh
from solidity import RES, phi_model

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VAL = os.path.join(HERE, "data", "synth_val", "scenes_val")
FIG = os.path.join(HERE, "figures")
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, GREY = "#257de0", "#f47230", "#9c9c9c"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})


def load_mesh(scene):
    z = np.load(os.path.join(VAL, scene, scene + ".npz"))
    V = z["vertices"].astype(float)
    V = V - V.mean(0)
    V = V @ np.linalg.eigh(np.cov(V.T))[1][:, ::-1]          # longest axis along x, shortest along z
    return V / (V.max(0) - V.min(0)).max(), z["faces"]


def view(elev=25, azim=-60):
    return Rotation.from_euler("zx", [azim, -(90 - elev)], degrees=True).as_matrix()


def draw(ax, parts, R):
    """Painter's algorithm: parts = [(V, F, rgb, alpha, edge)], faces of all parts sorted back to front."""
    polys, cols, depth, edges = [], [], [], []
    light = np.array([0.4, -0.3, 0.87])
    for V, F, rgb, alpha, edge in parts:
        P = V @ R.T
        T = P[F]
        n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
        n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
        shade = 0.35 + 0.65 * np.abs(n @ light)
        c = np.clip(np.array(matplotlib.colors.to_rgb(rgb))[None] * shade[:, None], 0, 1)
        polys += list(T[:, :, :2])
        cols += [(*x, alpha) for x in c]
        depth += list(T[:, :, 2].mean(1))
        edges += [edge] * len(F)
    o = np.argsort(depth)
    ax.add_collection(PolyCollection([polys[i] for i in o], facecolors=[cols[i] for i in o],
                                     edgecolors=[edges[i] for i in o], linewidths=0.4))
    allp = np.concatenate(polys)
    lo, hi = allp.min(0), allp.max(0)
    m, r = (lo + hi) / 2, (hi - lo).max() / 2 * 1.08
    ax.set_xlim(m[0] - r, m[0] + r)
    ax.set_ylim(m[1] - r, m[1] + r)
    ax.set_aspect("equal")
    ax.axis("off")


def hull_edges(V, R, ax, color=INK2):
    """Edges of the convex hull between faces that are not coplanar, as a wireframe."""
    h = ConvexHull(V)
    seen = {}
    for i, f in enumerate(h.simplices):
        for a, b in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0])):
            seen.setdefault((min(a, b), max(a, b)), []).append(i)
    P = V @ R.T
    for (a, b), fs in seen.items():
        if len(fs) == 2 and h.equations[fs[0], :3] @ h.equations[fs[1], :3] < 0.98:
            ax.plot(P[[a, b], 0], P[[a, b], 1], color=color, lw=0.6, alpha=0.8)


def hull_mesh(V):
    return V, ConvexHull(V).simplices


def fig_dataset():
    rows = {r["scene"]: r for r in csv.DictReader(open(os.path.join(RES, "shapes_val.csv")))}
    scenes = ["00000090_0", "00000049_0", "00000004_0", "00000057_0"]
    fig, axes = plt.subplots(2, 4, figsize=(10, 5.4), gridspec_kw=dict(hspace=0.12, wspace=0.05))
    for j, sc in enumerate(scenes):
        r = {k: float(rows[sc][k]) for k in ("gamma", "solidity", "phi")}
        img = cv2.cvtColor(cv2.imread(os.path.join(VAL, sc, "images", "RGB0000.jpg")), cv2.COLOR_BGR2RGB)
        axes[0, j].imshow(img)
        axes[0, j].axis("off")
        axes[0, j].set_title(f"γ = {r['gamma']:.2f}", color=INK, fontsize=10)
        V, F = load_mesh(sc)
        draw(axes[1, j], [(V, F, BLUE, 1.0, "none"), (*hull_mesh(V), GREY, 0.15, "none")], view())
        hull_edges(V, view(), axes[1, j])
        axes[1, j].text(0.5, -0.06, f"s = {r['solidity']:.2f}   φ = {r['phi']:.2f}", transform=axes[1, j].transAxes,
                        ha="center", va="top", color=INK, fontsize=10)
    fig.savefig(os.path.join(FIG, "dataset.png"), dpi=150, bbox_inches="tight")


def style(ax):
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def fig_packing():
    d = pd.read_csv(os.path.join(RES, "shapes_part2.csv"))
    d = d[d.success]
    m = json.load(open(os.path.join(RES, "aspect_model.json")))
    t = json.load(open(os.path.join(RES, "test_part2.json")))
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), gridspec_kw=dict(wspace=0.3))
    ax = axes[0]
    bins = np.linspace(0, 0.8, 41)
    ax.hist(d.gamma, bins, color=GREY, alpha=0.7, label="γ, material")
    ax.hist(d.phi, bins, color=BLUE, alpha=0.8, label="φ, convex hulls")
    ax.set_xlabel("fraction of the stack volume")
    ax.set_ylabel("shapes")
    ax.legend(frameon=False)
    ax.set_title(f"CV of γ {t['cv_gamma']:.2f}, of φ {t['cv_phi']:.2f}", loc="left", color=INK)
    ax = axes[1]
    ax.scatter(d.aspect, d.phi, s=4, color=BLUE, alpha=0.3, lw=0)
    A = np.logspace(0, np.log10(d.aspect.max()), 200)
    ax.plot(A, phi_model(A, m["phi0"], m["k"], m["beta"]), color=INK, lw=1.5)
    ax.set_xscale("log")
    ax.set_xlabel("aspect ratio A of the hull")
    ax.set_ylabel("φ")
    ax.set_ylim(0.1, 0.7)
    ax.set_title("φ against A, curve fitted on Part1", loc="left", color=INK)
    ax = axes[2]
    s = d.solidity.to_numpy()
    for e, col, lab, k in ((0.509 * s, GREY, "constant φ = 0.509", "constant"),
                           (s * phi_model(d.aspect.to_numpy(), m["phi0"], m["k"], m["beta"]), BLUE, "φ from A", "aspect")):
        err = np.sort(np.abs(e / d.gamma.to_numpy() - 1)) * 100
        ax.plot(err, np.arange(1, len(err) + 1) / len(err), color=col, lw=2,
                label=f"{lab}: p90 {t[k]['count_err_p90'] * 100:.1f}%")
    ax.axhline(0.9, color=INK2, lw=0.6, ls=":")
    ax.set_xlim(0, 60)
    ax.set_xlabel("count error |N̂/N − 1| (%)")
    ax.set_ylabel("fraction of shapes")
    ax.legend(frameon=False, loc="lower right")
    ax.set_title("count error on Part2", loc="left", color=INK)
    for ax in axes:
        style(ax)
    fig.savefig(os.path.join(FIG, "packing.png"), dpi=150, bbox_inches="tight")


def carved(scene, k):
    """Object resting on the table and the intersection of its k silhouette cones (as in silhouettes.shape)."""
    z = np.load(os.path.join(VAL, scene, scene + ".npz"))
    V, F = z["vertices"].astype(float), z["faces"]
    V = V / (V.max(0) - V.min(0)).max()
    V = V @ sh.stable_pose(V, F).T
    V = V @ Rotation.from_euler("z", np.random.default_rng(zlib.crc32(scene.encode())).uniform(0, 2 * np.pi)).as_matrix().T
    V[:, 2] -= V[:, 2].min()
    h = ConvexHull(V)
    Vh, c = V[h.vertices], V[h.vertices].mean(0)
    r = np.linalg.norm(Vh - c, axis=1).max()
    H = np.vstack([[[0, 0, -1.0, 0]]] + [sh.cone_halfspaces(Vh, c, d, r) for d in sh.cameras(k)])
    P = HalfspaceIntersection(H, c).intersections
    return V, F, P, h.volume


def fig_silhouettes():
    sc = "00000057_0"
    t = json.load(open(os.path.join(RES, "silhouettes_test_part2.json")))
    fig = plt.figure(figsize=(11, 3.4))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.25], wspace=0.3)
    R = view(30, -50)
    for j, k in enumerate((4, 16)):
        ax = fig.add_subplot(gs[j])
        V, F, P, vh = carved(sc, k)
        draw(ax, [(V, F, BLUE, 1.0, "none"), (*hull_mesh(P), GREY, 0.15, "none")], R)
        hull_edges(P, R, ax)
        ax.set_title(f"{k} views", color=INK)
    ax = fig.add_subplot(gs[2])
    K = [int(k) for k in t["by_k"]]
    for i, (lab, col) in enumerate((("median", BLUE), ("90th percentile", ORANGE))):
        ax.plot(K, [t["by_k"][str(k)]["count_err"][i] * 100 for k in K], "o-", color=col, lw=2, ms=6,
                mec="white", label=f"{lab}, from silhouettes")
        ax.axhline(t["count_err_mesh"][i] * 100, color=col, lw=1, ls="--")
    ax.text(32, t["count_err_mesh"][1] * 100 + 0.4, "from the mesh", ha="right", va="bottom", color=INK2, fontsize=8)
    ax.set_xscale("log", base=2)
    ax.set_xticks(K, [str(k) for k in K])
    ax.set_ylim(0, 20)
    ax.set_xlabel("views K")
    ax.set_ylabel("count error on Part2 (%)")
    ax.legend(frameon=False, loc="lower left")
    style(ax)
    fig.savefig(os.path.join(FIG, "silhouettes.png"), dpi=150, bbox_inches="tight")


def interlocked_pose(scene, n=20000):
    """A relative pose of two copies whose hulls overlap while their V-HACD compounds do not touch, the closest one."""
    if not os.path.exists(os.path.join(pour.GEN, scene, "vhacd_1000000.obj")):
        pour.prepare(os.path.join(VAL, scene), 1_000_000)
    f = interlock.shape_files(scene)
    rng = np.random.default_rng(0)
    cid = pb.connect(pb.DIRECT)
    body = lambda k: [pb.createMultiBody(0, pb.createCollisionShape(pb.GEOM_MESH, fileName=f[k], physicsClientId=cid),
                                         physicsClientId=cid) for _ in range(2)]
    hull, dec = body("hull"), body("dec")
    r = np.linalg.norm(interlock.obj_vertices(f["hull"]), axis=1).max()
    best = None
    for _ in range(n):
        q = rng.normal(size=4)
        q /= np.linalg.norm(q)
        t = rng.uniform(-r, r, 3)
        if best is not None and np.linalg.norm(t) >= best[0]:
            continue
        pb.resetBasePositionAndOrientation(hull[1], t.tolist(), q.tolist(), physicsClientId=cid)
        pb.resetBasePositionAndOrientation(dec[1], t.tolist(), q.tolist(), physicsClientId=cid)
        if pb.getClosestPoints(hull[0], hull[1], 0.0, physicsClientId=cid) and \
                not pb.getClosestPoints(dec[0], dec[1], 0.002, physicsClientId=cid):
            best = (np.linalg.norm(t), t, q)
    pb.disconnect(cid)
    V = interlock.obj_vertices(f["mesh"])
    F = np.array([[int(x.split("/")[0]) - 1 for x in l.split()[1:4]] for l in open(f["mesh"]) if l.startswith("f ")])
    return V, F, Rotation.from_quat(best[2]).as_matrix(), best[1]


def fig_interlock():
    t = pd.read_csv(os.path.join(RES, "interlock.csv"), index_col=0)
    j = json.load(open(os.path.join(RES, "interlock.json")))
    fig = plt.figure(figsize=(10, 4))
    gs = fig.add_gridspec(1, 2, width_ratios=[1, 1.3], wspace=0.2)
    ax = fig.add_subplot(gs[0])
    V, F, Rq, tq = interlocked_pose("00000004_0")
    V2 = V @ Rq.T + tq
    R = view(35, -40)
    draw(ax, [(V, F, BLUE, 1.0, "none"), (V2, F, ORANGE, 1.0, "none"),
              (*hull_mesh(V), BLUE, 0.12, "none"), (*hull_mesh(V2), ORANGE, 0.12, "none")], R)
    ax.set_title("hulls overlap, objects do not", color=INK)
    ax = fig.add_subplot(gs[1])
    lim = [0.88, 1.85]
    ax.plot(lim, lim, color=GREY, lw=1, ls="--")
    for sel, col, lab in ((~t.convex, INK, "non-convex"), (t.convex, GREY, "convex")):
        s = t[sel]
        ax.errorbar(s.R, s.g, xerr=[s.R - s.R_lo, s.R_hi - s.R], fmt="o", ms=6, color=col, mec="white", mew=1,
                    elinewidth=1, label=lab)
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("pair ratio R = overlaps of two hulls / overlaps of two objects")
    ax.set_ylabel("gain g = φ true shapes / φ hulls")
    rho = j["nonconvex"]["R"]
    ax.set_title(f"Spearman {rho['rho']:+.2f} on the {rho['n']} non-convex shapes", loc="left", color=INK)
    ax.legend(frameon=False, loc="upper left")
    style(ax)
    fig.savefig(os.path.join(FIG, "interlock.png"), dpi=150, bbox_inches="tight")


if __name__ == "__main__":
    os.makedirs(FIG, exist_ok=True)
    fig_dataset()
    fig_packing()
    fig_silhouettes()
    fig_interlock()
