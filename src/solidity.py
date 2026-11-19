"""Per shape: occupancy ratio gamma, solidity s, hull packing fraction phi = gamma / s and hull aspect ratio A.
  .venv/bin/python src/solidity.py data/synth_val/scenes_val --name val   -> results/shapes_val.csv
"""

import argparse
import csv
import json
import os

import numpy as np
from scipy.spatial import ConvexHull

RES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")


def mesh_volume(V, F):
    return abs(np.einsum("ij,ij->i", V[F[:, 0]], np.cross(V[F[:, 1]], V[F[:, 2]])).sum() / 6)


def hull_aspect(V):
    """Longest side / smallest width of the convex hull: the smallest width over the hull's face normals, then the
    minimum-area rectangle around the hull projected along that normal (a 10:1 rod, disk or plate all give 10)."""
    h = ConvexHull(V)
    P = V[h.vertices]
    normals = np.unique(np.round(h.equations[:, :3], 6), axis=0)
    proj = P @ normals.T
    widths = proj.max(0) - proj.min(0)
    n = normals[np.argmin(widths)]
    e3 = widths.min()
    u = np.cross(n, [1.0, 0, 0] if abs(n[0]) < 0.9 else [0, 1.0, 0])
    u /= np.linalg.norm(u)
    Q = P @ np.stack([u, np.cross(n, u)], 1)
    Q = Q[ConvexHull(Q).vertices]
    best = None
    for a, b in zip(Q, np.roll(Q, -1, 0)):           # rotating calipers: one rectangle side lies on a hull edge
        d = (b - a) / np.linalg.norm(b - a)
        x, y = Q @ d, Q @ np.array([-d[1], d[0]])
        sides = (x.max() - x.min(), y.max() - y.min())
        if best is None or sides[0] * sides[1] < best[0] * best[1]:
            best = sides
    return max(best) / e3


def shape_row(scene_dir):
    name = os.path.basename(scene_dir)
    sim = json.load(open(os.path.join(scene_dir, "simulation_results.json")))
    z = np.load(os.path.join(scene_dir, name + ".npz"))
    V, F = z["vertices"].astype(float), z["faces"]
    V = V * sim["object"]["scale"] / (V.max(0) - V.min(0)).max()   # the simulator scales the largest side to `scale`
    v_sim = sim["object"]["volume"]
    v_hull = ConvexHull(V).volume
    return dict(scene=name, success=sim.get("success"), gamma=sim["volume_ratio_with_edges"],
                gamma_no_edges=sim["volume_ratio_no_edges"], v_sim=v_sim, v_mesh=mesh_volume(V, F), v_hull=v_hull,
                solidity=v_sim / v_hull, phi=sim["volume_ratio_with_edges"] / (v_sim / v_hull), aspect=hull_aspect(V))


def cmd_table(root, name):
    rows = []
    for d in sorted(os.listdir(root)):
        s = os.path.join(root, d)
        if d.endswith("_0") and os.path.isfile(os.path.join(s, d + ".npz")):
            rows.append(shape_row(s))
    with open(os.path.join(RES, f"shapes_{name}.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(name, len(rows), "shapes")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--name", required=True)
    a = ap.parse_args()
    cmd_table(a.root, a.name)
