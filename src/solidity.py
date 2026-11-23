"""Per shape: occupancy ratio gamma, solidity s, hull packing fraction phi = gamma / s and hull aspect ratio A; fit of
phi(A) and count errors.
  .venv/bin/python src/solidity.py table data/synth_part2/scenes_part2 --name part2   -> results/shapes_part2.csv
  .venv/bin/python src/solidity.py fit --name part1                                   -> results/aspect_model.json
  .venv/bin/python src/solidity.py test --name part2 --c 0.509                        -> results/test_part2.json
"""

import argparse
import csv
import json
import os

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull

RES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
RNG = np.random.default_rng(0)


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


def phi_model(A, phi0, k, beta):
    return np.minimum(phi0, k * A ** -beta)


def load(name):
    rows = [r for r in csv.DictReader(open(os.path.join(RES, f"shapes_{name}.csv"))) if r["success"] == "True"]
    col = lambda key: np.array([float(r[key]) for r in rows])
    return col("gamma"), col("solidity"), col("aspect")


def cmd_fit(name):
    g, s, A = load(name)
    phi = g / s
    res = lambda x: np.log(phi) - np.log(phi_model(A, np.exp(x[0]), np.exp(x[1]), x[2]))
    f = least_squares(res, [np.log(0.53), np.log(0.53 * 3), 1.0])
    out = dict(phi0=float(np.exp(f.x[0])), k=float(np.exp(f.x[1])), beta=float(f.x[2]), n=len(g),
               rmse_log=float(np.sqrt(np.mean(res(f.x) ** 2))))
    print(out)
    json.dump(out, open(os.path.join(RES, "aspect_model.json"), "w"), indent=1)


def boot(x, f, n=10_000):
    return [float(v) for v in np.percentile([f(x[RNG.integers(0, len(x), len(x))]) for _ in range(n)], [2.5, 97.5])]


def paired_boot(fn, n_items, n=10_000):
    return [float(v) for v in np.percentile([fn(RNG.integers(0, n_items, n_items)) for _ in range(n)], [2.5, 97.5])]


def cmd_test(name, c):
    """gamma_hat = c * s (constant phi) and s * phi(A) (aspect model); count error |N_hat / N - 1| = |gamma_hat / gamma - 1|."""
    g, s, A = load(name)
    m = json.load(open(os.path.join(RES, "aspect_model.json")))
    phi = g / s
    cv = lambda x: float(x.std() / x.mean())
    p90 = lambda x: float(np.percentile(x, 90))
    est = {"constant": c * s, "aspect": s * phi_model(A, m["phi0"], m["k"], m["beta"])}
    out = dict(n=len(g), cv_gamma=cv(g), cv_phi=cv(phi), cv_phi_ci=boot(phi, cv))
    for k, e in est.items():
        err = np.abs(e / g - 1)
        out[k] = dict(mae_gamma=float(np.abs(e - g).mean()), cv_phi_over_phi_hat=cv(g / e),
                      count_err_median=float(np.median(err)), count_err_p90=p90(err))
    q2, q3 = np.abs(est["constant"] / g - 1), np.abs(est["aspect"] / g - 1)
    out["p90_reduction_ci"] = paired_boot(lambda i: p90(q2[i]) - p90(q3[i]), len(g))
    print(json.dumps(out, indent=1))
    json.dump(out, open(os.path.join(RES, f"test_{name}.json"), "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["table", "fit", "test"])
    ap.add_argument("root", nargs="?")
    ap.add_argument("--name", required=True)
    ap.add_argument("--c", type=float, default=0.509)
    a = ap.parse_args()
    {"table": lambda: cmd_table(a.root, a.name), "fit": lambda: cmd_fit(a.name),
     "test": lambda: cmd_test(a.name, a.c)}[a.cmd]()
