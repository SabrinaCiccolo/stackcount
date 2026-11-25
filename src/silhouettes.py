"""Convex-hull volume and aspect ratio of one object from K silhouettes, without its mesh: the object rests on a table,
K cameras look at it, and the silhouette cones are intersected; then the count from images.
  .venv/bin/python src/silhouettes.py run data/synth_part2/scenes_part2 --name part2   -> results/silhouettes_part2.csv
  .venv/bin/python src/silhouettes.py test --name part2                                -> results/silhouettes_test_part2.json
"""

import argparse
import csv
import json
import os
import zlib
from multiprocessing import Pool

import cv2
import numpy as np
from scipy.spatial import ConvexHull, HalfspaceIntersection
from scipy.spatial.transform import Rotation

from solidity import RES, hull_aspect

KS = (4, 8, 16, 32)
RES_PX = 512          # image side
FILL = 0.8            # bounding sphere of the object spans this fraction of the image width
DIST = 3.0            # camera distance in units of the object's largest dimension


def cameras(k):
    """k viewing directions, elevation 0-75 deg, golden-angle azimuths. Views near table height are needed: without
    them a roof above a flat object is never carved (10:1 disk, elevation >= 10 deg: +33% volume with 32 views)."""
    i = np.arange(k)
    el = np.deg2rad(75 * i / (k - 1))
    az = i * np.pi * (3 - np.sqrt(5))
    return np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], 1)


def cone_halfspaces(V, center, d, radius):
    """Half-spaces (n.x + b <= 0) of the cone from the camera through the convex hull of the silhouette."""
    C = center + d * DIST * radius * 2
    z = -d                                                  # optical axis towards the object
    x = np.cross(z, [0, 0, 1.0]); x /= np.linalg.norm(x)
    y = np.cross(z, x)
    Rc = np.stack([x, y, z])                                # world -> camera
    P = (V - C) @ Rc.T
    f = FILL * RES_PX / 2 / np.tan(np.arcsin(radius / np.linalg.norm(center - C)))
    uv = f * P[:, :2] / P[:, 2:] + RES_PX / 2
    # the silhouette's convex hull is the projection of the 3D hull: rasterise that (fillPoly on many triangles
    # uses the even-odd rule and would cancel overlaps)
    mask = np.zeros((RES_PX, RES_PX), np.uint8)
    cv2.fillConvexPoly(mask, np.round(uv[ConvexHull(uv).vertices] * 16).astype(np.int32), 1, cv2.LINE_8, 4)
    ys, xs = np.nonzero(mask)
    corners = np.concatenate([np.stack([xs + a, ys + b], 1) for a in (0, 1) for b in (0, 1)]).astype(float) - 0.5
    hv = corners[ConvexHull(corners).vertices]             # silhouette hull, counter-clockwise in (u, v)
    rays = np.column_stack([(hv - RES_PX / 2) / f, np.ones(len(hv))]) @ Rc   # world directions
    n = np.cross(rays, np.roll(rays, -1, 0))
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    inside = center - C
    n *= -np.sign(n @ inside)[:, None]                      # object side: n.(x - C) <= 0
    return np.column_stack([n, -(n @ C)])


def stable_pose(V, F):
    """Rotation putting the object on the hull facet nearest to its centre of mass (a stable resting pose)."""
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    vol = np.einsum("ij,ij->i", a, np.cross(b, c)) / 6
    com = ((a + b + c) / 4 * vol[:, None]).sum(0) / vol.sum() if abs(vol.sum()) > 1e-12 else V.mean(0)
    h = ConvexHull(V)
    if np.any(h.equations[:, :3] @ com + h.equations[:, 3] > 0):   # open mesh: centroid outside the hull
        com = V[h.vertices].mean(0)
    n = h.equations[np.argmin(-(h.equations[:, :3] @ com + h.equations[:, 3])), :3]
    return Rotation.align_vectors([[0, 0, -1.0]], [n])[0].as_matrix()


def shape(scene_dir):
    name = os.path.basename(scene_dir)
    sim = json.load(open(os.path.join(scene_dir, "simulation_results.json")))
    z = np.load(os.path.join(scene_dir, name + ".npz"))
    V, F = z["vertices"].astype(float), z["faces"]
    V = V * sim["object"]["scale"] / (V.max(0) - V.min(0)).max()
    V = V @ stable_pose(V, F).T
    rng = np.random.default_rng(zlib.crc32(name.encode()))
    V = V @ Rotation.from_euler("z", rng.uniform(0, 2 * np.pi)).as_matrix().T
    V[:, 2] -= V[:, 2].min()                                # resting on the table z = 0
    h = ConvexHull(V)
    center = V[h.vertices].mean(0)
    radius = np.linalg.norm(V[h.vertices] - center, axis=1).max()
    Vh = V[h.vertices]
    row = dict(scene=name, v_hull=h.volume, aspect=hull_aspect(Vh))
    table = np.array([[0, 0, -1.0, 0]])                     # -z <= 0
    for k in KS:
        H = np.vstack([table] + [cone_halfspaces(Vh, center, d, radius) for d in cameras(k)])
        pts = HalfspaceIntersection(H, center).intersections
        row[f"v_hat_{k}"] = ConvexHull(pts).volume
        row[f"a_hat_{k}"] = hull_aspect(pts)
    return row


def cmd_run(root, name, jobs):
    dirs = [os.path.join(root, d) for d in sorted(os.listdir(root)) if d.endswith("_0")]
    with Pool(jobs) as p:
        rows = p.map(shape, dirs, chunksize=4)
    out = os.path.join(RES, f"silhouettes_{name}.csv")
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    r = np.array([[row[f"v_hat_{k}"] / row["v_hull"] for k in KS] for row in rows])
    for j, k in enumerate(KS):
        print(f"K={k:2d}  v_hat/v_hull: median {np.median(r[:, j]):.4f}  p90 {np.quantile(r[:, j], .9):.4f}  "
              f"max {r[:, j].max():.4f}  min {r[:, j].min():.4f}")
    print(out, len(rows))


def cmd_test(name, b):
    """Hull-volume and count errors per number of views K, against the count from the true hull (mesh)."""
    sil = {x["scene"]: x for x in csv.DictReader(open(os.path.join(RES, f"silhouettes_{name}.csv")))}
    sol = [x for x in csv.DictReader(open(os.path.join(RES, f"shapes_{name}.csv")))
           if x["success"] == "True" and x["scene"] in sil]
    p = json.load(open(os.path.join(RES, "aspect_model.json")))
    phi_hat = lambda A: np.minimum(p["phi0"], p["k"] * A ** -p["beta"])
    col = lambda rows, key: np.array([float(r[key]) for r in rows])
    phi, A = col(sol, "phi"), col(sol, "aspect")
    S = [sil[x["scene"]] for x in sol]
    vh = col(S, "v_hull")
    mesh = np.abs(phi_hat(A) / phi - 1)
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(sol), (10_000, len(sol)))
    q = lambda x: [float(np.median(x)), float(np.quantile(x, .9))]
    out = dict(n=len(sol), b=b, count_err_mesh=q(mesh), by_k={})
    for k in KS:
        v, Ah = col(S, f"v_hat_{k}") / b, col(S, f"a_hat_{k}")
        img = np.abs(phi_hat(Ah) / phi * vh / v - 1)
        d = np.quantile(img[idx], .9, axis=1) - np.quantile(mesh[idx], .9, axis=1)
        out["by_k"][k] = dict(vol_err=q(np.abs(v / vh - 1)), count_err=q(img),
                              p90_minus_mesh_ci=[float(np.quantile(d, .025)), float(np.quantile(d, .975))])
    json.dump(out, open(os.path.join(RES, f"silhouettes_test_{name}.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "test"])
    ap.add_argument("root", nargs="?")
    ap.add_argument("--name", required=True)
    ap.add_argument("--jobs", type=int, default=16)
    ap.add_argument("--b", type=float, default=1.0755, help="median v_hat / v_hull on the validation shapes, K = 16")
    a = ap.parse_args()
    cmd_run(a.root, a.name, a.jobs) if a.cmd == "run" else cmd_test(a.name, a.b)
