"""Pour copies of one shape into a 1x1 box with walls (pybullet) until the pile passes z = 1.1, then measure phi, the
hull volume inside the unit cube. Collisions use the convex hull ('hull', as the dataset) or a V-HACD convex
decomposition ('vhacd', so non-convex objects can interlock).
  .venv/bin/python src/pour.py data/synth_val/scenes_val/00000002_0 --cond hull     (one pour, prints json)
  .venv/bin/python src/pour.py --batch shapes.txt --jobs 12                         -> results/pours.csv (restartable)
"""

import argparse
import csv
import json
import os
import time
import zlib
from multiprocessing import Pool

import numpy as np
import pybullet as pb
from scipy.spatial import ConvexHull

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GEN = os.path.join(HERE, "generated", "pour")
SCALE = 0.2
TOP = 1.1
DT = 1 / 240


def write_obj(path, V, F):
    with open(path, "w") as fh:
        fh.writelines(f"v {x:.7f} {y:.7f} {z:.7f}\n" for x, y, z in V)
        fh.writelines(f"f {a + 1} {b + 1} {c + 1}\n" for a, b, c in F)


def prepare(scene_dir, resolution):
    """Rescaled mesh centred on its centre of mass; OBJ files for both collision models; hull half-spaces."""
    name = os.path.basename(scene_dir.rstrip("/"))
    out = os.path.join(GEN, name)
    os.makedirs(out, exist_ok=True)
    z = np.load(os.path.join(scene_dir, name + ".npz"))
    V, F = z["vertices"].astype(float), z["faces"]
    V = V * SCALE / (V.max(0) - V.min(0)).max()
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    vol = np.einsum("ij,ij->i", a, np.cross(b, c)) / 6
    h = ConvexHull(V)
    com = ((a + b + c) / 4 * vol[:, None]).sum(0) / vol.sum() if abs(vol.sum()) > 1e-9 else V[h.vertices].mean(0)
    if np.any(h.equations[:, :3] @ com + h.equations[:, 3] > 0):
        com = V[h.vertices].mean(0)
    V = V - com
    mesh = os.path.join(out, "mesh.obj")
    write_obj(mesh, V, F)
    dec = os.path.join(out, f"vhacd_{resolution}.obj")
    if not os.path.exists(dec):
        pb.connect(pb.DIRECT)
        pb.vhacd(mesh, dec, os.path.join(out, "vhacd.log"), resolution=resolution)
        pb.disconnect()
    h = ConvexHull(V)
    # same convex solid with only its own vertices: Bullet keeps every vertex of a mesh it hulls, and a 20k-vertex
    # hull is slow and heavy (28 min, 3.3 GB for one pour vs 3.5 min, 0.8 GB with the decomposition)
    hull_obj = os.path.join(out, "hull.obj")
    remap = np.full(len(V), -1)
    remap[h.vertices] = np.arange(len(h.vertices))
    write_obj(hull_obj, V[h.vertices], remap[h.simplices])
    return dict(name=name, mesh=mesh, hull_obj=hull_obj, dec=dec, hull_eq=h.equations, hull_v=V[h.vertices], v_hull=h.volume,
                v_mesh=abs(vol.sum()))


def dec_volume(path):
    """Sum of the convex parts' volumes of a V-HACD output (one 'o' group per part)."""
    parts, cur, verts = [], [], []
    for line in open(path):
        if line.startswith("o "):
            if cur:
                parts.append(cur)
            cur = []
        elif line.startswith("v "):
            verts.append([float(t) for t in line.split()[1:4]])
            cur.append(len(verts) - 1)
    if cur:
        parts.append(cur)
    verts = np.array(verts)
    return sum(ConvexHull(verts[p]).volume for p in parts if len(p) >= 4), len(parts)


def box():
    t = 0.05
    for pos, half in [((0, 0, -t), (0.5 + t, 0.5 + t, t)), ((0.5 + t, 0, 1), (t, 0.5 + t, 1)),
                      ((-0.5 - t, 0, 1), (t, 0.5 + t, 1)), ((0, 0.5 + t, 1), (0.5 + t, t, 1)),
                      ((0, -0.5 - t, 1), (0.5 + t, t, 1))]:
        pb.createMultiBody(0, pb.createCollisionShape(pb.GEOM_BOX, halfExtents=half), basePosition=pos)


def phi_in_cube(shape, poses, rng, n_mc=4000):
    """sum over objects of vol(hull inside z <= 1); objects entirely below contribute v_hull exactly."""
    total, Hv = 0.0, shape["hull_v"]
    for pos, orn in poses:
        R = np.array(pb.getMatrixFromQuaternion(orn)).reshape(3, 3)
        zs = Hv @ R[2] + pos[2]
        if zs.max() <= 1:
            total += shape["v_hull"]
        elif zs.min() < 1:
            lo, hi = Hv.min(0), Hv.max(0)
            P = rng.uniform(lo, hi, (n_mc, 3))
            inside = np.all(P @ shape["hull_eq"][:, :3].T + shape["hull_eq"][:, 3] <= 0, axis=1)
            below = (P @ R.T)[:, 2] + pos[2] <= 1
            total += np.prod(hi - lo) * np.mean(inside & below)
    return total


def surface(shape, poses, cells=4):
    """(lowest, highest) pile height over a grid of the box floor. Pouring stops when the lowest cell passes TOP:
    stopping on the highest objects leaves parts of the cube empty (phi changed by 13% with one batch more or less)."""
    Hv = shape["hull_v"]
    P = np.concatenate([Hv @ np.array(pb.getMatrixFromQuaternion(o)).reshape(3, 3).T + p for p, o in poses])
    ij = np.clip(((P[:, :2] + 0.5) * cells).astype(int), 0, cells - 1)
    h = np.zeros((cells, cells))
    np.maximum.at(h, (ij[:, 0], ij[:, 1]), P[:, 2])
    return float(h.min()), float(h.max())


def simulate(scene_dir, cond, seed=0, resolution=1_000_000, max_objects=3000):
    t0 = time.time()
    shape = prepare(scene_dir, resolution)
    rng = np.random.default_rng(seed + zlib.crc32(shape["name"].encode()))
    pb.connect(pb.DIRECT)
    pb.setGravity(0, 0, -9.81)
    pb.setTimeStep(DT)
    box()
    col = pb.createCollisionShape(pb.GEOM_MESH, fileName=shape["dec"] if cond == "vhacd" else shape["hull_obj"])
    mass = 1.0
    bodies, spacing = [], 0.36                 # spacing > bounding-sphere diameter: no initial overlap
    grid = [(x, y) for x in (-0.32, 0, 0.32) for y in (-0.32, 0, 0.32)]
    low, high = 0.0, 0.0
    while low < TOP and len(bodies) < max_objects:
        for layer in range(3):
            for x, y in grid:
                q = rng.normal(size=4)
                b = pb.createMultiBody(mass, col, basePosition=(x + rng.uniform(-.02, .02), y + rng.uniform(-.02, .02),
                                                              high + 0.25 + layer * spacing),
                                       baseOrientation=(q / np.linalg.norm(q)).tolist())
                pb.changeDynamics(b, -1, lateralFriction=0.5, restitution=0.0)
                bodies.append(b)
        for step in range(4000):
            pb.stepSimulation()
            if step % 120 == 119:
                v = max(np.linalg.norm(pb.getBaseVelocity(b)[0]) for b in bodies)
                if v < 0.02:
                    break
        low, high = surface(shape, [pb.getBasePositionAndOrientation(b) for b in bodies])
    poses = [pb.getBasePositionAndOrientation(b) for b in bodies]
    escaped = sum(abs(p[0]) > 0.5 or abs(p[1]) > 0.5 or p[2] < 0 for p, _ in poses)
    pb.disconnect()
    phi = phi_in_cube(shape, poses, rng)
    dv, nparts = dec_volume(shape["dec"])
    return dict(scene=shape["name"], cond=cond, seed=seed, n_objects=len(bodies), escaped=int(escaped), phi=phi,
                v_hull=shape["v_hull"], v_mesh=shape["v_mesh"], v_dec=dv, n_parts=nparts, top=low,
                seconds=round(time.time() - t0, 1))


def _job(args):
    try:
        return simulate(*args)
    except Exception as e:                      # one failed shape must not kill the batch; reported in the csv
        return dict(scene=os.path.basename(args[0]), cond=args[1], seed=args[2], error=repr(e))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scene", nargs="?")
    ap.add_argument("--cond", default="hull", choices=["hull", "vhacd"])
    ap.add_argument("--batch", help="text file with one scene dir per line")
    ap.add_argument("--jobs", type=int, default=24)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1], help="batch mode: replicate pours per condition")
    a = ap.parse_args()
    if not a.batch:
        print(json.dumps(simulate(a.scene, a.cond, a.seed), indent=1))
        return
    dirs = [l.strip() for l in open(a.batch) if l.strip()]
    out = os.path.join(HERE, "results", "pours.csv")
    done = set()
    if os.path.exists(out):                     # restartable: skip finished (scene, cond)
        done = {(r["scene"], r["cond"], int(r["seed"])) for r in csv.DictReader(open(out)) if not r.get("error")}
    todo = [(d, c, sd) for d in dirs for sd in a.seeds for c in ("hull", "vhacd")
            if (os.path.basename(d), c, sd) not in done]
    fields = ["scene", "cond", "seed", "n_objects", "escaped", "phi", "v_hull", "v_mesh", "v_dec", "n_parts", "top",
              "seconds", "error"]
    new = not os.path.exists(out)
    with open(out, "a", newline="") as fh, Pool(a.jobs, maxtasksperchild=1) as p:   # fresh process: memory freed
        w = csv.DictWriter(fh, fieldnames=fields)
        if new:
            w.writeheader()
        for r in p.imap_unordered(_job, todo):
            w.writerow(r)
            fh.flush()
            print(r, flush=True)


if __name__ == "__main__":
    main()
