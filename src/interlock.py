"""Interlocking: overlap counts of two copies of a shape over random relative poses (pair ratio R).
  .venv/bin/python src/interlock.py R <scene_dir...> --n 100000      -> results/pair_overlaps.csv (restartable)
Overlaps use pybullet with the pours' collision files, so Bullet's 1 mm margin is included as in the pours.
"""

import argparse
import csv
import os
import shutil
import time
import zlib
from multiprocessing import Pool

import numpy as np
import pybullet as pb
from scipy.spatial import ConvexHull

import pour as ps

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(HERE, "generated", "interlock")
RES = os.path.join(HERE, "results")


def obj_vertices(path):
    return np.array([[float(t) for t in l.split()[1:4]] for l in open(path) if l.startswith("v ")])


def shape_files(name):
    """Copies of the pour's collision files (pour.prepare rewrites them) and the hull of the V-HACD compound."""
    src, dst = os.path.join(ps.GEN, name), os.path.join(OUT, name)
    os.makedirs(dst, exist_ok=True)
    f = {k: os.path.join(dst, k + ".obj") for k in ("mesh", "hull", "dec", "dechull")}
    if not os.path.exists(f["dechull"]):
        shutil.copy(os.path.join(src, "mesh.obj"), f["mesh"])
        shutil.copy(os.path.join(src, "hull.obj"), f["hull"])
        shutil.copy(os.path.join(src, "vhacd_1000000.obj"), f["dec"])
        V = obj_vertices(f["dec"])
        h = ConvexHull(V)
        remap = np.full(len(V), -1)
        remap[h.vertices] = np.arange(len(h.vertices))
        ps.write_obj(f["dechull"] + ".tmp", V[h.vertices], remap[h.simplices])
        os.replace(f["dechull"] + ".tmp", f["dechull"])
    return f


def r_job(args):
    """Overlap counts on n random relative poses (one chunk) for the three collision models."""
    name, chunk, n = args
    f = shape_files(name)
    r = max(np.linalg.norm(obj_vertices(f[k]), axis=1).max() for k in ("hull", "dechull"))
    rng = np.random.default_rng([zlib.crc32(name.encode()), chunk])
    cid = pb.connect(pb.DIRECT)
    bodies = {}
    for k in ("hull", "dec", "dechull"):
        c = pb.createCollisionShape(pb.GEOM_MESH, fileName=f[k], physicsClientId=cid)
        bodies[k] = (pb.createMultiBody(0, c, physicsClientId=cid), pb.createMultiBody(0, c, physicsClientId=cid))
    q = rng.normal(size=(n, 4))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    t = rng.uniform(-2 * r, 2 * r, (n, 3))
    cnt = dict(hull=0, dec=0, dechull=0, dec_outside_dechull=0)
    for i in range(n):
        hit = {}
        for k in ("hull", "dechull", "dec"):
            if k == "dec" and not hit["dechull"]:
                hit[k] = False          # compound inside its own hull: no hull overlap -> no compound overlap
                continue
            a, b = bodies[k]
            pb.resetBasePositionAndOrientation(b, t[i].tolist(), q[i].tolist(), physicsClientId=cid)
            hit[k] = len(pb.getClosestPoints(a, b, 0.0, physicsClientId=cid)) > 0
            cnt[k] += hit[k]
    pb.disconnect(cid)
    return dict(scene=name, chunk=chunk, n=n, n_hull=cnt["hull"], n_dec=cnt["dec"], n_dechull=cnt["dechull"],
                r=r, cube=(4 * r) ** 3)


def run_r(dirs, n, jobs, chunk):
    out = os.path.join(RES, "pair_overlaps.csv")
    done = {(r["scene"], int(r["chunk"])) for r in csv.DictReader(open(out))} if os.path.exists(out) else set()
    names = [os.path.basename(d.rstrip("/")) for d in dirs]
    for d, nm in zip(dirs, names):      # build once, before the workers race for it
        if not os.path.exists(os.path.join(ps.GEN, nm, "vhacd_1000000.obj")):
            ps.prepare(d, 1_000_000)
        shape_files(nm)
    todo = [(nm, c, chunk) for c in range(n // chunk) for nm in names if (nm, c) not in done]
    fields = ["scene", "chunk", "n", "n_hull", "n_dec", "n_dechull", "r", "cube"]
    new = not os.path.exists(out)
    t0 = time.time()
    with open(out, "a", newline="") as fh, Pool(jobs) as p:
        w = csv.DictWriter(fh, fieldnames=fields)
        if new:
            w.writeheader()
        for k, r in enumerate(p.imap_unordered(r_job, todo), 1):
            w.writerow(r)
            fh.flush()
            if k % 50 == 0:
                print(f"{k}/{len(todo)} {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["R"])
    ap.add_argument("dirs", nargs="*")
    ap.add_argument("--n", type=int, default=100_000)
    ap.add_argument("--chunk", type=int, default=1000)
    ap.add_argument("--jobs", type=int, default=28)
    a = ap.parse_args()
    {"R": lambda: run_r(a.dirs, a.n, a.jobs, a.chunk)}[a.cmd]()
