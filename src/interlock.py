"""Interlocking: overlap counts of two copies of a shape over random relative poses (pair ratio R), solver
penetration in a re-poured pile, and the report g vs R.
  .venv/bin/python src/interlock.py R <scene_dir...> --n 100000      -> results/pair_overlaps.csv (restartable)
  .venv/bin/python src/interlock.py pen <scene_dir>                  -> results/penetration_<scene>.json (30 min)
  .venv/bin/python src/interlock.py report                           -> results/interlock.{csv,json}
Overlaps use pybullet with the pours' collision files, so Bullet's 1 mm margin is included as in the pours.
"""

import argparse
import csv
import json
import os
import shutil
import time
import zlib
from multiprocessing import Pool

import numpy as np
import pandas as pd
import pybullet as pb
from scipy.spatial import ConvexHull
from scipy.stats import spearmanr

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


def pen(scene_dir, budget, seed=0):
    """V-HACD pour (seed 0) with a time budget, then penetration of the true meshes of objects in contact."""
    t0 = time.time()
    shape = ps.prepare(scene_dir, 1_000_000)
    name = shape["name"]
    f = shape_files(name)
    rng = np.random.default_rng(seed + zlib.crc32(name.encode()))
    pb.connect(pb.DIRECT)
    pb.setGravity(0, 0, -9.81)
    pb.setTimeStep(ps.DT)
    ps.box()
    col = pb.createCollisionShape(pb.GEOM_MESH, fileName=f["dec"])
    bodies, spacing = [], 0.36
    grid = [(x, y) for x in (-0.32, 0, 0.32) for y in (-0.32, 0, 0.32)]
    low, high, settled, batches = 0.0, 0.0, True, 0
    while low < ps.TOP and len(bodies) < 3000 and time.time() - t0 < budget:
        for layer in range(3):
            for x, y in grid:
                q = rng.normal(size=4)
                b = pb.createMultiBody(1.0, col, basePosition=(x + rng.uniform(-.02, .02), y + rng.uniform(-.02, .02),
                                                              high + 0.25 + layer * spacing),
                                       baseOrientation=(q / np.linalg.norm(q)).tolist())
                pb.changeDynamics(b, -1, lateralFriction=0.5, restitution=0.0)
                bodies.append(b)
        settled = False
        for step in range(4000):
            pb.stepSimulation()
            if step % 120 == 119:
                v = max(np.linalg.norm(pb.getBaseVelocity(b)[0]) for b in bodies)
                if v < 0.02:
                    settled = True
                    break
        batches += 1
        low, high = ps.surface(shape, [pb.getBasePositionAndOrientation(b) for b in bodies])
    ids = set(bodies)
    pb.performCollisionDetection()
    cps = [c for c in pb.getContactPoints() if c[1] in ids and c[2] in ids]
    poses = {b: pb.getBasePositionAndOrientation(b) for b in bodies}
    pb.disconnect()
    dist = np.array([c[8] for c in cps])
    pairs = sorted({(min(c[1], c[2]), max(c[1], c[2])) for c in cps})
    res = dict(scene=name, n_objects=len(bodies), batches=batches, finished=bool(low >= ps.TOP), last_batch_settled=settled,
               top_low=low, pour_seconds=round(time.time() - t0, 1), n_contact_points=len(cps), n_near_pairs=len(pairs),
               bullet_pen_max_mm=float(-dist.min() * 1000) if len(dist) else 0.0,
               bullet_pen_median_mm=float(np.median(-dist[dist < 0]) * 1000) if (dist < 0).any() else 0.0,
               bullet_frac_negative=float((dist < 0).mean()) if len(dist) else 0.0)
    res.update(mesh_check(f["mesh"], pairs, poses))
    res["seconds"] = round(time.time() - t0, 1)
    with open(os.path.join(RES, f"penetration_{name}.json"), "w") as fh:
        json.dump(res, fh, indent=1)
    print(json.dumps(res, indent=1), flush=True)


def mesh_check(mesh_path, pairs, poses, tol=0.002):
    """FCL intersection of the true meshes on near pairs; depth = deepest vertex of one mesh inside the other."""
    import fcl
    import trimesh
    m = trimesh.load(mesh_path, process=True, force="mesh")
    bvh = fcl.BVHModel()
    bvh.beginModel(len(m.vertices), len(m.faces))
    bvh.addSubModel(m.vertices, m.faces)
    bvh.endModel()
    pq = trimesh.proximity.ProximityQuery(m)
    lo, hi = m.bounds

    def tf(b):
        p, o = poses[b]
        return np.array(pb_matrix(o)), np.array(p)

    depths = []
    for a, b in pairs:
        Ra, ta = tf(a)
        Rb, tb = tf(b)
        oa, ob = fcl.CollisionObject(bvh, fcl.Transform(Ra, ta)), fcl.CollisionObject(bvh, fcl.Transform(Rb, tb))
        if not fcl.collide(oa, ob, fcl.CollisionRequest(), fcl.CollisionResult()):
            depths.append(0.0)
            continue
        d = 0.0
        for (R1, t1), (R2, t2) in (((Ra, ta), (Rb, tb)), ((Rb, tb), (Ra, ta))):
            P = (m.vertices @ R1.T + t1 - t2) @ R2           # vertices of one copy in the other's frame
            P = P[np.all((P >= lo) & (P <= hi), axis=1)]
            if len(P):
                d = max(d, float(pq.signed_distance(P).max()))   # positive inside
        depths.append(max(d, 1e-9))
    depths = np.array(depths)
    inter = depths > 0
    return dict(mesh_watertight=bool(m.is_watertight), mesh_frac_intersect=float(inter.mean()) if len(depths) else 0.0,
                mesh_frac_deeper_tol=float((depths > tol).mean()) if len(depths) else 0.0,
                mesh_depth_max_mm=float(depths.max() * 1000) if len(depths) else 0.0,
                mesh_depth_median_intersecting_mm=float(np.median(depths[inter]) * 1000) if inter.any() else 0.0)


def pb_matrix(o):
    x, y, z, w = o
    return [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]


def report():
    d = pd.read_csv(os.path.join(RES, "pours.csv"))
    p = d.pivot_table(index="scene", columns="cond", values="phi", aggfunc="mean")
    t = pd.DataFrame({"phi_hull": p.hull, "phi_vhacd": p.vhacd})
    t = t.join(d.groupby("scene")[["v_hull", "v_mesh", "n_parts"]].first())
    t["convex"] = t.n_parts == 1
    t["s"] = t.v_mesh / t.v_hull
    t["g"] = t.phi_vhacd / t.phi_hull
    gs = d.pivot_table(index="scene", columns=["seed", "cond"], values="phi")
    t["g_seed_absdiff"] = (gs[0].vhacd / gs[0].hull - gs[1].vhacd / gs[1].hull).abs()
    t["A"] = pd.read_csv(os.path.join(RES, "shapes_val.csv")).set_index("scene").aspect.reindex(t.index)
    r = pd.read_csv(os.path.join(RES, "pair_overlaps.csv")).drop_duplicates(["scene", "chunk"])
    r = r.sort_values(["scene", "chunk"])
    t = t.join(r.groupby("scene")[["n", "n_hull", "n_dec"]].sum(), how="inner")
    t["R"] = t.n_hull / t.n_dec
    rng = np.random.default_rng(0)
    for sc, gr in r[r.scene.isin(t.index)].groupby("scene"):   # Monte Carlo 95% interval of R: bootstrap over chunks
        a = gr[["n_hull", "n_dec"]].to_numpy()
        s = a[rng.integers(0, len(a), (2000, len(a)))].sum(1)
        t.loc[sc, "R_lo"], t.loc[sc, "R_hi"] = np.percentile(s[:, 0] / s[:, 1], [2.5, 97.5])
    for sc in t.index:
        f = os.path.join(RES, f"penetration_{sc}.json")
        if os.path.exists(f):
            j = json.load(open(f))
            for k in ("n_objects", "finished", "n_near_pairs", "bullet_pen_max_mm", "mesh_frac_intersect",
                      "mesh_depth_max_mm"):
                t.loc[sc, "pen_" + k] = j[k]
    t.rename(columns={"n": "n_poses"}).to_csv(os.path.join(RES, "interlock.csv"), float_format="%.5g")

    def rho(x, y, z=None, B=10_000):
        """Spearman with bootstrap 95% CI over shapes; with z, the paired difference rho(x, y) - rho(z, y)."""
        x, y, z = np.asarray(x, float), np.asarray(y, float), None if z is None else np.asarray(z, float)
        rng = np.random.default_rng(1)
        bs, bd = [], []
        for _ in range(B):
            i = rng.integers(0, len(x), len(x))
            bs.append(spearmanr(x[i], y[i])[0])
            if z is not None:
                bd.append(bs[-1] - spearmanr(z[i], y[i])[0])
        out = dict(n=len(x), rho=spearmanr(x, y)[0], ci=list(np.nanpercentile(bs, [2.5, 97.5])))
        if z is not None:
            out.update(diff=out["rho"] - spearmanr(z, y)[0], diff_ci=list(np.nanpercentile(bd, [2.5, 97.5])))
        return out

    nc, cv = t[~t.convex], t[t.convex]
    res = dict(n_shapes=len(t), n_nonconvex=len(nc), g_convex_range=[cv.g.min(), cv.g.max()],
               nonconvex_g_gt_1_05=int((nc.g > 1.05).sum()), nonconvex_g_gt_1_10=int((nc.g > 1.10).sum()),
               g_max=t.g.max(), g_seed_absdiff_median=t.g_seed_absdiff.median())
    for label, sub in (("nonconvex", nc), ("all", t)):
        res[label] = {"R": rho(sub.R, sub.g, 1 - sub.s), "1-s": rho(1 - sub.s, sub.g), "A": rho(sub.A, sub.g)}
    json.dump(res, open(os.path.join(RES, "interlock.json"), "w"), indent=1, default=float)
    print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["R", "pen", "report"])
    ap.add_argument("dirs", nargs="*")
    ap.add_argument("--n", type=int, default=100_000)
    ap.add_argument("--chunk", type=int, default=1000)
    ap.add_argument("--jobs", type=int, default=28)
    ap.add_argument("--budget", type=float, default=1800)
    a = ap.parse_args()
    {"R": lambda: run_r(a.dirs, a.n, a.jobs, a.chunk), "pen": lambda: pen(a.dirs[0], a.budget),
     "report": report}[a.cmd]()
