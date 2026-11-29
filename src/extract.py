"""Extract from a Stacks-3D-Synth archive what the scripts use: per *_0 scene, the simulation results, the object mesh
and the first image. Run: .venv/bin/python src/extract.py data/Stacks-3D-Synth-Val.tar.zst data/synth_val
"""

import sys
import tarfile

import zstandard

src, dst = sys.argv[1], sys.argv[2]
n = 0
with open(src, "rb") as f, tarfile.open(fileobj=zstandard.ZstdDecompressor().stream_reader(f), mode="r|") as t:
    for m in t:
        parts = m.name.split("/")
        scene = next((p for p in parts if p.endswith("_0") and p.split("_")[0].isdigit()), None)
        if not m.isfile() or scene is None:
            continue
        rel = "/".join(parts[parts.index(scene) + 1:])
        if rel in ("simulation_results.json", scene + ".npz", "images/RGB0000.jpg"):
            t.extract(m, dst, filter="data")
            n += 1
print("extracted", n)
