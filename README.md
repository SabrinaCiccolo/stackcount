# Counting stacked objects from their convex hulls

*Counting Stacked Objects* (Dumery et al., ICCV 2025) counts the N identical objects of a pile as N = γ V / v, with V
the volume of the pile, v the volume of one object and γ the fraction of V filled by material, which a network
estimates from images. This project writes γ as the product of two simpler factors: the solidity s = v / v_hull of
one object (how much of its convex hull is material) and the fraction φ of V filled by the objects' convex hulls.
Then

    N = φ V / v_hull

The material volume cancels, and φ turns out to be nearly the same for every shape. The count needs the volume of the
pile and the convex hull of one object, which silhouettes give, also for hollow or thin-walled objects.

## Results

All tests use the simulated piles of Stacks-3D-Synth. The constant φ = 0.509 is the mean over the 34 validation
shapes, the curve φ(A) is fitted on Train-Part1, and Train-Part2 is used only for testing.

![Four piles of the dataset and their objects](figures/dataset.png)

*Four validation shapes. The piles hold very different amounts of material (γ from 0.06 to 0.50), but the convex
hulls of the objects (grey) fill the box almost equally: φ from 0.51 to 0.53.*

![Packing fraction of the hulls on Train-Part2](figures/packing.png)

*On the 2,189 shapes of Train-Part2, γ varies three times more than φ. What is left of φ follows elongation: long or
flat hulls pack looser, as known for granular packings. Predicting φ from the hull's aspect ratio A brings the count
error to 5.8% median and 15.7% at the 90th percentile, against 37.0% with a constant φ.*

![Hull from silhouettes](figures/silhouettes.png)

*The hull can be measured without the mesh: the object rests on a table, K cameras see its silhouette, and the cones
through the silhouettes are intersected. With 16 views the hull volume is within 2.1% (median, after a bias factor
fixed on the validation set), and the count from silhouettes alone is as good as with the true hull: 5.0% median,
15.1% at the 90th percentile.*

![Interlocking gain and pair ratio](figures/interlock.png)

*The dataset's simulator collides objects as their convex hulls, so they cannot interlock. Poured again in pybullet
with their true shapes (V-HACD decomposition), 13 of the 22 non-convex validation shapes pack more than 5% denser,
up to 78%. A two-body quantity ranks them: the ratio R between the overlaps of two hulls and of two objects over
10^5 random poses, a ratio of excluded volumes as in Gravish et al. (2012). Spearman +0.94 [0.82, 0.99], against
+0.21 for 1 − s. True meshes of touching objects overlap by at most 1.8 mm on 200 mm objects, so the gain is not a
solver artefact. This part is exploratory: 28 shapes, one pouring protocol.*

## Running

Requires Linux, [uv](https://docs.astral.sh/uv/) and about 40 GB of disk; no GPU.

```bash
uv venv -p 3.10 .venv && uv pip install -p .venv -r requirements.txt
./run.sh
```

`run.sh` downloads the three archives from Zenodo (36 GB), keeps the files it uses (about 1 GB per set) and rebuilds
`results/` and `figures/`. Everything takes minutes except the pours, which take days on CPU: their results are
included in `results/pours.csv` and finished pours are skipped. To redraw only the figures, the validation set is
enough: `.venv/bin/python src/figures.py`.

## Data

- **Stacks-3D-Synth** (Dumery et al., [Zenodo 15609540](https://zenodo.org/records/15609540), CC BY 4.0): the
  unit-cube scenes of the validation set (34 shapes), Train-Part1 (2,190) and Train-Part2 (2,189), which share no
  scene. The pile images in `figures/dataset.png` come from it.
- The [generator](https://github.com/Noaemien/stack-dataset-generation) collides objects as convex hulls (Bullet
  `CONVEX_HULL`), so in this data φ is a packing fraction of convex bodies by construction.

## Limits

- Simulation only. φ ≈ 0.5 holds for objects poured into a cubic box; real piles, other containers or shaken piles
  need their own calibration.
- The silhouettes are ideal (perfect masks, known cameras and table) and V is the true pile volume.

## References

- C. Dumery et al., *Counting Stacked Objects*, ICCV 2025. [arXiv 2411.19149](https://arxiv.org/abs/2411.19149)
- N. Gravish, S. V. Franklin, D. L. Hu, D. I. Goldman, *Entangled granular media*, PRL 108, 208001 (2012).
- A. Baule, H. A. Makse, *Fundamental challenges in packing problems*, Soft Matter 10, 4423 (2014).
