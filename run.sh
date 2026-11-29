#!/bin/bash
# Rebuilds results/ and figures/ from the Stacks-3D-Synth archives. Run: ./run.sh (CPU only; the pours take days)
set -e
cd "$(dirname "$0")"
PY=.venv/bin/python
mkdir -p data generated

for s in Val:val Train-Part1:part1 Train-Part2:part2; do
  [ -d data/synth_${s##*:} ] && continue
  a=data/Stacks-3D-Synth-${s%%:*}.tar.zst
  wget -c -O $a "https://zenodo.org/records/15609540/files/$(basename $a)?download=1"
  $PY src/extract.py $a data/synth_${s##*:}
done

for n in val part1 part2; do $PY src/solidity.py table data/synth_$n/scenes_$n --name $n; done
$PY src/solidity.py fit --name part1
$PY src/solidity.py test --name part2

for n in val part2; do $PY src/silhouettes.py run data/synth_$n/scenes_$n --name $n; done
$PY src/silhouettes.py test --name part2

# the 28 validation shapes whose pours finished; finished pours and pose chunks are skipped
tail -n +2 results/interlock.csv | cut -d, -f1 | sed 's#^#data/synth_val/scenes_val/#' > generated/shapes.txt
$PY src/pour.py --batch generated/shapes.txt
$PY src/interlock.py R $(cat generated/shapes.txt)
for s in 00000004 00000032 00000049 00000057; do
  [ -f results/penetration_${s}_0.json ] || $PY src/interlock.py pen data/synth_val/scenes_val/${s}_0
done
$PY src/interlock.py report

$PY src/figures.py
