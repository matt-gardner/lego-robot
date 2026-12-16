#!/bin/bash
# Hi-res (FASTTESTS_GEOM_TOL=7.8e-8, ~8x annulus segments) Coulomb-Rapier references for rapier-held scenes.
# Live-oracle scenes via run.py (details carry the Rapier value); whole-pile scenes via oracle_seg_probe.py.
set -u
cd /mnt/dockyard/lego-robot-data/outputs/physics-fasttests-001/repo/rust/legophys/fasttests
PY=$HOME/.cache/ft/venv-828549ce629eb126/bin/python
OUT=/mnt/dockyard/lego-robot-data/outputs/physics-fasttests-001/hires; mkdir -p $OUT
export FASTTESTS_GEOM_TOL=7.8e-8
# whole-pile static-reference scenes: name state body
cat > $OUT/piles.txt <<EOF
v26_s524_5259_whole_pile_creep ecb9252_mid12000_seed_00524.json 36
v26_s501_3245cpz8_projection_creep ef210c0_12000_seed_00501.json 3
v26_s536_2431pt6_tube_dropout_creep ef210c0_12000_seed_00536.json 73
c80_s674_3069bph_creep eb43428_12000_seed_00674.json 98
c80_s678_18671_creep eb43428_12000_seed_00678.json 2
c80_s671_925_cylinder_dropout eb43428_end_seed_00671.json 11
b700_s713_3187_tube_flip_creep v12b700_12000_seed_00713.json 2
c80b4_s606_3068bpz2_creep c80b4_12000_seed_00606.json 46
c80b4_s614_6565_creep c80b4_end_seed_00614.json 26
EOF
$PY -c "
import json
for c in json.load(open('triage_cases.json')):
    seed=c['pile'].split('/')[0].replace('seed_00','s'); print(f\"triage_{c['class'].lower()}_{seed}_{c['name']} {c['state']} {c['body']}\")" >> $OUT/piles.txt
rm -f $OUT/piles.jsonl
cat $OUT/piles.txt | xargs -P 4 -L 1 sh -c 'echo "{\"scene\": \"$0\", \"probe\": $(nice -n 10 '$PY' oracle_seg_probe.py states/$1 $2 2>/dev/null | tail -1)}" >> '$OUT'/piles.jsonl'
# live-oracle scenes
L=$($PY -c "
import json,sys; sys.path.insert(0,'.'); import scenes
ref=json.load(open('coulomb_ref.json'))
print(','.join(n for n in ref if n in scenes.SCENES and not n.startswith(('v26_','c80','b700_','triage_'))))")
FASTTESTS_ORACLE_EXTRA='{"friction_model":"coulomb"}' nice -n 10 python3 run.py --wheel /mnt/dockyard/lego-robot-data/outputs/legophys-0.6.9-release/wheels/legophys-0.6.7-cp312-cp312-manylinux_2_35_aarch64.whl \
  --slow -j 4 --env FASTTESTS_GEOM_TOL=7.8e-8 --env 'FASTTESTS_ORACLE_EXTRA={"friction_model":"coulomb"}' --only $L --out $OUT/live > $OUT/live.log 2>&1
echo done
