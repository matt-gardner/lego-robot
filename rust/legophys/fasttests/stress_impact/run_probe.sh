#!/bin/bash
# Oracle-config probe: s946 and s1016, T=3 s, last-2 s motion. Results -> probe/probe.jsonl
cd /mnt/dockyard/lego-robot-data/outputs/physics-stress-impact
R=/mnt/dockyard/lego-robot-data/lego-canonical/piles-rust-v13-0612-list26
PY=/workspace/lego-venv-0613/bin/python
T=${T:-3}
run() { timeout 3000 nice $PY rapier_probe.py "$@" >> probe/probe.jsonl 2>> probe/errors.log; }
for pc in "$R/batch_910-949/seed_00946/pile_0001 3068bpg3" "$R/batch_990-1029/seed_01016/pile_0001 3005pz1"; do
  set -- $pc; P=$1; C=$2
  ( run $P $C $T '{"name":"default","extra":{"friction_model":"coulomb"}}'
    run $P $C $T '{"name":"substeps16","extra":{"friction_model":"coulomb","solver_iterations":16}}'
    run $P $C $T '{"name":"substeps32","extra":{"friction_model":"coulomb","solver_iterations":32}}'
    run $P $C $T '{"name":"lu016_300hz","extra":{"friction_model":"coulomb","length_unit":0.016,"contact_hz":300}}' ) &
  ( run $P $C $T '{"name":"pgs8","extra":{"friction_model":"coulomb","pgs_iterations":8}}'
    run $P $C $T '{"name":"pgs32","extra":{"friction_model":"coulomb","pgs_iterations":32}}'
    run $P $C $T '{"name":"default_finalvel","extra":{"friction_model":"coulomb"}}' --finalvel
    run $P $C $T '{"name":"hires_subset005","extra":{"friction_model":"coulomb"},"tol":7.8e-8,"subset_m":0.05}' ) &
  wait
done
echo fin
