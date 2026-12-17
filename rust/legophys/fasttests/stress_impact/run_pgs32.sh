#!/bin/bash
# pgs 64/128 probe on s946, then 30 s pgs32 Rapier trajectories on the 11 worst rl-rest piles + s1030 + s1151.
cd /mnt/dockyard/lego-robot-data/outputs/physics-stress-impact
R=/mnt/dockyard/lego-robot-data/lego-canonical/piles-rust-v13-0612-list26
PY=/workspace/lego-venv-0613/bin/python
P=$R/batch_910-949/seed_00946/pile_0001
nice $PY rapier_probe.py $P 3068bpg3 3 '{"name":"pgs64","extra":{"friction_model":"coulomb","pgs_iterations":64}}' >> probe/probe.jsonl 2>> probe/errors.log &
nice $PY rapier_probe.py $P 3068bpg3 3 '{"name":"pgs128","extra":{"friction_model":"coulomb","pgs_iterations":128}}' >> probe/probe.jsonl 2>> probe/errors.log
wait
{ grep -v seed_01211 rl-rest/rapier-worst.txt; echo $R/batch_1030-1069/seed_01030/pile_0001; echo $R/batch_1150-1189/seed_01151/pile_0001; } > rl-rest/rapier-pgs32-list.txt
cat rl-rest/rapier-pgs32-list.txt | xargs -P 2 -I{} bash -c 'RAPIER_EXTRA="{\"pgs_iterations\":32}" nice /workspace/lego-venv-0613/bin/python rapier_traj.py {} cold 30 >> rl-rest/rapier-traj-pgs32.jsonl 2>> rl-rest/errors.log'
echo fin
