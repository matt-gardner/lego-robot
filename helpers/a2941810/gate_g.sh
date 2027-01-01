# Closing and steadiness of G on the free GPU, just before the launch; 670 is in both files already. usage: gate_g.sh
set -u
W=/Users/matt/dockyard-data/host-runtimes/a2941810-211e-4467-a06a-390267873025/work; cd $W; . ./env.sh
[ -e gallery-said-free ] || { echo "the Gallery has not said free"; exit 1; }
pgrep -f "^[^ ]*python[^ ]* .*(rollouts.py play|validate.py play|so101.train_entity_sim|closing.py score|mirror.py score)" > /dev/null && { echo "another GPU program runs"; exit 1; }
rm -f rollouts_off rollouts_finish
cp closing-4.npz closing-G.npz; cp mirror-4.npz mirror-G.npz  # The earlier results stay as they are.
G=G=depth-mask-image/training/averaged
echo "$(date +%T) closing"; $PY -W ignore closing.py score closing-G.npz $G 2>&1 | grep -v objc; $PY -W ignore closing.py read closing-G.npz s670 2>&1 | grep -v objc
echo "$(date +%T) steadiness"; $PY -W ignore mirror.py score mirror-G.npz $G 2>&1 | grep -v objc; $PY -W ignore mirror.py read mirror-G.npz s670 2>&1 | grep -v objc
echo "$(date +%T) GATE DONE"
