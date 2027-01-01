# Rehearsal on a clone in /private/tmp; the live data are not touched.
S=/Library/MgardnerWeb/private/data/lego-robot-data.internal/data; R=/private/tmp/swap-rehearsal; W=/Users/matt/dockyard-data/host-runtimes/a2941810-211e-4467-a06a-390267873025/work/push-swap; rm -rf $R; mkdir -p $R/data $R/home
for x in trajectories piles robot engine sft .rust-pile-flat-index.json; do cp -c -R $S/$x $R/data/; done; mkdir $R/data/collection-logs; cp $S/collection-logs/push-repl* $R/data/collection-logs/; ln -s $S/../lego-canonical/pieces $R/data/catalog
export SWAP_HOME=$R/home SWAP_REHEARSAL=1 PYTHONUNBUFFERED=1
for x in "plan" "run GO" "undo GO"; do echo "## $x $(date +%T)"; nice -n 15 /Users/matt/lego-robot/.venv/bin/python -W ignore $W/swap.py $R/data $x; done
bad=0; for n in $(cat $R/home/26b4d53c83e7/replaced.txt $R/home/26b4d53c83e7/rejected.txt); do cmp -s $S/trajectories/$n/trajectory.json $R/data/trajectories/$n/trajectory.json || bad=$((bad+1)); done; echo "marks that differ after undo: $bad"; cat $R/data/sft/CURRENT.json; echo; date
