# The loading part of a resume at a path with a space, on clones (no extra disk space), where the old place cannot be read. CPU only.
set -u
. /Users/matt/dockyard-data/host-runtimes/a2941810-211e-4467-a06a-390267873025/work/env.sh
OLD=$D; T="/private/tmp/App Storage"; N="$T/lego-robot-data"; [ -e "$T" ] && { echo "$T exists"; exit 1; }
mkdir -p "$N/data/collection-logs/episode-tests/a-train" "$N/data/collection-logs/episode-tests/a-eval" "$N/outputs/grasp-rl-1" "$N/data/sft" "$N/hf"; say "clones"
for x in piles robot engine trajectories .rust-pile-flat-index.json; do cp -Rc "$OLD/data/$x" "$N/data/"; done; cp -Rc $OLD/lego-canonical "$N/" 2>/dev/null; cp -Pc $OLD/data/catalog "$N/data/"; cp -Rc $OLD/hf/hub "$N/hf/"
cp -Rc $OLD/data/sft/{CURRENT.json,indexes,revisions} "$N/data/sft/"; cp -Rc $OLD/outputs/original-entity-sft-256-k "$N/outputs/"; cp -Rc $OLD/outputs/grasp-rl-1/{training,launcher-1} "$N/outputs/grasp-rl-1/"
touch "$N/data/collection-logs/episode-tests/a-train/ready.npz" "$N/data/collection-logs/episode-tests/a-eval/ready.npz"; for s in train eval; do echo t0k > "$N/data/collection-logs/episode-tests/a-$s-token.txt"; done
export LEGO_ROOT=$N HF_HOME="$N/hf" SO101_LDRAW_SOURCE="$N/data/catalog/source" PYTHONPATH=/Users/matt/lego-robot-rl-main/src
deny="(version 1)(allow default)(deny file-read* (subpath \"$OLD\"))"
say "loading"; sandbox-exec -p "$deny" nice $PY -W ignore $W/load_rehearsal.py "$T/saved" "$OLD" 2>&1 | grep -v "jitc\|objc\|WARNING:lerobot\|Reducing\|Loading weights"
say "resume script up to the launch"
grep -v 'a trainer is running' $W/resume_rl.sh | sed 's#^\$PY scripts/sync_gpu_dashboard.py.*#say "would launch"; $PY -c "import json,sys;d=json.load(open(sys.argv[1]));print(*d[\\"argv\\"][3:],d[\\"env\\"][\\"HF_HOME\\"],sep=chr(10))" "$O/prepared.json"#; s#cd /Users/matt/lego-robot-episodes#cd /tmp#' > "$T/resume.sh"
TOKEN=t0k sandbox-exec -p "$deny" bash "$T/resume.sh" "$N" a-train a-eval 2>&1 | cut -c1-170
rm -rf "$T"; say "removed"
