# Proves that gpu_busy sees a program started through $PY and by its full path, and no shell that only names one. CPU only, no real program runs.
cd /Users/matt/dockyard-data/host-runtimes/a2941810-211e-4467-a06a-390267873025/work; . ./env.sh
gpu_busy && { echo "a GPU program runs already: no test"; exit 1; }
bash -c 'sleep 6; : python validate.py play' & S=$!
sleep 1; gpu_busy && echo "WRONG: a shell counts" || echo "right: a shell that names one does not count"
for python in "$PY" "/Volumes/App Storage/lego-robot/code/lego-robot/.venv/bin/python"; do
  "$python" -c 'import time; time.sleep(4)' validate.py play & T=$!
  sleep 1; gpu_busy | grep -q "^$T " && echo "right: seen: $python" || echo "WRONG: missed: $python"
  wait $T
done
wait $S; gpu_busy && echo "WRONG: still there" || echo "right: nothing left"
