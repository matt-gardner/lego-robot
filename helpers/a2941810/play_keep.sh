#!/bin/bash
# Keeps the page's worker alive (262ce8a1, Jan 1 17:07Z): begins it again when it ends. To stop: touch play-worker-stop, then end the python process.
cd "$(dirname "$0")"; . ./env.sh; export LEGO_ROOT LEGO_PLANNER CODES PYTORCH_ENABLE_MPS_FALLBACK=0
F="$LEGO_ROOT/play/worker"; rm -f play-worker-stop
while [ ! -e play-worker-stop ]; do
  "$PY" -W ignore play_worker.py "$F" 2>&1 | grep --line-buffered -v -e objc -e jitc >> play-worker.log
  echo "$(date +%T) the worker ended, begins again" >> play-worker.log; sleep 2
done
