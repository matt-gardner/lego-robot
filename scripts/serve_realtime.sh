#!/bin/bash
# serve_realtime.sh DATA EXCHANGE MODE PROCESSES SLOTS [PREPARERS]      The episode server with the real-time physics engine, one thread per episode.
# As serve_0624.sh, but it runs the checkout it lies in, takes the engine from WHEELS and keeps a start cache of its own.
# EXCHANGE: an empty folder, or a name below DATA/collection-logs/episode-tests. MODE: training or evaluation.
# Before it: STATES=1 keeps the states of failed attempts, LIMIT physics seconds before an attempt is given up, NICE, PYTHON.
# The code names the engine by its checksum (ENGINE_SHA256 in src/so101/demo_recorder.py); it ends with an error if that build or a setting is not what runs.
cd "$(dirname "$0")/.." || exit 1
P=/mnt/data/lego-planner-takeover
export SO101_ROBOT_ASSETS=$P/data/robot/assets SO101_LDRAW_SOURCE=$P/data/catalog/source PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:scripts
unset ${!LEGOPHYS_@}
export LEGOPHYS_CONTACT_THREADS=1
case "$2" in /*) exchange=$2 ;; *) exchange=/mnt/dockyard/lego-robot-data/data/collection-logs/episode-tests/$2 ;; esac
cache=${CACHE:-/home/claude/start-cache-realtime}
mkdir -p "$cache" "$exchange"
exec nice -n "${NICE:-0}" "${PYTHON:-/home/claude/.dockyard-venvs/lego-readers/bin/python}" scripts/serve_episodes.py "$1" "$exchange" --mode "$3" --processes "$4" --slots "$5" --preparers "${6:-4}" --touches ${STATES:+--states} --cache "$cache" --wheels "${WHEELS:-/mnt/dockyard/lego-robot-data/data/engine/rc5}" --time-limit "${LIMIT:-3600}" --idle-limit 86400
