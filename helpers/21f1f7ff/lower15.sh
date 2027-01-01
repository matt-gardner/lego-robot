cd /tmp/planner/loop-run; E=/mnt/data/lego-planner-takeover
export PYTHONWARNINGS=ignore PYTHONPATH=src:scripts:experiments/planner_takeover:/tmp/planner OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 SO101_ROBOT_ASSETS=$E/data/robot/assets SEEN_PIXELS=640 LEGOPHYS_CONTACT_THREADS=1 MUJOCO_GL=egl
exec nice -n 15 /home/claude/venv-planner/bin/python experiments/planner_takeover/lower_ways.py "$@"
