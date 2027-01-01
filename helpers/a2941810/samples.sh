# The coordinator's 18 review videos, after the trainer check and before the comparison. Log: samples.log
set -u
. /Users/matt/dockyard-data/host-runtimes/a2941810-211e-4467-a06a-390267873025/work/env.sh
cd /Users/matt/lego-robot-episodes; export PYTHONPATH=src; O=$D/review/samples-20261224
until grep -q "rl-check-resume done\|rl-check-train done, status [1-9]" $W/check.log; do sleep 1; done
sleep 5; say "videos begin"
$PY -W ignore scripts/render_recordings.py $D/data $O --every 2 \
 pile_0357/traj_fb64c915c9d0a2bd6312 pile_0861/traj_44fc3a194c54720ec83e pile_0915/traj_c43c495cdfcff37e1bad pile_1104/traj_c5f15d156adc71431f1f pile_0946/traj_7b45c870c38e3d72d309 \
 pile_0632/traj_bd46a7fae21e782cfe7b pile_0021/traj_788b88036743fa85fd8e pile_0751/traj_0c7acfe49995d881875b pile_1244/traj_b9710d6c763cbc28ec0e pile_1269/traj_62517b8fc48e1fc6a019 \
 pile_0791/traj_25b61502939a6967105b pile_0326/traj_c0cbdb062dc39a52bd8e pile_0010/traj_88924438a36546db800c pile_0850/traj_1103efb2f2e4f6684b29 pile_0127/traj_18bcf97bde1e2ab774ca \
 pile_0371/traj_ea2d83c3a7049b199bd8 pile_1955/traj_3a3d23aa293755aa2cc8 pile_1931/traj_5e98d948bba9c5ab3cd7 2>&1 | grep -v "objc\|jitc"
say "videos done, status ${PIPESTATUS[0]}"; chmod a+r $O/*.mp4; touch $W/samples_done
