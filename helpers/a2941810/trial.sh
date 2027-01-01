# The small trial beside the Gallery: loads at START (HHMMSS), gives everything back after SECONDS. usage: trial.sh START SECONDS
W=/Users/matt/dockyard-data/host-runtimes/a2941810-211e-4467-a06a-390267873025/work; L=$W/rollouts-1b.log
while [ $(date +%H%M%S) -lt $1 ]; do sleep 1; done
[ "$(pgrep -f 'python.*rollouts.py play' | wc -l)" -ge 1 ] || { echo "the player is not there"; exit 1; }
n=$(grep -c "memory given back" $L); touch $W/rollouts_go; rm -f $W/rollouts_off; echo "loading $(date +%T), swap $(sysctl -n vm.swapusage)"
end=$(($(date +%s) + $2)); while [ $(date +%s) -lt $end ] && [ ! -e $W/rollouts_off ]; do sleep 1; done
touch $W/rollouts_off; rm -f $W/rollouts_go; echo "stop asked $(date +%T)"
for i in $(seq 1 90); do [ "$(grep -c 'memory given back' $L)" -gt $n ] && break; sleep 1; done
echo "memory back $(date +%T), swap $(sysctl -n vm.swapusage)"; pgrep -fl spawn_main | cut -c1-80; wc -l < $W/rollouts-1/attempts.jsonl
