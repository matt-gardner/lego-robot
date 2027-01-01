# Swaps night.sh for night2.sh while between.sh holds the queue. usage: swap.sh PID-OF-NIGHT
W=/Users/matt/dockyard-data/host-runtimes/a2941810-211e-4467-a06a-390267873025/work; cd $W; P=$1
case "$(ps -p $P -o command=)" in *"bash night.sh 0800"*) ;; *) echo "not night.sh: $P"; exit 1;; esac
while pgrep -f "^[^ ]*python[^ ]* .*validate.py play" > /dev/null || [ -e gallery-said-beside ]; do sleep 1; done
sleep 4; [ -e gallery-said-beside ] && { echo "too late"; exit 1; }
kill $P && echo "$(date +%T) night.sh ended, night2.sh takes over"
exec bash night2.sh 0800
