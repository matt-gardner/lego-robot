# After R2's tests: R1's 148, then the winner's 148 once more (today's code and server) if there is time. All off by 23:55Z.
cd "$(dirname "$0")"; . ./env.sh
until grep -q "TESTS DONE" after-play2.log; do sleep 2; done
export COMMANDS=grasp TEST_KINDS="whole beside" UNTIL="2026-12-27 23:55" SLOTS=24
bash test29.sh sft-test29-6 dagger1=dagger-1/training/averaged; $PY -W ignore kinds29.py dagger1 clean dagger2
bash test29.sh sft-test29-6 cleancontrol=clean-corrections/training/averaged; $PY -W ignore kinds29.py cleancontrol clean dagger2
say "SECOND TESTS DONE"; gpu_busy
