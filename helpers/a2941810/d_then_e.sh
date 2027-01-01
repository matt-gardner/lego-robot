# D, then E; if E ends before its first scoring, C in its place. usage: d_then_e.sh      needs coordinator-said-go and gallery-said-free
cd /Users/matt/dockyard-data/host-runtimes/a2941810-211e-4467-a06a-390267873025/work
X="/Volumes/App Storage/lego-robot-data/outputs"; E=test-150-E-closing-pairs
bash two_tests.sh test-150-D-less-closing $E
if [ ! -e "$X/$E/training/kept/013183/averaged/model.pt" ] && [ ! -e gallery-wants-gpu ] && [ -e "$X/test-150-D-less-closing/training/kept/013183/averaged/model.pt" ]; then
  echo "E did not get through: C instead"; touch coordinator-said-go gallery-said-free; bash two_tests.sh test-150-C-weaker-pull-without-near-turns
fi
echo "BOTH TESTS OVER $(date +%T)"
