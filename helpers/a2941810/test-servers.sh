# Read by slot.sh when the tests begin, so it may change while the training runs. Names below the episode-tests folder; slots used at the same time.
EVAL_SERVER=sft-eval-14
TEST_SERVER=sft-test29-9
TEST_SLOTS=24
for i in $(seq 1 120); do [ -d "$E/$EVAL_SERVER" ] && break; sleep 1; done  # It starts only after the play is closed.
