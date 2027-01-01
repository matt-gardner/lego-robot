#!/bin/bash
# usage: wrong.sh OUT ARGUMENTS...   playm.sh --wrong with checkout lego-wrong (rc5; the hand leaves a wrong piece within its joints' limits). By until.sh.
export CHECKOUT=/workspace/lego-wrong; out=$1; shift
exec bash /tmp/audit/playm.sh $out --wrong "$@"
