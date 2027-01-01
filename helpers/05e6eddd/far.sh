#!/bin/bash
# usage: far.sh OUT ARGUMENTS...   playm.sh --far with checkout lego-matt (rc6, as the loop plays). By until.sh.
export CHECKOUT=/workspace/lego-matt; out=$1; shift
exec bash /tmp/audit/playm.sh $out --far "$@"
