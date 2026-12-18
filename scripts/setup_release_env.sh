#!/bin/bash
# Build the two venvs a release needs, from one wheel, and print the values the launchers want.
#   <prefix>-prod   : wheel + /workspace/v0618 deps (pile production; same as /workspace/vexact)
#   <prefix>-census : wheel + v0618 deps + venv-jaw deps + scipy (census, dense-pick harness, trajectory collection)
# Checks: the wheel's sha256 matches SHA256SUMS next to it (if present); the native sha is identical in both venvs; and
# LEGOPHYS_CONFIG reports profile=exact (PROFILE=exact), GEN_SETTLE_SWITCH=1 and STICK_R1=1 when requested.
# Never touches existing venvs: refuses if either target exists.
# usage: setup_release_env.sh WHEEL_PATH PREFIX   (e.g. /workspace/vexact-final)
set -euo pipefail
WHEEL=${1:?wheel}; P=${2:?prefix}
test -f "$WHEEL"
for d in "$P-prod" "$P-census"; do test ! -e "$d" || { echo "$d exists; refusing"; exit 1; }; done
WSHA=$(sha256sum "$WHEEL" | cut -c1-64)
SUMS="$(dirname "$WHEEL")/SHA256SUMS"
if test -f "$SUMS"; then grep -q "$WSHA  $(basename "$WHEEL")" "$SUMS" || { echo "wheel sha $WSHA not in $SUMS"; exit 1; }; fi
/workspace/v0618/bin/pip freeze | grep -v '^legophys' > /tmp/req-prod.$$
/workspace/venv-jaw/bin/pip freeze | grep -v '^legophys' > /tmp/req-jaw.$$
python3.12 -m venv "$P-prod"; "$P-prod/bin/pip" -q install "$WHEEL" -r /tmp/req-prod.$$
python3.12 -m venv "$P-census"; "$P-census/bin/pip" -q install "$WHEEL" -r /tmp/req-prod.$$ -r /tmp/req-jaw.$$ scipy
rm -f /tmp/req-prod.$$ /tmp/req-jaw.$$
nat() { "$1" -c "import legophys._native as n,hashlib;print(hashlib.sha256(open(n.__file__,'rb').read()).hexdigest())" 2>/dev/null; }
N1=$(nat "$P-prod/bin/python"); N2=$(nat "$P-census/bin/python")
test "$N1" = "$N2" || { echo "native differs between venvs: $N1 vs $N2"; exit 1; }
cfg() { env "$@" "$P-prod/bin/python" -c "import legophys._native" 2>&1 | grep LEGOPHYS_CONFIG; }
C1=$(cfg LEGOPHYS_PROFILE=exact); C2=$(cfg LEGOPHYS_GEN_SETTLE_SWITCH=1); C3=$(cfg LEGOPHYS_PROFILE=exact LEGOPHYS_STICK_R1=1)
echo "$C1" | grep -q "profile=exact" && echo "$C2" | grep -q "GEN_SETTLE_SWITCH=1" && echo "$C3" | grep -q "STICK_R1=1" \
  || { echo "CONFIG check failed:"; echo "$C1"; echo "$C2"; echo "$C3"; exit 1; }
VER=$("$P-prod/bin/python" -c "import legophys;print(legophys.__version__)" 2>/dev/null)
echo "OK legophys $VER"
echo "NATIVE=$N1"
echo "WHEEL=$(basename "$WHEEL"):$WSHA"
echo "PY_PROD=$P-prod/bin/python"
echo "PY_CENSUS=$P-census/bin/python"
echo "CONFIG exact: $C1"
echo "CONFIG gen:   $C2"
