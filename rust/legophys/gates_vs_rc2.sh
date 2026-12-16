#!/bin/bash
# Independent gates for a release wheel vs rc2. usage: gates_vs_rc2.sh WHEEL OUTDIR
set -u
W=$1; O=$2; mkdir -p $O
Py=/workspace/lego-physics-reliability/.venv/bin/python
Q=/workspace/lego-physics-simpf/rust/legophys
FT=/workspace/wt-ft-suite2/rust/legophys/fasttests
R=${BASE:-/mnt/dockyard/lego-robot-data/outputs/physics-stress-robust/rc2/legophys-0.6.12-cp312-cp312-manylinux_2_35_aarch64.whl}
L=/mnt/dockyard/lego-robot-data/lego-canonical/piles-rust-v13-0612-list26
for tag in cand rc2; do
  whl=$W; [ $tag = rc2 ] && whl=$R
  rm -rf /tmp/g-$tag && mkdir /tmp/g-$tag && (cd /tmp/g-$tag && unzip -q $whl)
done
cd $FT
for tag in cand rc2; do
  P=/tmp/g-$tag
  ( PYTHONPATH=$P $Py $Q/pump_gates.py > $O/pump_$tag.txt 2>&1 ) &
  ( PYTHONPATH=$P $Py $Q/body_rise.py /mnt/dockyard/lego-robot-data/outputs/physics-a-wheels/cyl-rim/gen-s1003-sw8/failed_attempt_s1003_0001 11 > $O/tile_$tag.txt 2>&1 ) &
  ( for s in batch_950-989/seed_00988/failed_attempt_s988_0001 batch_1070-1109/seed_01074/failed_attempt_s1074_0001; do
      PYTHONPATH=$P $Py $Q/cold_continue.py $L/$s 2>&1 | tail -1 | sed "s|^|${s##*/}: |"; done > $O/known_open_$tag.txt ) &
  ( PYTHONPATH=$P $Py rim_bar_ens.py 20 2>&1 | tail -1 > $O/rimbar_$tag.json ) &
done
( $Py rolling_sweep.py $W cand 2>&1 | tail -1 > $O/rolling_cand.json ) &
( $Py rolling_sweep.py $R rc2 2>&1 | tail -1 > $O/rolling_rc2.json ) &
wait
SHA=$(sha256sum /tmp/g-cand/legophys/_native*.so | cut -d' ' -f1)
cd /workspace/wt-rc/rust/legophys && touch src/lib.rs
BIN=$(RUSTFLAGS='-C link-arg=/usr/lib/aarch64-linux-gnu/libpython3.12.so' CARGO_TARGET_DIR=/tmp/tgt-rc-py cargo test --locked --offline --release --features python --lib --no-run 2>&1 | grep -o '/tmp/tgt-rc-py/release/deps/legophys-[0-9a-f]*' | tail -1)
VER=$(ls /tmp/g-cand | grep -o 'legophys-[0-9.]*\.dist' | head -1 | sed 's/legophys-//;s/\.dist//')
$Py accept_068.py --pkg /tmp/g-cand --native-sha $SHA --version $VER --out $O/accept --test-binary $BIN > $O/accept.txt 2>&1
echo "accept rc=$?" >> $O/accept.txt
echo ALLDONE
