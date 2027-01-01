#!/bin/bash
# usage: rl_sheets2.sh PART BATCH   Audits other-commands/rl-sft-2/PART and draws the good answers that no earlier batch has shown, in one process: results/content-audit/rl-sft-2-sheets/PART-BATCH-*.jpg. NICE (19).
P=$1; S=${ROOT:-rl-sft-2}; D=/mnt/data/lego-planner-takeover/other-commands/$S/$P; R=/tmp/audit/rows-$S-$P; W=/tmp/sheets-$S-$P; O=/mnt/data/lego-planner-takeover/results/content-audit/$S-sheets; mkdir -p $W $O $R; export NICE=${NICE:-19}
bash /tmp/audit/run.sh /tmp/audit/dagger_audit.py $D $R $D/left-out.txt || exit 1
touch $W/shown.txt; rm -rf $W/b$2; mkdir -p $W/b$2
ls $R | sed 's/.pkl//' | sort | grep -vxFf $W/shown.txt | grep -vxFf $D/left-out.txt > $W/new.txt
[ -s $W/new.txt ] || { echo "0 shown"; exit; }
while read -r t; do ln -s $R/$t.pkl $W/b$2/$t.pkl; done < $W/new.txt
bash /tmp/audit/run.sh /tmp/audit/dagger_sheets.py $W/b$2 $W/b$2/out > $W/b$2.log 2>&1
~/venvs/continue/bin/python - $W/b$2/out $O $P-$2 <<'P' && cat $W/new.txt >> $W/shown.txt
import sys,cv2,numpy as np
from pathlib import Path
p=[cv2.imread(str(x)) for x in sorted(Path(sys.argv[1]).glob('*.jpg'))]
assert p, 'nothing drawn'
for i in range(0,len(p),2):
    q=p[i:i+2]; h=max(x.shape[0] for x in q)
    f=f'{sys.argv[2]}/{sys.argv[3]}-{i//2:02d}.jpg'; cv2.imwrite(f,np.hstack([np.vstack([x,np.full((h-x.shape[0],x.shape[1],3),255,np.uint8)]) for x in q]),[cv2.IMWRITE_JPEG_QUALITY,85]); print(f)
P
echo "$(wc -l < $W/new.txt) new $(date -u +%T)"
