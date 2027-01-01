"""usage: dagger_sheets.py ROWS_DIR OUT_DIR [COUNT]  (run by run.sh) Contact sheets (sheets.py) of a round's answers, from the rows that dagger_audit.py keeps one by one."""
from pathlib import Path
import pickle
import sys
import tempfile

import sheets

rows = [pickle.loads(path.read_bytes()) for path in sorted(Path(sys.argv[1]).glob('*.pkl'))]
with tempfile.TemporaryDirectory(prefix='corrections-') as folder:
    (Path(folder) / 'rows.pkl').write_bytes(pickle.dumps(rows))
    sys.argv = ['sheets.py', folder, sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else str(len(rows))]
    sheets.main()
