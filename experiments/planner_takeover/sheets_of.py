"""Sheets of recordings, four a sheet. usage: sheets_of.py DATA OUT_PREFIX RECORDING_FOLDER ..."""
import json
from pathlib import Path
import sys

import hand_sheets
import place_error
import cv2
import numpy as np


def main():
    data = Path(sys.argv[1])
    place_error.begin(data)
    rows = []
    for number, folder in enumerate(map(Path, sys.argv[3:]), 1):
        doc = json.loads((folder / 'trajectory.json').read_text())
        more = doc['correction'].get('elsewhere') or {}
        title = f"{number} {doc['pile_id']} {more.get('start') or doc['correction'].get('made')} {more.get('radius_m', 0) * 100:.0f} cm"
        print(title, doc['correction'].get('hemmed', {}).get('shift_mm', {}).get('largest', [])[:2], flush=True)
        rows.append(hand_sheets.row_of(data, folder, title))
        if len(rows) == 4 or number == len(sys.argv) - 3:
            cv2.imwrite(f'{sys.argv[2]}-{(number + 3) // 4}.png', np.vstack(rows)[..., ::-1])
            rows = []


if __name__ == '__main__':
    main()
