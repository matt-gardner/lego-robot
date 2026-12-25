"""Whether correction sets keep to their piles: training sets avoid reserved piles, evaluation sets use present validation piles.

usage: check_set_piles.py DATA SETS NAME [NAME ...]     (SETS is the folder that holds the sets, for example data/corrections)

A set whose name begins with EVALUATION-ONLY is taken for an evaluation set.
"""
import json
from pathlib import Path
import sys

import other_targets


def main():
    data, sets = Path(sys.argv[1]), Path(sys.argv[2])
    names, hashes = other_targets.reserved_piles(data)
    present = set(other_targets.evaluation_piles(data))
    print(len(names), 'reserved piles,', len(present), 'present validation piles', flush=True)
    for name in sys.argv[3:]:
        docs = [json.loads(path.read_text()) for path in (sets / name / 'trajectories').glob('*/traj_*/trajectory.json')]
        evaluation = name.startswith('EVALUATION-ONLY')
        wrong = {doc['pile_id'] for doc in docs if (doc['pile_id'] not in present if evaluation else doc['pile_id'] in names or doc['pile_sha256'] in hashes)}
        print(name, len(docs), 'recordings', len({doc['pile_id'] for doc in docs}), 'piles; wrong piles', sorted(wrong), '; marked evaluation only', sum(doc['correction'].get('use') == 'evaluation only' for doc in docs), flush=True)


if __name__ == '__main__':
    main()
