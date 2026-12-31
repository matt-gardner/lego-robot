"""What the plan page shows about the attempts made between blocks of training: the rows of the newest run's plays.jsonl."""
from so101.rl_training_dashboard import _finite, _lines


def loop_page(root):
    """One row a round, in order. A round played again after a restart counts once, with its last row."""
    logs = [(path.stat().st_mtime, path) for path in root.glob('*/plays.jsonl') if path.is_file()]
    if not logs:
        return dict(run=None, rounds=[])
    path = max(logs)[1]
    rounds = {row['round']: row for row in _lines(path) if isinstance(row, dict) and 'round' in row}
    return _finite(dict(run=path.parent.name, rounds=[rounds[number] for number in sorted(rounds)]))
