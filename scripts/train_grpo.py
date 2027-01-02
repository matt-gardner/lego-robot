"""The RL trainer. usage: train_grpo.py SETTINGS.toml RUN-FOLDER UNTIL-UPDATE [STOP-FILE ...]

Everything about a run is in its SETTINGS.toml (see so101.grpo.Settings). It goes on from RUN-FOLDER/state.pt if there is one.
RUN-FOLDER/STOP, or any of the files named, ends it after the update. RUN-FOLDER gets settings.jsonl (one line a start of the trainer), log.jsonl (one a try of an update), state.pt, weights-N and weights-N-mean."""
import sys

from so101.grpo import Trainer, read_settings

if __name__ == '__main__':
    if len(sys.argv) < 4:
        raise SystemExit(__doc__)
    settings, out, until, *stop = sys.argv[1:]
    Trainer(read_settings(settings), out, stop).run(int(until))
