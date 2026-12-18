"""Independent low-cost status and causal readback monitor; do not generate or replay."""
import time
from shard_c_post import status,cutoff,OUT
from shard_f_input_audit import audit
while time.time()<cutoff+3600:
 status()
 for m in sorted(OUT.glob('F-*/manifest.json')):
  d=m.parent
  if not (d/'causal_readback.json').exists() and all((d/k).exists() for k in ('episode.proprio.npz','episode.applied.npz','inputs.receipt.json','public_command.json','verify.done.json')):audit(d)
 time.sleep(10)
