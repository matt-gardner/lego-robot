# Standing collection and training policy

These are operating requirements for coordinators, collectors, catalog builders and trainers, including replacement workers:

1. Train on all available demonstration data and ingest new recordings as they arrive. A static allowlist, previous checkpoint catalog, or earlier export is not the population. Track original IDs from collection through conversion, queueing and optimizer consumption. Surface and repair unreadable or unconvertible records; do not silently exclude them. Preserve outcome and provenance. Never report training examples as independent validation.
2. Bulk demonstration collection is paused: Matt judged the data sufficient on 24 December 2026. Planner runs that the DAgger loop needs are not bulk collection and need no further approval: starting positions and proofs that a practice task is possible, corrections, and paired scenes, on any training pile. Keep start-only runs out of the training sets. When collection runs again, keep active reservations disjoint and replenish before exhaustion. A previously recorded training pile can supply fresh episodes with a different target, initial state or command instance; do not require a globally unused pile, duplicate an old recording, or contaminate independent evaluation.
3. Use several render workers in parallel with training. Every pass renders every window it planned, across every command and recording. Windows do not overlap within a pass, except that recordings with a different command, target or goal are different examples even where their motion is the same. Any worker takes the next window from any pile, so each batch mixes piles and commands; the earlier rule to finish one pile before rotating existed because changing piles took 30 seconds, and it now takes about 0.02 seconds. Queue backpressure pauses the workers; it is not permission to drop samples. Carry remaining ready examples across batch and pass boundaries. The trainer draws 32 ready examples, targets eight per command, fills shortages from other ready examples, and charts substitutions per optimizer step. Do not assign workers by command or preselect exact batch IDs before rendering.

# GPU training

Launch prepared direct GPU training through
`scripts/sync_gpu_dashboard.py --launch-command <remote-command.json>` with the
run's connection, container, output and job arguments documented in README.md.
This launch path automatically starts persistent dashboard mirroring every
20 seconds. Do not start a bare trainer and leave dashboard activation as a
separate manual step, or substitute a five-minute monitoring cron for this
mirror. Run the launcher as a persistent background process and verify its
first successful refresh. Reconcile an existing trainer before retrying;
never restart or duplicate it just to attach the dashboard.
