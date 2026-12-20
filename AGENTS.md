# Standing collection and training policy

These are operating requirements for coordinators, collectors, catalog builders and trainers, including replacement workers:

1. Train on all available demonstration data and ingest new recordings as they arrive. A static allowlist, previous checkpoint catalog, or earlier export is not the population. Track original IDs from collection through conversion, queueing and optimizer consumption. Surface and repair unreadable or unconvertible records; do not silently exclude them. Preserve outcome and provenance. Never report training examples as independent validation.
2. Keep two independent helper sessions actively generating fresh demonstrations at all times. A live session, replay verifier or backlog processor without a generator does not count. Keep active reservations disjoint and replenish before exhaustion. A previously recorded training pile can supply fresh episodes with a different target, initial state or command instance; do not require a globally unused pile, duplicate an old recording, or contaminate independent evaluation. Monitor progress and immediately restore a missing generator; report gaps honestly.
3. Use multi-worker, pile-resident data loading. Each worker keeps a pile loaded and produces every eligible non-overlapping window across every command recorded on that pile before rotating. Queue backpressure pauses the worker; it is not permission to drop samples. Carry remaining ready examples across rotations and batch/pass boundaries. The trainer draws 32 ready examples, targets eight per command, fills shortages from other ready examples, and charts substitutions per optimizer step. Do not assign workers by command or preselect exact batch IDs before rendering.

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
