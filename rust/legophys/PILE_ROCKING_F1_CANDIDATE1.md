# F1 candidate 1 (frozen before physical rerun)

Diagnosis from the read-only audit (baseline/read-only-analysis.json):

- Rows with a gap greater than 5 µm are discarded, even when the witness lies inside the 20 µm prediction band.
- With only an edge pair eligible, gravity spins the box about that edge for one tick: alpha ≈ m g d / I_edge, which gives ≈ 0.73 rad/s at dt 2 ms. This matches the observed "kick".
- The far corner then travels ≈ 76 µm in one tick, penetrates, and gets a translation-only push that lifts the opposite corners past 5 µm. The cycle then repeats.

Candidate: build on B's F2 speculative row law (Contact.bias = gap/dt, no warm start, no friction). Apply it to every catalog-pile witness with 5 µm < gap ≤ prediction, including static-face rows and slow bodies.

- No settings, gate, solver iteration or geometry change.
- Legacy (non-catalog) scenes are unchanged.

GREEN (unchanged repro002/3000 ticks/gate):

- path settles;
- last-1 s speed ≤ 1e-4 m/s and spin ≤ 0.003 rad/s;
- terminal overlap ≤ 1e-5 m.

Controls:

- lib.rs speculative unit test;
- check_api, check_catalog and check_settlement byte comparison against 0.6.3 (legacy path);
- B's F2 regression;
- the helper B cylinder spin-up repro, reported before/after.

One run each; an unexpected error means STOP.
