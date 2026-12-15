# Deterministic packet materialization — before shared-core implementation/run

Frozen plan d0f0634c4b1736e2e36ea98fdd4ddecd89088e1f (SHA256
27fd7649f45c590f4e72e314f36988b875cbc7d32ad300b9c47524b10a73b7ba) pins actual
raw LocalBegin/512expected/LocalEnd source packets BEFORE extractor implementation.

Extractor follows exactly those selectors/fields/rawbit rules. Sole read-only
projection job command-c7a16245-25ec-4830-9435-a11cca5ff393 exit0. No row-core,
World/Robot/model constructor, step, FK/geometry or native state load.

New owned input root:
`/mnt/dockyard/lego-robot-data/outputs/physics-target52-reliability/original05-local256-numeric-001/input-001/`

- input.json43,452B SHA256
  1c61824aaf7de614167caaa92a0fc7f5711c12ba991f4f1722d9703b3686e5cb
- expected.json360,353B SHA256
  5365be47b28e8f9e06eaa513a6cc2579dcfc95b1dd67556749dd005a392272c8
- provenance.json SHA256
  29e674723c6d36e39eb0ee9ea97ab1b9a28e4787d952d8966834cefabe79c311
- Raw LocalBegin/LocalEnd/RootSolveEnd header+payload files and exact512record
  concatenation preserved; concatenation SHA matches frozen1aa0e4d… exactly.

Every static row/operator/slot, body mass/inertia, inactive body state, q and
captured original/legacy/paired context was checked EXACTLY across all512states
and LocalEnd before reducing expected files to mutable numeric components.
Experimental flags/counters OFF/zero verified from actual captured boundary
observations. Raw numbers are16hex f64 bits, no decimal float parsing or rounding.
The expected sequence is chained exactly, initialBegin==input and finalEnd==
LocalEnd, every expected update above original squared1e-12 stop threshold.

These are numeric protocols, NOT native World snapshots. No original artifacts
edited. SHA pins/provenance will be rechecked before the ONE separately staged
numeric baseline after build/PURE qualification. This materialization is not that
baseline; actual original-row sweeps so far0. No solver/candidate/root trial.
