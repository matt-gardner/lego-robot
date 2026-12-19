# Leveling from the carried pose: three historical misses

All three original recordings/grades are unchanged. `hover_diagnostic.py` reads the last recorded transport observation (6–22 ms before the abort boundary) and uses the pinned native robot's FK/IK without taking any dynamics steps. These probes are not retries or behavior successes.

Preflight started from the pickup joint configuration, solved brick-center XY + signed normal along the descent column, and allowed the wrist to translate as the brick rotated. Execution instead transported using heading IK, then tried to rotate the brick to level while keeping the **measured grasp site fixed**. The live solver planned *all* level increments before executing any. Failure of an increment therefore left the whole correction unexecuted, not partially applied.

|Seed|Last transport sample (s)|Brick XY error (mm)|Face error (deg)|Largest abs. tracking error in first 5 joints (deg)|Old fixed-site IK first rejected step|Measured-body bridge hover height change (mm)|Largest planned joint change (deg)|
|---|---:|---:|---:|---:|---:|---:|---:|
|1867|16.100|16.319|17.992|3.352|5/5|−8|16.95|
|1948|16.800|2.847|7.244|0.546|2/2|−16|17.90|
|1842|18.334|1.682|19.979|0.534|2/5|−32|33.93|

Prospective ordinary recovery only: on **pre-motion fixed-site IK rejection**, use measured q and wrist-to-brick transform, target the original XY/face at a reachable hover height, check the held-brick swept geometry along the joint segment, then execute with the closed native servo and log measured joints/brick, slip checks, gap, XY and tilt. Abort rather than enter seating outside the existing face/load criteria. Paired and controlled paths are untouched. The FK bridge existed at each sampled pose, but no descent, clearance, rest or signed support follows from this offline check. Await a genuinely fresh live invocation and its episode receipts.
