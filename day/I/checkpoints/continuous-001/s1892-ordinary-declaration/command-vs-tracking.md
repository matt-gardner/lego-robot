# s1892: the large upward excursion is tracking error, not a commanded lift

Frozen before carry: brick-origin XY (218.721, −87.884) mm, +X up, 25 feasible vertical probes from +47.479 to −0.500 mm relative to leveled table-rest height. These are geometric preflight samples, not time-indexed execution setpoints. In `pp_record._place` the execution waypoints instead keep the *grasp site* XY fixed, using the newly measured site after centering. From the saved boundary and replay joints we recover entry site (215.022, −86.149, 68.434) mm and 28 equal downward steps across 57.180 mm to Z 11.254 mm. No IK failure or early contact stop. Joint-space interpolation starts from the previous command, not the measured pose. FK of the actual recorded commands is preferable to treating these Cartesian waypoints as a motion trace.

Grasp-site height relative to its measured entry at 22.478 s, in mm. Each row aligns the last commanded tick k−1 (nominal q*, or servo setpoint after gravity feed-forward) with measured q after k completed ticks. The last column is the *observed brick* XY distance from the frozen goal, not the wrist origin’s distance.

|Time s / tick|Nominal FK ΔZ|After-feed-forward FK ΔZ|Measured FK ΔZ|Brick XY error mm|
|---|---:|---:|---:|---:|
|22.478 / 11239|−9.394|+0.013|0|0.278 (native boundary)|
|22.860 / 11430|−2.071|+7.482|−2.776|not a brick sample|
|23.000 / 11500|−10.476|−1.196|−2.395|0.970|
|23.034 / 11517|−12.410|−3.242|−1.263|2.165|
|23.134 / 11567|−18.194|−9.497|+0.545|5.546|
|23.300 / 11650|−27.010|−19.449|−0.311|11.123|
|23.634 / 11817|−37.428|−32.473|+62.655|29.215|
|24.068 / 12034|−52.750|−49.159|+142.302|7.171|

**Early command transient:** nominal FK moves up 7.323 mm from its own initially low target. The compensated target peaks 7.482 mm above measured entry, while the actual grasp site is then still 2.776 mm below entry. Thus the issued joint path is not a perfectly monotone Cartesian descent. But across the first sustained 2 mm crossing (23.000–23.034 s), nominal and compensated targets both move *down* as the measured site moves *up*. At 23.300 s the nominal FK, applied FK, and observed brick give 0.041 / 4.934 / 11.123 mm XY error respectively, using the reference brick-to-link transform for the first two. Feed-forward/setpoint offsets are material at the millimetre scale; neither target commands the later large lift.

**Wrist pose at peak brick height:** at 24.068 s the nominal, compensated and measured link-4 origins move by (+0.86,−0.42,−50.84), (+2.06,−1.01,−49.25), and (+6.79,−5.44,+49.09) mm from actual entry. Corresponding link-4 angular distances from actual entry are 1.38°, 0.54°, and 58.20°. With the reference brick-to-link offset, commanded ΔZ is −52.75 mm nominal or −49.06 mm after feed-forward; the brick actually rose 148.75 mm. The measured shoulder-lift angle was 66.15° below nominal at that sample (already 10.96° below at 23.300 s). Rotation plus translation of the badly mis-tracking wrist explains the height, not comparable brick-in-jaw travel. Commands and q identify the tracking failure, **not its underlying cause** (e.g. torque limits, contact loads or solver response). Nothing here establishes a particular actuator or physics defect.

Reproduce: `OPENBLAS_NUM_THREADS=1 .venv/bin/python day/I/s1892_command_fk.py <original episode directory>`. Exact episode, command, robot and native digests checked; scheduled replay joint file SHA `1a98a1a89b8752ab4fd5a62bd174fe85e36fa069343dc3b040825457b448c462`. FK of measured q matches all 69 original recorded wrist poses in the interval (<1e−8 m and <1e−7 rad). No world stepping, extra IK solve, new replay, retargeting or regrade. FK of an applied servo setpoint describes a reference, not a prediction that the plant should reach it instantaneously.
