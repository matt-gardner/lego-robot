# s1900 moved relative to the wrist before and after the carry stop

Original episode SHA `45ec108b8216300bbe7305ef7514095acd5ade0c86dd75a20f6178c9dc10a6bf`. Read-only `day/I/carry_abort_evidence.py <episode-dir>` compares the target origin in the measured link-4 frame against its pose at the exact prefix boundary (9.600 s). No new dynamics replay. Relative rotation/path use the same measured link frame, not wrist translation alone.

This **was** a live translated-hover invocation. Fixed-site leveling rejected the 10.147° starting face as IK-unreachable. The bridge selected the −16 mm candidate (planned peak joint change 71.427°); 138 tracking samples from 16.900 to 19.638 s establish execution, not just planning. The last bridge sample was still 77.700 mm above the table, XY error 4.049 mm and face error 6.796°. It did not complete the bridge or enter descent.

|Sustained wrist-relative shift|Bracket in recorded samples (s)|Completed ticks at 2 ms|
|---|---|---|
|0.25 mm|18.734–18.768|9367–9384|
|0.50 mm|19.334–19.368|9667–9684|
|1 mm|19.368–19.400|9684–9700|
|2 mm|19.468–19.500|9734–9750|
|4 mm|19.634–19.668|9817–9834|

**Not a static shifted grip at the abort.** Across the 4 mm bracket shift grew 3.912→4.228 mm; the recorded stop was inside it at 19.656 s (tick 9828). In the next recorded 0.232 s, relative translation traced another 1.767 mm and rotation 1.285°; shift reached 5.938 mm from its pickup value. **It subsequently became much quieter:** during the last 0.500 s the translation path was just 0.066 mm and relative rotation 0.221°, ending 5.873 mm from the original transform. All 332 recorded bins included both jaws; both jaws also contacted the target at the exact stop boundary. Bins cannot exclude shorter contact interruptions or establish which branch held on every tick of the 10-tick guard. No evidence of the brick falling free, and no evidence that simply ignoring the guard during the moving bridge would have worked.

No release or withdrawal. Last native endpoint: XY 4.066 mm, face 6.149°; `opening_transfer.json` has zero rows. No regrade, no new success, no conclusion about near-surface opening. Scheduled independent replay and grounding remain separate.
