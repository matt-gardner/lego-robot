# s1892: off-goal drift began with the wrist trajectory

Read-only analysis of the original 12,889-tick exact replay; episode SHA 26020a94af3e203c8219557870f9741d9c1fd82216c72a56ae242e48ca479443. Reproduce via `day/I/descent_evidence.py <original episode directory>`. Reference transform is the first recorded descent sample (22.500 s, tick 11250), 22 ms after the exact phase boundary. Compare measured brick origin with the prediction obtained by transporting that initial brick-to-link-4 transform using the measured link-4 pose (rotation *and* translation).

|Sustained XY threshold|Time bracket (s)|Completed native ticks|Observed error before → after (mm)|Brick motion relative to wrist at upper sample (mm, 3-D)|
|---|---|---|---|---|
|2 mm|23.000–23.034|11500–11517|0.970 → 2.165|0.00057|
|5 mm|23.100–23.134|11550–11567|4.457 → 5.546|0.00114|
|10 mm|24.068–24.100|12034–12050|7.171 → 10.940|0.748|

The first (not sustained) sample above 10 mm was much earlier: 23.300 s, tick 11650, 11.123 mm off goal with only 0.0028 mm wrist-relative movement. During nominal descent the brick origin actually rose as much as 148.752 mm above the reference at 24.068 s; the rigid prediction at that sample rose 149.265 mm. Thus the large excursion is present in the *measured carrier trajectory*, not explained by a brick simply slipping out of stationary jaws. This does not identify why the wrist took that path.

Last observed sample before seating (24.768 s, tick 12384): actual brick ΔXY (+15.413, −19.822) mm vs rigidly carried prediction (+17.022, −20.734) mm and wrist-origin ΔXY (+10.264, −11.880) mm. Brick minus rigid prediction is (−1.609,+0.911) mm in XY, 2.393 mm overall with 0.984° relative rotation. Secondary in-grip movement is measurable by then, but does not explain most of the 25.134 mm error. At the actual first seat sample 10 ms later, error was 25.208 mm, bottom gap 56.670 mm and signed table load zero. The guard never opened the jaws; all final 500 ticks had zero upward table impulse. No supported rest or training admission.

Jaw evidence: 68/69 camera intervals included named links 4 and 5, one ending 23.634 s (tick 11817) included only link 5; relative displacement there was 0.027 mm. These are unions of contacts over bins: simultaneous contact, contact force, and transient slips within 32–34 ms intervals cannot be determined. Nor do we interpolate wrist poses over the first 22 ms or last 10 ms. Fixed-site leveling had already succeeded (62.544°→0.736°); no hover fallback was invoked. All original energy flags and failed grades are preserved.
