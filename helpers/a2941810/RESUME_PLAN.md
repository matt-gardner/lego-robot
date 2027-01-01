# grasp-rl-1: on hold after update 25 (Dec 24, 11:37:45). Matt gave the GPU to the Gallery.

Nothing starts without the coordinator's word (262ce8a1-a359-4bcc-99fa-9fd1af852c79). Its order may differ from the one below. "New root ready" alone is NOT the word to start.
W=/Users/matt/dockyard-data/host-runtimes/a2941810-211e-4467-a06a-390267873025/work. Gallery: 3d8652f0-7624-41be-8d13-7d918c3c8e36.

State: 48/106 (start 45/106), SFT error 3.19 (start 3.25), front 1.75 s, fingerprint 427d4b9f45277dbf rate 1e-06, checkout at b4ff48b1.
hold.sh runs (log $W/switch25.log), "switch begun" is set: it starts something only if $W/go25 is written. Never restart pause.sh.

## Noise test, on the word
1. Tell the Gallery at least 5 minutes before (its script does not notice this test by itself). About 35 min, loads the model and renders.
2. Free job slots, then start_command: bash $W/noise_check.sh "/Volumes/App Storage/lego-robot-data" rl-6-noise > $W/noise_check.log 2>&1
   512 episodes, ways A-D, motion kept. touch $W/noise_stop ends it early and still reports. Copies the report to rl-6-noise/report/ itself.
3. Report in this order: hand spread in mm for A-D; B/C with its 90% range; rescues in both directions (never_here_but_there); successes of 8 per start; mixed groups; variances; joint spread rows 1 and 15; D's size in degrees and mm. If the hand spreads differ much, D against B says nothing about the form of the noise. Say that the report is in rl-6-noise/report/.

## Resume, on the word
1. Tell the Gallery "loading now".
2. write_file $W/go25, ONE line, tab-separated: /Volumes/App Storage/lego-robot-data<tab>rl-6-train<tab>rl-6-eval<tab>TOKEN (token from the coordinator; hold.sh gives tokens back as <server>-token-seen.txt).
   Fallback on the old root: /Library/MgardnerWeb/private/data/lego-robot-data<tab>rl-5-train<tab>rl-5-eval<tab>TOKEN
3. Check: fingerprint the same at stop and start, right drive in the log, --length-weight 0.5. Set the default of LEGO_ROOT in $W/env.sh to the new root.
4. After two updates report footprint, update time, length fields (length_of_total above about 20%: say so), command_wobble_deg, memory of the render workers (before: 3.2-4.7 GB each) and pile reloads.
5. Give the run its watch again (cron every 30 min): progress, errors, undone updates, front, mixed groups, SFT error (stop at 3.57), memory. Reports at updates 50, 75, 100 and at once for any stop rule, error or standstill.

Servers end by themselves after 2 hours without a message: check that they are alive before starting.

## After the run
Publisher on again, final count, about 800 old pushes leave the view, merge main, next RL run by the agreed plan. Only RL, no SFT run (Matt). No other change to the learning without the coordinator's word.
