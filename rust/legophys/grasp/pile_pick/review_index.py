"""Build /mnt/dockyard/lego-robot-data/review/dense_review_index.md from the clip table below (npz + verify JSON)."""
import json, os
import numpy as np
R = "/mnt/dockyard/lego-robot-data/review"
CLIPS = [  # name, npz, verify json, note
    ("s01713", "/tmp/dpo/ex2/seed_01713_t67.npz", "/tmp/dpo/ex2/seed_01713_t67.verify.json", "first verified success; brick shifts a few mm at first jaw contact; ~2.5 mm drop on release (servo stops above table), lands flat"),
    ("s01730", "/tmp/dpo/ex2/seed_01730_t90.npz", "/tmp/dpo/ex2/seed_01730_t90.verify.json", "12 neighbours >1 mm (support removal + close shove)"),
    ("s01739", "/tmp/dpo/ex2/seed_01739_t68.npz", "/tmp/dpo/rev/s01739_u8007b.verify.json", "tall part; cleanest disturbance"),
    ("s01710", "/tmp/dpo/ex2/seed_01710_t124.npz", "/tmp/dpo/rev/s01710_30145.verify.json", ""),
    ("s01712_3010pt5", "/tmp/dpo/ex2/seed_01712_t97.npz", "/tmp/dpo/rev/s01712_3010pt5.verify.json", "same pile as the SLIDING_TILE clip: tile 3068 (#92) self-slides 35 mm from t=0.13 s in settle (no arm contact) and pushes 13 others (max 15 mm); not an arm fault. APNG 3x speed (size limit); MP4 2x"),
    ("s01711", "/tmp/dpo/seq/seed_01711/pick0_t83.npz", "/tmp/dpo/rev/s01711_3067ap02.verify.json", "rate run (fixed per-pile placement)"),
    ("s01715", "/tmp/dpo/seq/seed_01715/pick0_t38.npz", "/tmp/dpo/rev/s01715_3245cpz0.verify.json", "rate run"),
    ("s01720", "/tmp/dpo/seq/seed_01720/pick0_t97.npz", "/tmp/dpo/rev/s01720_3004pk0.verify.json", "rate run"),
    ("s01721", "/tmp/dpo/seq/seed_01721/pick0_t145.npz", "/tmp/dpo/rev/s01721_3001p0e.verify.json", "rate run"),
    ("s01710_multipick", "/tmp/dpo/seq25/seed_01710/pick1_t125.npz", "/tmp/dpo/rev/s01710_multi2_u8004c.verify.json",
     "2 parts in sequence from the same pile at one fixed placement (30145 then u8004c). Row numbers are the 2nd pick; 1st pick (30145): "
     "placed xy 2.6 mm, up-face 0.017 deg, excess -0.530 uJ, replay 0.0, max other speed 0.056 m/s, 3 neighbours >1 mm (max 2.0). APNG 4x, MP4 3x"),
    ("s01712_SLIDING_TILE", "/tmp/dpo/seq/seed_01712/pick0_t48.npz", "/tmp/dpo/rev/s01712_925p0h_slidingtile.verify.json",
     "DISTURBANCE NOT FROM THE ARM: tile 3068 (#92) slides 35 mm from t=0.13 s in settle, arm at home; fast-test LP: tile not in equilibrium (needs mu>=0.51 at mu 0.5) -> pile accepted by the 0.6.16 stock gate though unstable; pick itself placed"),
    ("s01723_FAILED_not_grasped", "/tmp/dpo/seq/seed_01723/pick0_t124.npz", None, "FAILURE: flat 19727p05 not grasped (lift aborted); no disturbance"),
]
lines = ["# Dense-pile pick-and-place review set (SO-101, Rust legophys exact, arm dt 2 ms)", "",
         "Piles: lego-canonical/piles-rust-v13-0616-list26 (accepted). Wheel helper/physics-a/exact-arm 03c0822 (a86ac9b9), robot 6d84c235, "
         "branch helper/dense-pick/main. Pile placed rigidly (yaw + offset, rim included; recorded). Tilted top parts are gripped in their own "
         "frame (approach tilted in the arm plane), reoriented, and placed on their own up face. Excess = whole-system sum dE - arm work over "
         "reorient/transport/place (criterion <= +1 uJ); replay = max body deviation of a ledger replay vs the recording.", "",
         "| clip (APNG / MP4) | pile | part | result | xy mm | up-face tilt deg | release | excess uJ | replay mm | max other-part speed m/s | neighbours >1 mm / max mm | config | notes |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
for name, npz, vj, note in CLIPS:
    d = np.load(npz, allow_pickle=True); r = json.loads(str(d["result"]))
    v = json.load(open(vj)) if vj and os.path.exists(vj) else None
    ok = r.get("placed") or (r.get("pre_pick_up_face_tilt_deg", 99) < 10 and r.get("final_up_face_tilt_deg", 99) <= 5 and r.get("final_xy_error_mm", 99) <= 10)
    exc = f"{v['energy_transport_place']['system_excess_uJ']:+.3f}" if v else ("n/a" if not r.get("picked") else "pending")
    rep = f"{v['replay_max_dev_mm']:.1f}" if v else "-"
    spd = f"{v['max_other_part_speed_m_s']:.3f}" if v else "-"
    cfg = "exact" + ("+R1" if "STICK_R1=1" in (r.get("legophys_config") or "") else "") + f", dt {r['dt'] * 1e3:g} ms"
    nb = r["neighbours"]
    lines.append(f"| [{name}.png]({R}/dense_pick_{name}.png) / [mp4]({R}/dense_pick_{name}.mp4) | {r['pile'].split('/')[-2]} | {r['part']} | "
                 f"{'placed' if ok else 'FAILED'} | {r['final_xy_error_mm']:.1f} | {r['final_up_face_tilt_deg']:.3f} | "
                 f"{(r.get('release_check') or {}).get('outcome', '-')} | {exc} | {rep} | {spd} | {nb['n_final_gt_1mm']} / {nb['final_disp_mm_max']:.1f} | {cfg} | {note} |")
lines += ["", "## Rate and failure categories", "",
          "- Exact 2 ms picks with motion so far (all placements): 20 placed, 10 failed; plus 2 aborted before any motion. Every placed run that was "
          "ledger-verified has transport/place excess <= +0.16 uJ and replay deviation 0.0. That is 12 here, plus perf's R1 copy of s01713.",
          "- Fixed per-pile placement, pile centroid at 0.36 m, best-of-8 yaw, first pick: 8/10 piles placed, 6/10 fully clean. Sequential clearing gave no "
          "2nd part there: all remaining uncovered parts were outside the 0.14-0.29 m reach.",
          "- Centroid at 0.25 m: plan-feasible on 37/40 piles at the best yaw, 16/40 at a seeded random yaw. Sequential clearing took 2 parts "
          "from s01710, s01720 and s01723 (s01720: 1 of 3 attempts placed). First-pick success there was lower (3/9).",
          "- Failure categories:",
          "  - (a) thin or flat part not grasped (19727p05, 87079 tile, 3004p51);",
          "  - (b) part stuck on the fixed finger after release, then dropped tilted (4865apt0, 3298 slope);",
          "  - (c) reorient-to-vertical unreachable above the goal: aborted before motion, no contact (3010pt1 at 0.36 m, 3010pyc at 0.25 m);",
          "  - (d) 3832 picked but placed 77 mm off;",
          "  - (e) pile self-slide (s01712 tile, s01718 part): physically unstable piles, not arm faults;",
          "  - (f) not yet diagnosed: 3010p924, 3004pk0 (2nd attempt on s01720), 4755, 3010pt1 (0.25 m run).",
          "- Things that look off when watching:",
          "  - On first jaw contact the target shifts a few mm before it is pinched (hinged moving jaw, 2.5-3.5 mm fixed-jaw clearance). "
          "Neighbours touching it can move a few mm.",
          "  - The place stops ~2.5 mm above the table (servo steady-state error) and the part drops flat on release.",
          "  - Nothing seen interpenetrating, jittering or sliding in the jaws.",
          "- Not done yet: 3 mm approach margin with denser thin-part sampling (the mesh hull margin is in b99764e, but those runs used the old planner)."]
open(os.path.join(R, "dense_review_index.md"), "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
