"""Interactive sim: python -m so101.sim_live SPEC DIR --piles PATH.

Feed one whitespace-separated command per line on stdin (optionally a FIFO):
observe CAMERA, pixel CAMERA U V Z, move X Y Z YAW, grip PCT, lift DZ,
verify, finish. Distances in metres. EOF aborts without grading.
"""
import argparse
import sys
from io import BytesIO
from pathlib import Path

from PIL import Image

from so101.sim_skills import (PILES, RecordingSimulation, SkillArm, finish_episode,
                              pile_episode, start_recording, verify_hold)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spec")
    parser.add_argument("directory", type=Path)
    parser.add_argument("--piles", type=Path, default=PILES)
    args = parser.parse_args()
    root = args.directory
    episode = pile_episode(args.spec, args.piles)
    root.mkdir(parents=True, exist_ok=False)
    sim = RecordingSimulation(episode, args.piles / "assets/robot-model")
    arm = None
    try:
        target, _, _ = sim.reset_native(episode)
        initial = {k: list(v) for k, v in sim.initial["objects"].items()}
        arm = SkillArm(sim)
        arm.overlay = [("object", target)]
        start_recording(sim, root)
        motions = {"move": arm.move_to, "grip": arm.set_gripper, "lift": arm.lift}
        segments = []
        for line in sys.stdin:
            if not line.strip():
                continue
            cmd, *values = line.split()
            if cmd == "finish":
                verify_hold(sim)
                report = finish_episode(
                    sim, root, source=str(episode.source), task=sim.problem["task"],
                    initial=initial, extra={"producer": "live_teacher", "spec": args.spec,
                                           "segments": segments, "pile": episode.metadata["pile"]})
                print(report.get("success"), flush=True)
                return
            if cmd == "pixel":
                print(arm.pixel_to_table(values[0], *map(float, values[1:])), flush=True)
                continue
            if cmd in motions:
                start = len(sim.rows)
                print(motions[cmd](*map(float, values)))
                segments.append({"tool": cmd, "args": {"values": values},
                                 "frames": [start, len(sim.rows)]})
            elif cmd not in ("observe", "verify"):
                print("Unknown command", flush=True)
                continue
            cameras = values if cmd == "observe" else ["closeup", "tool_closeup"]
            for camera in cameras:
                Image.open(BytesIO(arm.annotated_jpeg(camera))).save(root / f"{camera}.png")
            print(arm.status(), flush=True)
    finally:
        if arm is not None:
            arm.close()
        sim.close()


if __name__ == "__main__":
    main()
