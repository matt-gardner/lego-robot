"""Bake measured STS3215 servo parameters into a legophys robot file (MJCF default class "sts3215" + <custom> numerics).

    python rust/legophys/robot/apply_servo_params.py BASE.json OUT.json

Replaces MuJoCo Menagerie's DC-motor-derived actuator (kp 998.22 N m/rad, i.e. ~60x the real servo at LeRobot's
P_Coefficient 16) with measured hardware values. All six joints share one class (the sources give cross-joint ranges,
not per-joint fits). MuJoCo reads the class directly; legophys additionally reads the two <custom> numerics.

  kp 16.0 N m/rad       Cornier step tests on a real SO-101 at P=16: 15.6-16.5 N m/rad [C1]. (BAM 12 V M6 at P=16
                        predicts kt V 0.166 err_ratio 16 / R = 18.6 N m/rad [B1,B2].)
  total damping 1.70    Cornier 1.66-1.77 N m s/rad [C1]; split as joint damping 0.038 (passive: BAM M6
                        friction_viscous) + actuator kv 1.66 (clamped with the position term: back-EMF + firmware D,
                        so the stall cap bounds the whole motor torque and no-load speed stays at the target slew).
  armature 0.0234       BAM 12 V M6 [B2].
  frictionloss 0.149    BAM 12 V M6 friction_base (load-dependent/Stribeck terms not modelled) [B2].
  forcerange 2.94 N m   Feetech STS3215 12 V stall torque 30 kg cm (unchanged); GRIPPER 1.47 N m: LeRobot so_follower.py
                        configure() writes Max_Torque_Limit 500 (50%) / Protection_Current 250 to the gripper only.
  deadband 0.0023 rad   firmware dead zone ~1.5 ticks [C2]. NOT Cornier's 8-21 mrad apparent band: that scales as 1/P
                        (static friction against the P term), which emerges here from frictionloss vs kp.
  max target velocity   4.92 rad/s: firmware rate limit of its internal target (BAM M6 max_velocity, q_target_smooth) [B1,B2].
  backlash              not modelled (no motor-side state); <= ~1 mrad inside the encoder loop [C2].

[B1] Rhoban BAM bam/feetech/actuator.py, [B2] bam/params/feetech_sts3215_12V/m6.json (github.com/Rhoban/bam @a3d02da)
[C1] H. Cornier, "Target and goal: what to send an SO-101 servo" (Oct 2026), table "Simulator servo vs real servo"
[C2] H. Cornier, "Where the last millimeter goes" (dead band vs gain; firmware dead zone; in-loop backlash)
"""
import hashlib, json, re, sys
from pathlib import Path

PARAMS = {"kp": 16.0, "kv": 1.66, "damping": 0.038, "armature": 0.0234, "frictionloss": 0.149, "forcerange": 2.94,
          "gripper_forcerange": 1.47, "deadband_rad": 0.0023, "max_target_velocity_rad_s": 4.92}
SOURCES = ["Rhoban BAM a3d02da bam/feetech/actuator.py + bam/params/feetech_sts3215_12V/m6.json",
           "Cornier, Target and goal: what to send an SO-101 servo (stiffness 15.6-16.5, damping 1.66-1.77)",
           "Cornier, Where the last millimeter goes (firmware dead zone 2.3 mrad, in-loop backlash <= 1 mrad)",
           "Feetech STS3215 12 V stall torque 30 kg cm"]


def sha(b):
    return hashlib.sha256(b).hexdigest()


def apply(base: Path, out: Path):
    raw = base.read_bytes()
    doc = json.loads(raw)
    x = doc["mjcf_source"]
    p = PARAMS
    cls = re.search(r'<default class="sts3215">.*?</default>', x, re.S)
    assert cls, "no sts3215 class"
    new_cls = (f'<default class="sts3215">\n      <geom contype="0" conaffinity="0" />\n'
               f'      <joint damping="{p["damping"]}" frictionloss="{p["frictionloss"]}" armature="{p["armature"]}" />\n'
               f'      <position kp="{p["kp"]}" kv="{p["kv"]}" forcerange="-{p["forcerange"]} {p["forcerange"]}" />\n'
               f'    </default>')
    x = x[:cls.start()] + new_cls + x[cls.end():]
    x = re.sub(r'\s*<custom>.*?</custom>', '', x, flags=re.S)
    custom = (f'  <custom>\n    <numeric name="legophys_servo_deadband_rad" data="{p["deadband_rad"]}" />\n'
              f'    <numeric name="legophys_servo_max_target_velocity_rad_s" data="{p["max_target_velocity_rad_s"]}" />\n'
              f'  </custom>\n')
    i = x.index("<actuator>")
    x = x[:i] + custom + "\n  " + x[i:]
    # Gripper: LeRobot SO-101 follower writes Max_Torque_Limit 500 (50%) / Protection_Current 250 / Overload_Torque 25
    # to the gripper servo only (so_follower.py configure()), so its torque limit is half the class value.
    g = re.search(r'<position class="sts3215" name="gripper"[^>]*?/>', x)
    assert g, "no gripper actuator"
    gl = re.sub(r'\s*forcerange="[^"]*"', '', g.group(0)).replace("/>", f'forcerange="-{p["gripper_forcerange"]} {p["gripper_forcerange"]}" />')
    x = x[:g.start()] + gl + x[g.end():]
    doc["mjcf_source"] = x
    for a in doc["actuators"]:
        f = p["gripper_forcerange"] if a["name"] == "gripper" else p["forcerange"]
        a.update(kp=p["kp"], kv=p["kv"], forcerange=[-f, f])
    doc["provenance"]["servo_params"] = {"base_robot_file_sha256": sha(raw), "params": p, "sources": SOURCES,
                                         "tool": "robot/apply_servo_params.py",
                                         "replaced": "Menagerie sts3215 kp 998.22 kv 2.731 damping 0.60 frictionloss 0.052 armature 0.028"}
    blob = json.dumps(doc, allow_nan=False, indent=1, sort_keys=True).encode()
    out.write_bytes(blob)
    Path(str(out) + ".sha256").write_text(f"{sha(blob)}  {out.name}\n")
    return sha(blob)


if __name__ == "__main__":
    print("sha256", apply(Path(sys.argv[1]), Path(sys.argv[2])))
