import hashlib
import json
import xml.etree.ElementTree as ET
from pathlib import Path
from time import perf_counter
import numpy as np
import pydrake.all as d

root = Path("outputs/solid_brick_v1/after-100")
events = json.loads((root / "drops.json").read_text())["events"]
shapes = [
    d.Convex(np.fromstring(m.get("vertex"), sep=" ").reshape(-1, 3).T, m.get("name"))
    for m in ET.parse(root / "model.xml").findall("asset/mesh")
    if m.get("name").startswith("solid")
]
assert len(shapes) == 61
b = d.DiagramBuilder()
p, g = d.AddMultibodyPlantSceneGraph(b, 0.002)
X = d.RigidTransform


def props(mu, soft):
    a = d.ProximityProperties()
    d.AddContactMaterial(friction=d.CoulombFriction(mu, mu), properties=a)
    if soft:
        d.AddCompliantHydroelasticProperties(0.002, 1e7, a)
    else:
        d.AddRigidHydroelasticProperties(0.002, a)
    return a


p.RegisterCollisionGeometry(
    p.world_body(), X([0, 0, -0.003]), d.HalfSpace(), "floor", props(1, False)
)
inertia = d.SpatialInertia.MakeFromCentralInertia(
    0.00267006731413,
    [0, 0, -0.004],
    d.RotationalInertia(8.48725396918e-8, 2.55756847796e-7, 2.84807180174e-7),
)
parts = {}
for i in range(100):
    name = f"object_{i:05d}"
    body = parts[name] = p.AddRigidBody(name, inertia)
    p.SetDefaultFloatingBaseBodyPose(body, X([10 + i, 0, 40]))
    for j, s in enumerate(shapes):
        p.RegisterCollisionGeometry(body, X(), s, f"{name}_{j}", props(0.5, True))
jaws = []
for sign in (-1, 1):
    jaw = p.AddRigidBody(
        f"jaw{sign}", d.SpatialInertia.SolidBoxWithMass(1, 0.012, 0.003, 0.006)
    )
    p.SetDefaultFloatingBaseBodyPose(jaw, X([sign, 0, 1500]))
    p.RegisterCollisionGeometry(
        jaw, X(), d.Box(0.012, 0.003, 0.006), f"pad{sign}", props(1, False)
    )
    jaws.append(jaw)
p.Finalize()
diagram = b.Build()
sim = d.Simulator(diagram)
c = sim.get_mutable_context()
pc = p.GetMyMutableContextFromRoot(c)
start = perf_counter()
for e in events:
    sim.AdvanceTo(round(e["simulation_time_s"], 3))
    for a in e["placements"]:
        p.SetFreeBodyPose(
            pc,
            parts[a["instance_id"]],
            X(d.Quaternion(a["quaternion"]), a["position_m"]),
        )
        p.SetFreeBodySpatialVelocity(
            pc, parts[a["instance_id"]], d.SpatialVelocity.Zero()
        )
    print(c.get_time(), perf_counter() - start, flush=True)
sim.AdvanceTo(3.5)


def xyz():
    return np.array(
        [p.EvalBodyPoseInWorld(pc, r).translation() for r in parts.values()]
    )


initial = xyz()
print("settled", perf_counter() - start, initial.min(0), initial.max(0), flush=True)
start = perf_counter()
peak = 0
drift = np.zeros(100)
for k in range(1, 201):
    sim.AdvanceTo(3.5 + k / 20)
    drift = np.maximum(drift, np.linalg.norm(xyz() - initial, axis=1) * 1000)
    q = g.get_query_output_port().Eval(g.GetMyContextFromRoot(c))
    peak = max(
        peak, max((a.depth * 1000 for a in q.ComputePointPairPenetration()), default=0)
    )
print(
    perf_counter() - start,
    np.percentile(drift, [50, 90, 100]),
    sum(drift > 0.1),
    sum(drift > 1),
    peak,
)
print(hashlib.sha256(p.GetPositionsAndVelocities(pc).tobytes()).hexdigest())
target = list(parts.values())[xyz()[:, 2].argmax()]
pose = p.EvalBodyPoseInWorld(pc, target)
for k in range(350):
    z = max(0, k - 50) * 0.0002
    for sign, jaw in zip((-1, 1), jaws):
        x = pose @ X([0, sign * (0.012 - min(k, 50) * 0.000052), -0.004])
        x.set_translation(x.translation() + [0, 0, z])
        p.SetFreeBodyPose(pc, jaw, x)
        v = pose.rotation() @ [0, -sign * 0.026, 0] if k < 50 else [0, 0, 0.1]
        p.SetFreeBodySpatialVelocity(pc, jaw, d.SpatialVelocity([0, 0, 0], v))
    sim.AdvanceTo(13.5 + (k + 1) * 0.002)
delta = 1000 * (p.EvalBodyPoseInWorld(pc, target).translation() - pose.translation())
print(target.name(), delta, np.linalg.norm(delta - [0, 0, 60]))
