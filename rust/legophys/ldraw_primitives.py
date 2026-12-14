"""Extract analytic LDraw primitives in the canonical Z-up body frame."""
from argparse import ArgumentParser
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import xml.etree.ElementTree as ET

import mujoco
import numpy as np


FRAME = np.array([[1., 0, 0], [0, 0, 1], [0, -1, 0]])
LDU = 0.0004


def numbers(values):
    return " ".join(f"{x:.12g}" for x in values)


def quat(rotation):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.ascontiguousarray(rotation).ravel())
    return numbers(q)


def extract(root, part, out):
    dependencies = {}
    boxes, cylinders, faces = [], [], []
    counts = Counter()

    def visit(name, basis, origin, negative=False, chain=()):
        ref = name.lower().replace("\\", "/")
        if ref in chain or ".." in ref or ref.startswith("/"):
            raise ValueError(f"invalid LDraw dependency {ref}")
        path = next((root / folder / ref for folder in ("parts", "p")
                     if (root / folder / ref).is_file()), None)
        if path is None:
            raise FileNotFoundError(ref)
        raw = path.read_bytes()
        lines = [line.split() for line in raw.decode("utf-8-sig").splitlines() if line.strip()]
        dependencies[str(path.relative_to(root))] = {
            "sha256": hashlib.sha256(raw).hexdigest(),
            "credits": [" ".join(f[1:]) for f in lines if f[1:2] in (["Author:"], ["!LICENSE"])]}
        primitive = path.relative_to(root).parts[0] == "p"
        scale = np.linalg.norm(basis, axis=0)
        rotation = basis / scale
        orthogonal = np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6)
        if orthogonal and primitive and path.stem.startswith("box"):
            vertices = [np.asarray(f[2:], float).reshape(-1, 3) for f in lines if f[0] in ("3", "4")]
            if vertices:
                verts = np.vstack(vertices)
                lo, hi = verts.min(0), verts.max(0)
                if np.all(hi > lo):
                    boxes.append((origin + basis @ ((lo + hi) / 2), rotation,
                                  scale * (hi - lo) / 2, negative))
                    counts["box_refs"] += 1
                    return
        if orthogonal and primitive and np.isclose(scale[0], scale[2]):
            radii = []
            if path.stem.startswith(("stud", "tube")):
                for f in lines:
                    if f[0] == "1" and f[-1].lower() == "4-4cyli.dat":
                        xyz = np.array(f[2:5], float)
                        a = np.array(f[5:14], float).reshape(3, 3)
                        if np.allclose(xyz[[0, 2]], 0) and np.allclose(a, np.diag(a.diagonal())):
                            radii.append((abs(a[0, 0]), xyz[1] + a[1, 1] / 2, abs(a[1, 1]) / 2))
            elif re.fullmatch(r"(4-4cyli|cyli|cylinder)", path.stem):
                radii = [(1., 0.5, 0.5)]
            if radii and len(set(r[1:] for r in radii)) == 1 and not negative:
                _, center, half = radii[0]
                r = sorted(set(v[0] * scale[0] for v in radii))
                if 1 <= len(r) <= 2:
                    cylinders.append((origin + basis[:, 1] * center, rotation[:, 1],
                                      r[-1], scale[1] * half, r[0] if len(r) == 2 else 0.))
                    counts["tube_refs" if len(r) == 2 else "cylinder_refs"] += 1
                    return
        invert = False
        for f in lines:
            if f[:3] == ["0", "BFC", "INVERTNEXT"]:
                invert = True
            if f[0] == "1":
                a = np.array(f[2:14], float)
                visit(" ".join(f[14:]), basis @ a[3:].reshape(3, 3), origin + basis @ a[:3],
                      negative ^ invert, (*chain, ref))
                invert = False
            if f[0] in ("3", "4"):
                faces.append(np.array(f[2:], float).reshape(-1, 3) @ basis.T + origin)

    visit(f"{part}.dat", FRAME, np.zeros(3))
    model = ET.Element("mujoco", model=f"primitives_{part}")
    ET.SubElement(model, "compiler", angle="radian")
    ET.SubElement(model, "size", nuser_geom="1")
    asset = ET.SubElement(model, "asset")
    body = ET.SubElement(ET.SubElement(model, "worldbody"), "body", name="object_00000")
    ET.SubElement(body, "freejoint")
    emitted = Counter()

    def geom(kind, **attrs):
        tag = "tube" if "user" in attrs else kind
        emitted[tag] += 1
        ET.SubElement(body, "geom", type=kind, name=f"{tag}_{emitted[tag]}", group="3",
                      friction="0.5 0.005 0.0001", **attrs)

    def box(center, axes, half):
        if np.linalg.det(axes) < 0:
            axes = axes.copy()
            axes[:, 0] *= -1
        geom("box", pos=numbers(center * LDU), quat=quat(axes), size=numbers(half * LDU))

    positives = [b for b in boxes if not b[3]]
    cuts = [b for b in boxes if b[3]]
    if len(positives) == len(cuts) == 1:
        # Inverted box5 describes the cavity. Partition the difference into
        # nonoverlapping slabs rather than hulling the outer shell.
        center, axes, half, _ = positives[0]
        c, r, h, _ = cuts[0]
        change = axes.T @ r
        if not np.allclose(abs(change).sum(0), 1):
            raise ValueError("oblique cavity needs face decomposition")
        a, b = -half.copy(), half.copy()
        left = axes.T @ (c - center) - abs(change) @ h
        right = axes.T @ (c - center) + abs(change) @ h
        if np.any(left < a - 1e-6) or np.any(right > b + 1e-6):
            raise ValueError("cavity not contained")
        for i in (1, 0, 2):
            for low in (True, False):
                lo, hi = a.copy(), b.copy()
                if low:
                    hi[i], a[i] = left[i], left[i]
                else:
                    lo[i], b[i] = right[i], right[i]
                if hi[i] - lo[i] > 1e-7:
                    box(center + axes @ ((lo + hi) / 2), axes, (hi - lo) / 2)
    elif cuts:
        raise ValueError("unpaired or multiple negative boxes")
    else:
        for c, r, h, _ in positives:
            box(c, r, h)
    for c, axis, radius, half, inner in cylinders:
        kwargs = dict(user=numbers([inner * LDU])) if inner else {}
        axis = axis.copy()
        if axis[2] < 0:
            axis *= -1
        geom("cylinder", pos=numbers(c * LDU), zaxis=numbers(axis),
             size=numbers([radius * LDU, half * LDU]), **kwargs)
    for face in faces:
        covered = False
        for center, axes, half, _ in positives:
            pts = (face - center) @ axes
            if np.all(abs(pts) <= half + 1e-6) and np.any(
                    np.all(np.isclose(abs(pts), half), axis=0) & (np.ptp(pts, axis=0) < 1e-6)):
                covered = True
        if covered:
            counts["faces_on_box"] += 1
            continue
        normal = np.cross(face[1] - face[0], face[2] - face[0])
        if np.linalg.norm(normal) < 1e-10:
            raise ValueError("degenerate face")
        delta = normal / np.linalg.norm(normal) * 0.00002
        pts = np.vstack((face * LDU - delta, face * LDU + delta))
        name = f"fallback_{emitted['mesh']}"
        ET.SubElement(asset, "mesh", name=name, vertex=numbers(pts.ravel()))
        geom("mesh", mesh=name)
    report = dict(part=part, references=counts, shapes=emitted, raw_faces=len(faces),
                  analytic_shape_fraction=1 - emitted["mesh"] / sum(emitted.values()),
                  dependencies=dependencies, license="https://creativecommons.org/licenses/by/4.0/",
                  changes="LDraw +Y down to Z up metres; primitive CSG and analytic circle substitution")
    ET.indent(model)
    out.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(model).write(out / "model.xml", encoding="unicode")
    (out / "coverage.json").write_text(json.dumps(report, indent=2) + "\n")
    compiled = mujoco.MjModel.from_xml_path(str(out / "model.xml"))
    assert compiled.ngeom == sum(emitted.values())
    return report


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("part")
    p.add_argument("out", type=Path)
    args = p.parse_args()
    result = extract(args.root, args.part, args.out)
    print(result["part"], result["shapes"], result["analytic_shape_fraction"])
