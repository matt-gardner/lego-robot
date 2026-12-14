"""CPU-only exact camera and invalidation controls; never renders or trains."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def ray_values(sensor, pixel):
    ray, weight = sensor.sample_ray(0.125, 0.375, pixel, [0.2, 0.7])
    differential, dw = sensor.sample_ray_differential(0.125, 0.375, pixel, [0.2, 0.7])
    values = {}
    for prefix, value in (("ray", ray), ("differential", differential)):
        for field in ("o", "d", "maxt", "time", "wavelengths"):
            values[f"{prefix}.{field}"] = np.asarray(getattr(value, field)).copy()
    for field in ("o_x", "o_y", "d_x", "d_y", "has_differentials"):
        values[f"differential.{field}"] = np.asarray(getattr(differential, field)).copy()
    values["weight"] = np.asarray(weight).copy()
    values["differential_weight"] = np.asarray(dw).copy()
    values["projection"] = np.asarray(sensor.projection_transform().matrix).copy()
    values["world.matrix"] = np.asarray(sensor.world_transform().matrix).copy()
    values["world.inverse_transpose"] = np.asarray(sensor.world_transform().inverse_transpose).copy()
    values["bbox.min"] = np.asarray(sensor.bbox().min).copy()
    values["bbox.max"] = np.asarray(sensor.bbox().max).copy()
    # Direction sampling exercises the same importance/normalization cache.
    import mitsuba as mi
    interaction = mi.Interaction3f()
    interaction.p = sensor.world_transform() @ mi.Point3f(.05, -.03, 1.)
    sample, response = sensor.sample_direction(interaction, [0.1, 0.9])
    for field in ("p", "n", "uv", "d", "dist", "pdf"):
        values[f"direction.{field}"] = np.asarray(getattr(sample, field)).copy()
    values["direction_weight"] = np.asarray(response).copy()
    assert all(np.isfinite(v).all() for v in values.values())
    return values


def check(plugin_root: Path, *, variant="scalar_rgb", candidate="guarded"):
    import mitsuba as mi
    mi.set_variant(variant)
    plugin_root = plugin_root.resolve()
    identity = json.loads((plugin_root / "build_identity.json").read_text())
    for name, expected in identity["products"].items():
        assert digest(plugin_root / "plugins" / name) == expected
    assert digest(Path(mi.__file__).parent / "plugins/perspective.dylib") == identity["installed_perspective_sha256"]
    resolver = mi.FileResolver(mi.file_resolver())
    resolver.prepend(str(plugin_root))
    previous = mi.file_resolver()
    mi.set_file_resolver(resolver)
    sensors = [mi.load_dict(dict(type=name, fov=49., fov_axis="y", near_clip=.001,
                                far_clip=17., film=dict(type="hdrfilm", width=320, height=240,
                                                       rfilter=dict(type="tent"))))
               for name in ("perspective", "so101_perspective_reference", f"so101_perspective_{candidate}")]
    pixels = [(x, y) for x in (0., .17, .5, .83, 1.) for y in (0., .21, .5, .79, 1.)]
    records = []
    try:
        def compare(label):
            maximum = 0.
            raw_hash = hashlib.sha256()
            for pixel in pixels:
                expected = ray_values(sensors[0], pixel)
                for field, value in expected.items():
                    raw_hash.update(field.encode() + value.dtype.str.encode() + str(value.shape).encode() + value.tobytes())
                for sensor in sensors[1:]:
                    actual = ray_values(sensor, pixel)
                    for field in expected:
                        if (expected[field].shape != actual[field].shape or expected[field].dtype != actual[field].dtype or
                                expected[field].tobytes() != actual[field].tobytes()):
                            raise AssertionError(f"{label}, pixel={pixel}, {field}: {expected[field]} != {actual[field]}")
                maximum = max(maximum, float(np.max(np.abs(expected["ray.d"]))))
            records.append(dict(label=label, pixels=len(pixels), exact_fields=len(expected), maximum_direction_component=maximum,
                                typed_raw_output_sha256=raw_hash.hexdigest(), typed_raw_triple_equal=True))

        compare("initial")
        # Independent pinhole falsifier at a noncentral pixel. CPU float32 output
        # compared to double analytic projection, explicit bound 2e-6, NOT the
        # installed/reference/candidate exact-equality criterion above.
        pixel = (.17, .79)
        tangent = math.tan(math.radians(49.) / 2.)
        vector = np.array([(1 - 2 * pixel[0]) * tangent * 320 / 240,
                           (1 - 2 * pixel[1]) * tangent, 1.])
        vector /= math.sqrt(sum(float(v) ** 2 for v in vector))
        ray, _ = sensors[2].sample_ray(0., .5, pixel, [.5, .5])
        analytic_error = float(np.max(np.abs(np.asarray(ray.d).reshape(-1) - vector)))
        assert analytic_error <= 2e-6

        for i in range(13):
            world = mi.ScalarTransform4f.look_at(origin=[.2 + i * .001, -.1, .3],
                                               target=[.21, .02 + i * .001, .01], up=[0, 0, 1])
            for sensor in sensors:
                params = mi.traverse(sensor)
                params["to_world"] = world
                params.update()
            compare(f"transform_only_{i}")

        mutations = [("x_fov", 63.), ("near_clip", .003), ("far_clip", 25.),
                     ("principal_point_offset_x", .03), ("principal_point_offset_y", -.02),
                     ("film.size", mi.ScalarVector2u(640, 480)),
                     ("film.crop_size", mi.ScalarVector2u(240, 180)),
                     ("film.crop_offset", mi.ScalarPoint2u(17, 29))]
        for key, value in mutations:
            for sensor in sensors:
                params = mi.traverse(sensor)
                params[key] = value
                params.update()
            compare(key)
        for keys in ([], ["unknown"], ["to_world", "unknown"], ["x_fov", "to_world"]):
            for sensor in sensors:
                sensor.parameters_changed(keys)
            compare(f"explicit_keys_{keys}")
        errors = []
        for sensor in sensors:
            try:
                params = mi.traverse(sensor)
                params["to_world"] = mi.ScalarTransform4f.scale([2, 1, 1])
                params.update()
            except RuntimeError as error:
                errors.append(str(error))
        assert len(errors) == 3 and all("Scale factors" in e for e in errors)
        return dict(status="completed", executable=sys.executable, variant=mi.variant(),
                    build_identity_sha256=digest(plugin_root / "build_identity.json"),
                    installed_plugin_sha256=identity["installed_perspective_sha256"],
                    cases=records, analytic_direction_max_error=analytic_error,
                    analytic_direction_bound=2e-6, scaled_camera_rejected=len(errors),
                    scope=f"{variant} ray/differential/projection/direction controls; zero image renders, optimizer or native dynamics. Exact triple equality, not a cross-host label gate.")
    finally:
        mi.set_file_resolver(previous)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plugin-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--candidate", choices=("guarded", "packed"), default="guarded")
    args = parser.parse_args()
    result = check(args.plugin_root, candidate=args.candidate)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
