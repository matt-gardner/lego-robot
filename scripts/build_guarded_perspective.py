"""Build two isolated Mac RGB camera plugins against the exact owned wheel.

Requires a clean upstream Mitsuba v3.9.1 source checkout (no submodules needed).
Does not write to that checkout or site-packages. Output includes provenance.
The separately compiled reference is a required numerical/compiler control.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
from pathlib import Path
import platform
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM_COMMIT = "478e193a183c21723f4a8251afc3ad29a8da4c5e"
UPSTREAM_SHA256 = "9e264a45f38e2bd05b979e531a7034dba8369c3662ce2f4ebafac24a453f5d8f"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build(upstream: Path, output: Path, *, candidate="guarded"):
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        raise ValueError("This experimental builder is qualified only for native arm64 Mac")
    if (importlib.metadata.version("mitsuba"), importlib.metadata.version("drjit")) != ("3.9.1", "1.5.0"):
        raise ValueError("Exact Mitsuba 3.9.1 / DrJit 1.5.0 required")
    upstream, output = upstream.resolve(), output.resolve()
    source = upstream / "src/sensors/perspective.cpp"
    commit = subprocess.check_output(["git", "-C", str(upstream), "rev-parse", "HEAD"], text=True).strip()
    if commit != UPSTREAM_COMMIT or digest(source) != UPSTREAM_SHA256:
        raise ValueError("Upstream camera source identity mismatch")
    mi_root = Path(importlib.util.find_spec("mitsuba").origin).parent
    dr_root = Path(importlib.util.find_spec("drjit").origin).parent
    defaults = upstream / "ext/drjit/ext/drjit-core/ext/nanothread/ext/cmake-defaults"
    dependency_pins = {"ext/nanobind": "86e5626728fc282637a6c338597120913dded1bb",
                       "ext/nanobind/ext/robin_map": "4ec1bf19c6a96125ea22062f38c2cf5b958e448e",
                       str(defaults.relative_to(upstream)): "d65442956cd78772ba26ba25dc552de22566b717"}
    for relative, expected in dependency_pins.items():
        actual = subprocess.check_output(["git", "-C", str(upstream / relative), "rev-parse", "HEAD"], text=True).strip()
        if actual != expected:
            raise ValueError(f"Build dependency identity mismatch: {relative}")
    # Verify *every* distributed upstream header, not just version strings. The
    # generated config/export headers have no source-tree counterpart.
    checked = {}
    for path in sorted((upstream / "include/mitsuba").rglob("*.h")):
        relative = path.relative_to(upstream / "include")
        installed = mi_root / "include" / relative
        if not installed.is_file() or digest(path) != digest(installed):
            raise ValueError(f"Installed/upstream header mismatch: {relative}")
        checked[str(relative)] = digest(installed)
    source_wrapper = ROOT / "src/so101/native/guarded_perspective.cpp"
    (output / "plugins").mkdir(parents=True, exist_ok=True)
    commands, products, wrappers = [], {}, {}
    for name in ("reference", candidate):
        source_wrapper = ROOT / "src/so101/native" / ("packed_perspective.cpp" if name == "packed" else "guarded_perspective.cpp")
        destination = output / "plugins" / f"so101_perspective_{name}.dylib"
        command = ["clang++", "-std=c++17", "-O3", "-DNDEBUG", "-ffp-contract=fast", "-fno-math-errno", "-fno-trapping-math", "-mcpu=apple-m1", "-fvisibility=hidden", "-dynamiclib",
                   "-Wno-deprecated-declarations", f'-DSO101_UPSTREAM_PERSPECTIVE="{source}"',
                   "-I", str(mi_root / "include"), "-I", str(dr_root / "include"),
                   "-I", str(upstream / "ext/nanobind/include"),
                   "-I", str(upstream / "ext/nanobind/ext/robin_map/include"),
                   str(source_wrapper), "-L", str(mi_root), "-lmitsuba",
                   "-L", str(dr_root), "-ldrjit-core", "-ldrjit-extra",
                   f"-Wl,-rpath,{mi_root}", f"-Wl,-rpath,{dr_root}", "-o", str(destination)]
        if name == "reference":
            command.insert(1, "-DSO101_BUILD_REFERENCE")
        subprocess.run(command, check=True)
        commands.append(command)
        products[destination.name] = digest(destination)
        wrappers[destination.name] = {"path": str(source_wrapper.relative_to(ROOT)), "sha256": digest(source_wrapper)}
    provenance = dict(upstream_commit=commit, upstream_camera_sha256=digest(source),
                      upstream_source=str(source), wheel_versions={p: importlib.metadata.version(p) for p in ("mitsuba", "drjit")},
                      executable=sys.executable, compiler=subprocess.check_output(["clang++", "--version"], text=True),
                      checked_upstream_headers=checked, commands=commands, products=products, wrapper_sources=wrappers,
                      dependency_pins=dependency_pins, defaults_sha256=digest(defaults / "CMakeLists.txt"),
                      compile_options_provenance="Pinned cmake-defaults lines130-143 (Apple M1) and208-212 (math options); release O3/NDEBUG. No fast-math reassociation.",
                      wheel_compiler_config=(mi_root / "config.py").read_text(),
                      wrapper_sha256=digest(source_wrapper), builder_sha256=digest(__file__),
                      installed_perspective_sha256=digest(mi_root / "plugins/perspective.dylib"),
                      wheel_core_sha256=digest(mi_root / "libmitsuba.dylib"),
                      limitation="Headers match source tag; this does not prove the installed plugin was built from unmodified tagged camera source. Reference ray/operator controls required.")
    (output / "build_identity.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(json.dumps({k: v for k, v in provenance.items() if k not in ("commands", "checked_upstream_headers")}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--candidate", choices=("guarded", "packed"), default="guarded")
    args = parser.parse_args()
    build(args.upstream, args.output, candidate=args.candidate)
