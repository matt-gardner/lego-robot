"""Guard: no shipped/runtime module may import mujoco (MuJoCo is dev/test-only: one-time robot-file
conversion and reference oracles).

    python rust/legophys/robot/check_no_mujoco_runtime.py [--write-baseline]

Scans rust/legophys/python/legophys/**.py and src/so101/**.py with `ast` (any `import mujoco...` or
`from mujoco... import`, including function-local imports). Files named test_*, check_*, verify_* are
exempt. KNOWN offenders (pre-existing, to be migrated) live in mujoco_runtime_offenders.txt: the check
FAILS on any offender not in that list, and on any listed file that no longer imports mujoco (so the list
only shrinks). Exit 0 = pass.
"""
import ast, sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
ROOTS = [REPO / "rust/legophys/python/legophys", REPO / "src/so101"]
BASELINE = Path(__file__).with_name("mujoco_runtime_offenders.txt")
EXEMPT = ("test_", "check_", "verify_")


def imports_mujoco(path: Path) -> bool:
    try:
        tree = ast.parse(path.read_text(), str(path))
    except SyntaxError:
        return True
    for node in ast.walk(tree):
        if isinstance(node, ast.Import) and any(a.name.split(".")[0] == "mujoco" for a in node.names):
            return True
        if isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[0] == "mujoco":
            return True
    return False


def offenders():
    found = []
    for root in ROOTS:
        for p in sorted(root.rglob("*.py")):
            if p.name.startswith(EXEMPT):
                continue
            if imports_mujoco(p):
                found.append(str(p.relative_to(REPO)))
    return found


def main():
    found = offenders()
    if "--write-baseline" in sys.argv:
        BASELINE.write_text("".join(f + "\n" for f in found))
        print(f"wrote {len(found)} known offenders")
        return 0
    known = {l.strip() for l in BASELINE.read_text().splitlines() if l.strip() and not l.startswith("#")}
    new = sorted(set(found) - known)
    fixed = sorted(known - set(found))
    for f in new:
        print("NEW runtime mujoco import:", f)
    for f in fixed:
        print("no longer imports mujoco; remove from baseline:", f)
    print(f"{len(found)} runtime modules import mujoco ({len(known)} known); {'FAIL' if new or fixed else 'PASS'}")
    return 1 if new or fixed else 0


if __name__ == "__main__":
    sys.exit(main())
