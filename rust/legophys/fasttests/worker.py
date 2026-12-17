"""Worker: run one scene in the current (non-editable wheel) interpreter; print one JSON line."""
import hashlib
import json
import os
import sys
import time
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def main():
    name = sys.argv[1]
    import legophys
    so = legophys._native.__file__
    info = {"scene": name, "legophys_version": legophys.__version__, "native_path": so,
            "native_sha256": hashlib.sha256(open(so, "rb").read()).hexdigest(),
            "editable": "site-packages" not in so}
    expect = os.environ.get("FASTTESTS_EXPECT_NATIVE")
    if expect and expect != info["native_sha256"]:
        info.update(passed=False, error=f"native sha mismatch: expected {expect}")
        print(json.dumps(info))
        return
    import scenes
    fn, tags = scenes.SCENES[name]
    info["tags"] = list(tags)
    info["authority"] = scenes.authority(name, tags)
    t0 = time.time()
    cpc = getattr(legophys.World, "caught_panic_counters", None)   # A2 260224d+: caught parry/manifold panics
    if cpc:
        cpc(reset=True)
    try:
        r = fn()
        info.update(r)
    except Exception:
        info.update(passed=False, error=traceback.format_exc()[-1500:])
    if cpc:
        # in-process only (scenes that spawn worker subprocesses are not covered). A caught EPA panic must be
        # answered by an exact fallback row; panics without a fallback = silently dropped contact rows -> FAIL.
        c = dict(cpc())
        info["caught_panics"] = c
        dropped = (int(c.get("epa_panics", 0)) + int(c.get("epa_inconsistent", 0)) + int(c.get("epa_inconsistent_solver", 0))
                   - int(c.get("epa_fallbacks", 0)))
        if "epa_inconsistent_solver" not in c:      # pre-80d2769 wheels: inconsistent rows were report-only drops
            dropped = int(c.get("epa_panics", 0)) - int(c.get("epa_fallbacks", 0))
        if dropped != 0:
            info.update(passed=False, error=f"caught EPA panics/inconsistent rows != exact fallbacks (diff {dropped}): {c}")
    info["wall_s"] = time.time() - t0

    def clean(o):
        if isinstance(o, dict):
            return {k: clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [clean(v) for v in o]
        try:
            return float(o) if not isinstance(o, (str, bool, int, type(None))) else o
        except Exception:
            return str(o)
    print("FASTTESTS_RESULT " + json.dumps(clean(info)))


if __name__ == "__main__":
    main()
