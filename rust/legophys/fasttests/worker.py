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
    try:
        r = fn()
        info.update(r)
    except Exception:
        info.update(passed=False, error=traceback.format_exc()[-1500:])
    # Suite-wide invariant (coordinator, 0.6.17): every caught parry EPA panic must be answered by the exact
    # support-function fallback (A2 epa-fallback), never silently dropped. Skipped when the fallback is switched off.
    counters = getattr(legophys.World, "caught_panic_counters", None)
    if counters is not None:
        c = {k: int(v) for k, v in counters(False).items()}
        info["caught_panic_counters"] = c
        fallback_off = os.environ.get("LEGOPHYS_NO_EPA_FALLBACK", "").strip().lower() not in ("", "0", "false", "off", "no")
        if not fallback_off and c.get("epa_panics", 0) != c.get("epa_fallbacks", 0):
            info["passed"] = False
            info["error"] = (info.get("error") or "") + (
                f"\ninvariant epa_panics == epa_fallbacks violated: {c.get('epa_panics')} != {c.get('epa_fallbacks')}")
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
