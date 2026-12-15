"""Write AUTHORITY.md: per-scene oracle authority + docstring. usage: python authority_table.py"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import scenes

rows = ["# Oracle authority per scene", "",
        "What each verdict rests on: **analytic** (closed form / exact LP), **rapier-held** (Lego-scale Rapier, "
        "geometry fidelity <= 5 um, holds or separates the identical scene), **invariant** (engine-independent bound "
        "or bit identity), **legophys-only** (legophys's own acceptance, no external reference), **report-only**.", "",
        "| scene | authority | what it checks |", "|---|---|---|"]
for n, (fn, tags) in scenes.SCENES.items():
    doc = " ".join((fn.__doc__ or "").split())
    rows.append(f"| {n} | {scenes.authority(n, tags)} | {doc[:220]} |")
open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "AUTHORITY.md"), "w").write("\n".join(rows) + "\n")
print(len(scenes.SCENES), "scenes")
