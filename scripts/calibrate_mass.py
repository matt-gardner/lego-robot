"""r3c catalog: calibrate each part's mass to its published BrickLink catalog weight.

usage: calibrate_mass.py IN_LIST.json BRICKLINK_WEIGHTS.json OUT_MANIFEST_DIR OUT_LIST.json

Source: BrickLink catalog item pages (https://www.bricklink.com/v2/catalog/catalogitem.page?P=<id>,
field item-weight-info, grams, 0.01 g resolution), fetched by bl_weight.py at >= 1.5 s/request
(robots.txt allows /v2/catalog/ for all agents). A part id without a BrickLink page is looked up
with its trailing pattern/variant suffix stripped (prints weigh the same as the base part); the
id actually used is recorded per part.

Rule (coordinator):
  factor = BrickLink weight / model mass             where a weight exists ("bricklink")
  factor = 1 / median(model/BrickLink) of the part's
           description category (first word)          where the category has >= 5 weighed parts
  factor = 1 / global median                          otherwise
  mass_kg *= factor; diagonal_kg_m2 *= factor; density_kg_m3 *= factor; center_of_mass and principal
  axes unchanged (uniform density scaling keeps the geometric inertia shape).

Known limitation (recorded in every manifest): the catalog's mass excess is geometric (LDraw top
and underside thickness; plates/tiles worst), so uniform scaling keeps the COM where the true COM
of the real part would sit slightly lower. Parts with metal inserts (weighted bricks) get the
real total mass at a uniform density: right mass, approximate COM/inertia.
Per-category ratios are logged in the receipt for revisiting if stability tests show sensitivity."""
import hashlib, json, statistics, sys
from collections import defaultdict
from pathlib import Path

MIN_CATEGORY = 5
# Coordinator: flag factors outside [0.67, 1.5] (metal inserts, model/real shape mismatch) for review or
# exclusion from pile eligibility: provenance.mass_calibration.nonuniform_mass_suspect / receipt.
SUSPECT_HI, SUSPECT_LO = 1.5, 0.67


def category(desc):
    return (desc or "?").split()[0]


def main():
    lst, blp, outd, outl = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])
    if outl.exists():
        raise SystemExit(f"{outl} exists")
    d = json.loads(lst.read_text()); bl = json.loads(blp.read_text())
    mans = {}
    ratios = defaultdict(list)
    for it in d["parts"]:
        raw = Path(it["manifest"]).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == it["manifest_sha256"], it["part_id"]
        m = json.loads(raw); mans[it["part_id"]] = m
        b = bl.get(it["part_id"])
        if b and b["weight_g"] > 0:
            ratios[category(it["description"])].append(m["inertial"]["mass_kg"] * 1000 / b["weight_g"])
    allr = [r for v in ratios.values() for r in v]
    gmed = statistics.median(allr)
    cmed = {k: statistics.median(v) for k, v in ratios.items()}
    receipt = {"source": "BrickLink catalog item weight (g)", "weights_file": str(blp), "input_list": str(lst),
               "global_median_model_over_bricklink": gmed, "min_category_samples": MIN_CATEGORY,
               "categories": {k: {"n": len(v), "median_model_over_bricklink": cmed[k]} for k, v in sorted(ratios.items())},
               "parts": {}}
    counts = defaultdict(int)
    for it in d["parts"]:
        pid = it["part_id"]; m = mans[pid]; cat = category(it["description"])
        b = bl.get(pid); mass_g = m["inertial"]["mass_kg"] * 1000
        if b and b["weight_g"] > 0:
            factor, how, src = b["weight_g"] / mass_g, "bricklink", {"bricklink_id": b["bricklink_id"], "url": b["url"], "weight_g": b["weight_g"]}
        elif len(ratios.get(cat, [])) >= MIN_CATEGORY:
            factor, how, src = 1 / cmed[cat], "category_median", {"category": cat, "median": cmed[cat]}
        else:
            factor, how, src = 1 / gmed, "global_median", {"median": gmed}
        counts[how] += 1
        suspect = factor > SUSPECT_HI or factor < SUSPECT_LO
        if suspect:
            counts["nonuniform_mass_suspect"] += 1
        inert = m["inertial"]
        inert["mass_kg"] *= factor
        inert["diagonal_kg_m2"] = [x * factor for x in inert["diagonal_kg_m2"]]
        inert["model"] = f"{inert.get('model')}+mass_calibrated_{how}"
        m["material"]["density_kg_m3"] *= factor
        m["material"]["mass_source"] = how
        m.setdefault("provenance", {})["mass_calibration"] = dict(src, factor=factor, method=how,
            nonuniform_mass_suspect=suspect,
            limitation="uniform density scaling keeps COM; real excess is geometric (top/underside), true COM slightly lower")
        text = json.dumps(m).encode(); h = hashlib.sha256(text).hexdigest()
        p = outd / pid / f"{h[:20]}.json"; p.parent.mkdir(parents=True, exist_ok=True); p.write_bytes(text)
        receipt["parts"][pid] = {"method": how, "factor": factor, "nonuniform_mass_suspect": suspect,
                                 "model_g": mass_g, "calibrated_g": mass_g * factor,
                                 "in_sha256": it["manifest_sha256"], "out_sha256": h, **src}
        it["manifest"], it["manifest_sha256"] = str(p), h
    d["note"] = (d.get("note") or "") + f" | r3c mass calibration to BrickLink weights: {dict(counts)}"
    outl.write_text(json.dumps(d, indent=1))
    (outd / "r3c_receipt.json").write_text(json.dumps(receipt, indent=1))
    print("parts", len(d["parts"]), dict(counts), "global median %.3f" % gmed)
    for k, v in sorted(receipt["categories"].items(), key=lambda a: -a[1]["n"]):
        print(f"  {k:12s} n={v['n']:4d} median model/BL {v['median_model_over_bricklink']:.3f}")


if __name__ == "__main__":
    main()
