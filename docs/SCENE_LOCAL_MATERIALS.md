# Isolated new-scene material construction

Opt-in runtime change `157456be`: a fresh dictionary is created inside a single `RecordedPhotoRenderer.__init__` only when `scene_local_materials=True`. Exact canonical JSON of the entire roughplastic construction spec keys the native BSDF (keys sorted, no quantization or inferred defaults); the dictionary is not global or retained for another scene. When disabled, original mesh material creation and inline primitive material paths remain in place. All triangles, material assignment by LDraw palette, normals, vertex colors, calibrated camera, profile and renderer seed/film are unchanged. Nothing is imported into a trainer by this experiment.

## Geometry/material sanity on actual fixtures (not timings)

| Recording | Material requests | Distinct complete specs | Stock explicit + inline | Shared explicit + inline | Realized native objects A→B | Meshes / triangles |
|---|---:|---:|---:|---:|---:|---:|
| VIEW 1733 | 217 | 101 | 210 + 7 | 101 + 0 | 217→101 | 210 / 457,725 |
| Heldleaf PLACE 1736 | 267 | 120 | 260 + 7 | 120 + 0 | 267→120 | 260 / 493,524 |

`check_local_material_bindings.py` verified each realized mesh's vertices, face indices, vertex_color array and canonical requested spec paired with the traversed properties of its **actually bound** BSDF. All rig/rim primitive bindings also verified. Matching AB manifest SHA-256: VIEW `7ac72d60e91f22afda7596eb389d2e78ebd4841bfdf52ca6c304e92fc0a1bc27`, PLACE `e33139b4ceb46161342876e0a64d38457aeb5678bae9fa976fdab22f5c7c4355`. Two unit tests cover same/different colors, roughness, internal and external IOR, nonlinear option, reordered keys, separate-scene ownership and per-triangle/vertex color binding. These are CPU correctness observations only.

## Native Metal result: construction win, smaller first-image win

The PLACE f490–491 ABBA trial completed rc0 on native Metal. Four independent scene constructions in one process; **stock trace, no graph replay or worker isolation**. Times are measured seconds, including actual sRGB conversion/readback.

| Arm | Scene open | First render + readback | Start of scene open → first RGB | Next moving render |
|---|---:|---:|---:|---:|
| A0 stock | 13.538 | 12.871 | 26.409 | 13.373 |
| B0 shared | 7.529 | 17.550 | 25.079 | 13.334 |
| B1 shared | 7.023 | 16.000 | 23.023 | 12.315 |
| A1 stock | 18.496 | 16.454 | 34.950 | 12.387 |

Mean scene-open saving was **8.741 s** (16.017→7.276). The first-render stage was **2.113 s longer on average** (14.662→16.775); don't report the open-stage gain alone. Mean request-to-first-image fell **6.628 s / 21.6%** (30.679→24.051). Both B totals were below both stock totals, but the stock spread was 8.541 s, larger than the mean difference. Thus this is a measured cold construction improvement and a favorable end-to-end observation, **not an established repeatable 21.6% first-image speedup**. Next-render ranges overlap, with no demonstrated warm benefit. Draw Things CLI was observed at both endpoints, normal memory pressure; one recording, two repeats per arm, not a fully isolated device or trainer benchmark.

On Metal, A realized **267** BSDF objects (260 explicit + 7 inline), B **120** (120 explicit + 0 inline), with **120 distinct complete specs** and 267 bindings throughout. The manifest of 260 actual meshes / 493,524 triangles including ordered vertex colors and actual BSDF properties was identical across all arms (`0e7f1707c6e9f538dbb2f1428fe233505e50c9f9754a8c9414e3344020bf527b`). Both frames' two-role masks/labels and poses matched exactly. At f490 both B runs and stock repeat differed from A0 in four of 230,400 channels by one code. At f491 all RGBs were byte-identical. No deployment, training throughput or combined replay effect is claimed.

Receipt: `$DATA/outputs/wrist-metal-render-benchmark/studio-materials-b44b7dc6-a/materials.{jsonl,stderr,receipt.json}`; raw JSONL SHA-256 `826572d5065ca2d0a37ecd303df88bd1b5f333881642a14cf2a7b42ed9f2ca14`.

## Reproduction

Benchmark pin `b44b7dc64582dcb14d5ae583a75aa8f7f58315b6` on corrected `927ca929`. The verified bundle is `$DATA/outputs/wrist-metal-render-benchmark/wrist-local-materials-b44b7dc64582.bundle`, SHA-256 `32cc6733bc338eb6d0387462854b61fc779ce4a5af2eb9412a7b0bae0c451389`. Only at an owner-coordinated slot that does not displace training:

```sh
export PYTHONPATH="$PWD/src" SO101_LDRAW_SOURCE="$DATA/lego-canonical/pieces/source"
"$PY" scripts/bench_scene_local_materials.py "$DATA/outputs/overnight-20261218/E/E-heldleaf-1736-place" --frame 490 --order ABBA
```

A uses the stock (non-frozen) path; B changes material sharing only. Each iteration builds a new scene, renders a fresh 320×240 1,024-spp wrist image, then same-family adjacent motion. Report actual `request_to_first_rgb_s`, `scene_open_s`, `first_render_read_s`, repeat range of stock and candidates, and material counts. Geometry/label/first+moving RGB verification occurs after the primary first-image timer; reference arrays are used only for comparison. No inference about true first-image speed from the earlier combined candidate, or about training from this single render. Do not equate an explicit constructor-count reduction with wall-time savings before a complete native run.
