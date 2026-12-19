# Isolated new-scene material construction

Opt-in runtime change `157456be`: a fresh dictionary is created inside a single `RecordedPhotoRenderer.__init__` only when `scene_local_materials=True`. Exact canonical JSON of the entire roughplastic construction spec keys the native BSDF (keys sorted, no quantization or inferred defaults); the dictionary is not global or retained for another scene. When disabled, original mesh material creation and inline primitive material paths remain in place. All triangles, material assignment by LDraw palette, normals, vertex colors, calibrated camera, profile and renderer seed/film are unchanged. Nothing is imported into a trainer by this experiment.

## Geometry/material sanity on actual fixtures (not timings)

| Recording | Material requests | Distinct complete specs | Stock explicit + inline | Shared explicit + inline | Realized native objects A→B | Meshes / triangles |
|---|---:|---:|---:|---:|---:|---:|
| VIEW 1733 | 217 | 101 | 210 + 7 | 101 + 0 | 217→101 | 210 / 457,725 |
| Heldleaf PLACE 1736 | 267 | 120 | 260 + 7 | 120 + 0 | 267→120 | 260 / 493,524 |

`check_local_material_bindings.py` verified each realized mesh's vertices, face indices, vertex_color array and canonical requested spec paired with the traversed properties of its **actually bound** BSDF. All rig/rim primitive bindings also verified. Matching AB manifest SHA-256: VIEW `7ac72d60e91f22afda7596eb389d2e78ebd4841bfdf52ca6c304e92fc0a1bc27`, PLACE `e33139b4ceb46161342876e0a64d38457aeb5678bae9fa976fdab22f5c7c4355`. Two unit tests cover same/different colors, roughness, internal and external IOR, nonlinear option, reordered keys, separate-scene ownership and per-triangle/vertex color binding. These are CPU correctness observations only.

## Native test, no standalone renderer-graph or process-isolation change

Benchmark pin `b44b7dc64582dcb14d5ae583a75aa8f7f58315b6` on corrected `927ca929`. The verified bundle is `$DATA/outputs/wrist-metal-render-benchmark/wrist-local-materials-b44b7dc64582.bundle`, SHA-256 `32cc6733bc338eb6d0387462854b61fc779ce4a5af2eb9412a7b0bae0c451389`. Only at an owner-coordinated slot that does not displace training:

```sh
export PYTHONPATH="$PWD/src" SO101_LDRAW_SOURCE="$DATA/lego-canonical/pieces/source"
"$PY" scripts/bench_scene_local_materials.py "$DATA/outputs/overnight-20261218/E/E-heldleaf-1736-place" --frame 490 --order ABBA
```

A uses the stock (non-frozen) path; B changes material sharing only. Each iteration builds a new scene, renders a fresh 320×240 1,024-spp wrist image, then same-family adjacent motion. Report actual `request_to_first_rgb_s`, `scene_open_s`, `first_render_read_s`, repeat range of stock and candidates, and material counts. Geometry/label/first+moving RGB verification occurs after the primary first-image timer; reference arrays are used only for comparison. No inference about true first-image speed from the earlier combined candidate, or about training from this single render. Do not equate an explicit constructor-count reduction with wall-time savings before a complete native run.
