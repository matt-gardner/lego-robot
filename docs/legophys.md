# legophys: the physics engine

`rust/legophys` moves LEGO pieces and the SO-101 arm. It is a Rust library with a Python package (`from legophys import
World`). Lengths inside are millimetres; everything in Python is SI, quaternions are wxyz, and velocities are in the
world's axes.

From version 0.7 there is one step, made to run in real time: 2 ms of physics in less than 2 ms. The solver of
versions 0.6 is gone from the source. Its wheels stay in the data folder's `engine`, because a recording only
reproduces in the build it was made with (`ENGINES` in `src/so101/demo_recorder.py`).

## How a tick works

`pile/realtime.rs`, once per tick for the pile and the arm together:

1. **Contacts** (`pile/fast_contacts.rs`). Pairs that are near get up to four points per contact plane and eight per pair.
   A pair is searched again only when it has moved more than `LEGOPHYS_CONTACT_SLIDE` or turned; until then its
   points move along. Points keep their number for as long as they are the same place on both pieces.
2. **Sleep.** Groups of touching pieces that have stayed within 0.01 mm for 100 ticks, with neither the arm nor a moving
   piece near, keep their places and take no part.
3. **One implicit solve** (`cone.rs`, laws in `soft.rs`). Every contact is a stiff damped spring. Its load, its
   friction and, at the hand, its hold against twisting lie in one cone. The solver goes through the inside of the cones;
   each of its steps is one factorisation in blocks of six (`sparse.rs`). What a contact has carried is remembered,
   so a pile at rest does not sink into its springs. Rolling resistance is a limit of its own.
4. **Move.** If a piece went farther than its contacts were searched for and would end inside something, the tick is
   done again from its start with those contacts too.

The joints' dry friction is solved together with the contacts. A joint that it holds remembers what it bore, as contacts do, so
it does not creep under a load.

### What it does not do

- Flat tiles pressed at the rim with 0.3 N tip over in 3 of 18 cases (`bench/turning.py`), in MuJoCo in none.
- A grip at friction 0.02 lets go at about 95% of what ideal friction would carry (0.6: about 98%). A block below 0.3 g at that
  friction may be squeezed out when the finger comes down on its edge. Both are marked as known failures in `tests/test_grip_limit.py`.
- On piles of about 100 pieces that the hand drags through, single ticks can take more than 2 ms.
- Gravity is fixed. Sleeping pieces would not notice if it turned.
- Contact stiffness, rolling resistance and friction are model values, not measured on real pieces.

## Settings

Environment variables, read once per process. None is needed: the defaults are what was tested, except that a machine with
free cores should set `LEGOPHYS_CONTACT_THREADS=4`. Those that are set appear in `legophys.CONFIG`.

| Variable | Default | Meaning |
|---|---|---|
| `LEGOPHYS_PROFILE` | | `exact` sets `LEGOPHYS_INITIAL_REPAIR=1`; other names are refused |
| `LEGOPHYS_INITIAL_REPAIR` | 0 | 1: before a new world's first step, take bodies apart that start inside each other. Restored worlds are left alone |
| `LEGOPHYS_INITIAL_REPAIR_MIN_UM` | 100 | From which overlap on, in micrometres |
| `LEGOPHYS_CONTACT_THREADS` | 1 | Threads for the contact search. The result is the same for any number |
| `LEGOPHYS_CONTACT_SLIDE` | 0.3 | How far (mm) two shapes may slide along their contact before they are searched again |
| `LEGOPHYS_CONTACT_BOUND` | 0.1 | Tolerance (mm) for how long a pair's search stays valid. Restored worlds keep the one they were saved with |
| `LEGOPHYS_CONTACT_NEAR_FIRST` | off | Prefer the deepest points on the table by this much (mm). Tips tiles over |
| `LEGOPHYS_SOFT_K` | 3e4 | Stiffness of a contact point, N/m |
| `LEGOPHYS_SOFT_GRIP`, `_FIRM` | 10, 10 | How many times stiffer: hand and piece; arm and table, arm and itself |
| `LEGOPHYS_SOFT_DAMP`, `_FIRM_DAMP` | 3000, 3000 | Damping of the same two, N s/m. It must grow with the stiffness: at 300 the jaw swung between 0 and 66 N |
| `LEGOPHYS_SOFT_EASE` | 0.02 | Seconds in which overlap falls by a factor of e |
| `LEGOPHYS_SOFT_HAIR` | 0.01 | Gap (mm) below which a remembered load lets go as slowly |
| `LEGOPHYS_SOFT_KEEP` | 1 | Share of the last load that is remembered |
| `LEGOPHYS_SOFT_TWIST`, `_ROLL` | 5, 0 | How far (mm) from a point the hand holds against twisting, and against rolling. With rolling in the cone a grip slipped |
| `LEGOPHYS_SOFT_ROLLING` | 1 | 0: pieces roll without resistance |
| `LEGOPHYS_SOFT_JOINTS` | 1 | 0: joint friction before the contacts instead of with them |
| `LEGOPHYS_SOFT_SLEEP` | 1 | 0: no piece sleeps |
| `LEGOPHYS_SOFT_CALM` | 20 | Change of speed (mm/s) in the last tick from which on the solver starts as far out as it can |
| `LEGOPHYS_SOFT_STEPS`, `_SETTLED` | 12, 0.2 | Steps of the quick solver after which the sure one may finish, and the change of speed (mm/s) at which it stops earlier. With 8 a tick in a dragged pile takes a sixth less, but pressed tiles turn more wrongly |
| `LEGOPHYS_CONE_BEGIN`, `_LEAST` | 10, 0.003 | How far from the exact law it starts at most, and how near it ends, mm/s |
| `LEGOPHYS_CONE_SHRINK`, `_HOLD` | 0.1, 0.05 | Shrinking of that distance per step; how near a contact may come to its cone's side |
| `LEGOPHYS_CONE_SHARE` | 0.5 | Part of the way that a slip goes per step. At 0.25, together with `CONTACT_NEAR_FIRST`, 17 of 18 tiles tipped |
| `LEGOPHYS_CONE_LOOSE`, `_MISSED` | 30, 5 | When a solve that has not settled is done again the sure way, mm/s |
| `LEGOPHYS_CONE_NEAT` | 0.002 | Force (N) that a contact cannot give, such as a pull, from which on a solve is finished the sure way; a hundredth of it at the hand. Costs a fifth to a quarter of the time in a dragged pile; without it contacts pulled with up to 0.6 N for a tick |
| `LEGOPHYS_CONE_ROUNDS`, `_AGREED` | 4, 3 | Most solves with fixed slips, and by how much (mm/s) these may be off |

Reports for looking into a tick, all off by default: `LEGOPHYS_SOFT_LOG=N` (a line every N ticks: steps, points, times),
`LEGOPHYS_SOFT_WATCH=BODY` (its contacts in every tick), `LEGOPHYS_SOFT_DUMP=FOLDER` with `LEGOPHYS_SOFT_TROUBLE=MM_S` (problems that did
not settle), `LEGOPHYS_DIAG_CONTACT_CHECK=1` (every tenth tick, each near pair searched whole beside what the finder says).

The settings of versions 0.6 (`LEGOPHYS_STICK_*`, `REST_*`, `GRIP_*`, `NEWTON_*`, `SUBSTEP*`, `REALTIME` and so on) do nothing any more and are
not reported. The recorder compares the settings of a build with what it reports, so the entry of such a build must not
name them: `settings={'LEGOPHYS_PROFILE': 'exact'}`, `defaults={}`.

## Worlds

- `World(solids)`, `World.primitive_3001()`: many copies of one shape on the table. `add(xyz, wxyz)`.
- `World.from_catalog_part(manifest, xyz, wxyz)`, `add_catalog_part(...)`: pieces from catalog manifests, below.
- `add_static_box(...)`, `add_static_catalog_part(...)`: fixed things. Contacts name them by ids from 1,000,000 and 1,500,000 on.
- `World.from_compiled(xml, description)`: a scene with the arm. Use `legophys.mjcf_scene.load(xml, assets, qpos)`, which
  compiles the XML with MuJoCo, checks it and builds the description. It takes the SO-101 and free pieces, not any MJCF:
  options, masks, inertias or gravity compensation that the engine does not have are refused.

The table's top is at z = -0.003 m and reaches 0.4 m to each side; what leaves it falls.

`poses()`, `velocities()` and the other lists hold the moving bodies in order; body **ids start at 1**, 0 is the table, so body
`i` is `poses()[i - 1]`. Velocities are those of the centre of mass. Links of the arm count from 0: 0 is the shoulder,
4 the gripper, 5 the moving jaw. `mapping()` gives names, ids and qpos offsets.

`step(n)` takes n ticks of `dt` (`tick`, `time` count them) and returns the deepest overlap in metres. An error inside, or a
value that is not finite, raises `legophys.EngineError`; the world then refuses to step until it is reset. `control(goals)` takes
six joint targets in radians, held until changed.

### Saving

`save()` gives bytes; `World.restore(bytes)` makes a new world of them and `reset(bytes)` puts them into this one, or leaves it
unchanged if they are invalid. A restored world goes on bit for bit in the same build. The bytes are for trusted use only, not an
exchange format, and saving a restored world need not give the same bytes.

Worlds saved by versions 0.6 can be read. What their solver remembered of contacts is skipped, so the first tick starts without
loads. **States that 0.6 saved while the hand held a piece are not supported:** the grip has to build up again, and
the piece may slip.

### Contacts and forces

| Call | Gives |
|---|---|
| `current_contacts()`, `current_arm_contacts()` | Overlaps at the present poses, searched from nothing as the step does: `(a, b, gap)`, `(link, body, gap)`; gaps in metres, negative where they overlap. For the arm up to 3 um apart counts too, because a firm grip overlaps by far less. Changes nothing |
| `current_self_contacts()` | The same between the arm's links |
| `contacts()`, `arm_contacts()`, `self_contacts()` | What touched in the last tick (gap up to 5 um) |
| `support_impulses(id)` | How much each neighbour lifted a body in the last tick, in units of 2.67e-6 N s |
| `jaw_loads(id)` | Normal force of gripper and jaw on a body over the last tick, N |
| `arm_depth()` | Deepest overlap of the arm with anything so far, metres |
| `pieces_left_out()` | How many pieces slept in the last tick |

What the last tick found is not saved: on a restored world these lists are empty until it steps.

The **impulse ledger** records every push of the last tick. `configure_impulse_ledger()` turns it on (and forgets what was recorded),
`impulse_ledger(body_id=None)` gives all of it, `last_contact_impulses(id)` quickly what concerns one body. `pairs` holds the
impulse on `b` in N s (`a` gets the opposite), split into normal and tangent, with the point, the gap and, at the hand, the torque against
twisting. Points with less than 1.6e-7 N s are left out, so sums can miss a speed change by a few of those. The torque of
rolling resistance is not recorded. The step moves the same with the ledger on or off.

### Has it come to rest?

`configure_settlement(window_s, max_motion_m=1e-4)` watches every body and link over a window of ticks; `settlement(criterion)`
reports. `path` adds up all motion, there and back; `envelope` bounds the distance between any two poses in the window. Turning counts with
the body's radius. A window that is not full, or a value that is not finite, never passes. New bodies, an arm, reset and
restore start it anew.

## Catalog manifests

JSON text, `schema="rust-catalog-part-v1"`, `schema_version=1`. Unknown kinds and fields are refused.

- `units`: `length="m"`, `mass="kg"`, `inertia="kg*m^2"`. `frame`: `up="+Z"`, `handedness="right"`,
  `ldraw_to_body=[[1,0,0],[0,0,1],[0,-1,0]]`, `metres_per_ldu=0.0004`. Shapes are already in the body's frame.
- `inertial`: `mass_kg`, `center_of_mass_m`, `principal_axes_wxyz`, `diagonal_kg_m2`, `model`. Used as given; the density changes nothing.
- `material`: `friction`, `density_kg_m3`, `measured`, optional `rolling_resistance_m` (10 um if missing). Of two bodies the larger friction
  and the larger rolling resistance count; the table has friction 1.
- `shapes`: each with `pose={"xyz", "quat"}` and one of
  `box` (`half_extents_m`), `cylinder` (`radius_m`, `half_length_m`, along z), `convex_hull` (`vertices_m`),
  `annular_tube` (`axis="+Z"`, `outer_radius_m`, `inner_radius_m`, `half_length_m`). Cylinders and tubes may be cut by end planes.
- `provenance`: kept by the caller, not by the engine.

A tube is an exact ring (`tube.rs`): what fits its bore goes in. A `cylinder` is always full.
`body_mass_properties()` returns what the engine uses.

## Building and testing

```sh
maturin build --locked --release --features python -m rust/legophys/Cargo.toml --out /tmp/wheels
# Needs libpython 3.12 to link. The two settings only make it compile faster; results are the same.
CARGO_PROFILE_RELEASE_LTO=off CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16 cargo test --release --locked --features python --lib --manifest-path rust/legophys/Cargo.toml
```

`pile/scenes.rs` holds the scenes with a known answer: slopes at the friction angle, tipping, a drop, a wall, rolling. Three older
tests need files or robot values that are not in the repository and fail without them: two in `arm_catalog_append.rs`, one of the servo.

`rust/legophys/bench`: `turning.py` tiles dragged and pressed by a point, against MuJoCo; `fresh_pushes.py` pushes in piles; `realtime.py` time per
tick; `plates.py`, `dips.py`, `drop_on_pile.py` rest and falls; `press.py` the hand pressing down, and replays of recordings.
Compare timings only between builds run in turns on the same machine.
