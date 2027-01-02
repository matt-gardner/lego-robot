# Handover: what rides on a held piece is tipped off

State of 2 January 2027. Branch `helper/shake-off`, on top of 0895671d. Only for `Arm.lessons = False`.

## What the planner does now

1. **Tipping** (`shake_off.py`, `Place.laden`, `Place.frees`). As soon as the jaws alone carry a piece and others that came up touch it, the hand leans and turns until they fall. Their middle stays as near to its place as the arm allows, so they travel little. Then the hand turns back and the place goes on.
   - Up to 4 ways are carried out in the engine from a saved state, which is then put back. The first that works is taken. If none does, the try goes on as before.
   - A way works if every rider is off, none came along more than 77 mm (the limit of 80 stays), both jaws touch the piece and it slips no more than 3 mm in the last 0.2 s. Before that it may turn in the jaws.
   - It is tried when riders have come 10 mm, again at 30 mm, and at the end of the lift.
   - The wrist alone is rarely enough: hollow tiles stay on a plate's studs at 57 degrees and fall at about 90.
2. **Aiming again** (`missed`). A piece that comes to rest flat but 10 to 60 mm beside its goal is placed once more in the same way, let go as far to the other side. A plate that hangs steep in the jaws topples about 2 cm when it is let go.
3. **Memory** (`finger_room.grid_of`, `finger_room.blocks`). Main had both faults too.
   - 16 finger grids of 67 MB were kept, one for each new arm object. Now two are kept, by shape.
   - All hands were asked at once about a large piece's own points. Now in blocks.

## Results

Main is 0895671d; the branch is measured at 3844a4fe, the last change to its code.

| | Main | Branch |
| --- | --- | --- |
| Matt's 8 x 24 plate from his start | not found, 35 tries, 385 and 397 s | found, 123 s |
| the same, 4 hands at or near his start and 4 at or near home | not run | 8 of 8, median 45 s |
| 65 earlier starts, found in 150 s each | 58 | 58, none lost |
| their median seconds | 3.9 | 3.2 |
| 60 crowded pieces, each to be placed, found in 120 s each | 35 | 39, none lost |
| their median seconds | 39 | 32 |
| largest memory seen in one search | 4.1 GB | 1.2 GB |
| memory held after 15 and 19 searches in one process | 1.11 GB | 0.51 GB |

- The 60 pieces are those of `helpers/cde2c47a`, but to be placed: a grasp does not use the new code. For three of the four that are gained, main had run out of time.
- Of the 39, two were won after tipping and five by aiming again; one of these needed both.
- All 16 grasps among the starts have the same joint orders as on main. So have 24 of 24 lessons, 13 of them with motion.
- Tools: `helpers/shake-off`; their paths point to `/tmp/so`.

## Open

- The riders come close to the limit: 79 mm of 80 from Matt's own start.
- Tipping waits until the jaws alone carry the piece. Whether it also helps while the far end still hangs in its neighbours was not tried.
- For a mere grasp nothing is tipped: its verdict does not mind riders.
- A piece that is held already when a place begins is tipped as well, but that was not tested, and it is not aimed again.
- While ways are tried, up to some seconds, the page's stop button has no effect.
- Memory was measured for the planner alone, without the page's server.
- The single tries were not timed; seconds of main and branch come from runs at different times on a shared machine.
