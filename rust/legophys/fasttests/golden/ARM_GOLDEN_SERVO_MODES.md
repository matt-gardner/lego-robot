# Arm goldens: servo-mode keyed (0.6.12)

`arm_identity` selects the golden by servo mode (`scenes._servo_mode()`):

| file | mode | builds |
|---|---|---|
| `<name>.txt` | explicit servo | 0.6.6-0.6.11, and >= 0.6.12 with `LEGOPHYS_SERVO_EXPLICIT=1` |
| `<name>__implicit.txt` | implicit servo | >= 0.6.12 default, servo-main builds with `LEGOPHYS_SERVO_IMPLICIT=1` |

Implicit goldens recorded from A's candidate-0.6.12-a top 2472e5b
(`outputs/physics-a-wheels/cand-0612a/L13-top/legophys-0.6.12-*.whl`, venv 35bd049a3277065e):
arm_robot_only_identity 156ece16271c..., arm_with_catalog_brick_identity 3abb1bff3a25...
On the same wheel with `LEGOPHYS_SERVO_EXPLICIT=1` both scenes reproduce the 0.6.11 goldens byte-for-byte
(6efe1d557f27..., 5580fc0b0177...), confirming A's finding that the arm change is entirely the servo default.
