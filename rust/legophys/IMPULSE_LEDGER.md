# The impulse ledger

Records what the last tick did to each body, in SI units. It only watches: the step moves bit for bit the same with it on.

```python
world.configure_impulse_ledger()        # on; forgets what was recorded. (False) turns it off
world.step(1)
view = world.impulse_ledger(body_id=1)  # None: all bodies
tick = view['last_native_interval']     # None until a tick was recorded
rows, gravity = world.last_contact_impulses(1)  # the same for one body, much faster
```

- `step(n)` keeps the **last tick only**, never a sum over n. `step(0)` keeps what is there. A failed step leaves nothing.
- An average force is an impulse divided by `dt_s`.
- `clear_impulse_ledger()`, a new body, an arm and `reset` forget the record and raise `epoch`. A restored world starts with the ledger off:
  it is not part of what `save()` gives.
- A body filter limits pairs and gravity. The arm's channels always cover the whole arm.

## A tick, schema `legophys-impulse-ledger-prototype-v2`

`pairs`, one per contact point:

| Field | Meaning |
|---|---|
| `a`, `b` | The two sides: `kind` (`static`, `pile`, `arm`), `body_id` or `link_id`. Link 0 is not body 0 |
| `application_point_world_m` | Where it acts |
| `impulse_on_b_world_ns` | On `b`; `a` gets the opposite |
| `normal_impulse_on_b_world_ns`, `tangent_impulse_on_b_world_ns` | Its two parts, by `normal_world` |
| `pure_couple_on_b_world_nms` | Torque of the hand's hold against twisting, on top of the lever arm; `a` gets the opposite |
| `moment_reference_a_world_m`, `..._b_...` | The points the moments refer to: centre of mass of a body, origin of a link |
| `moment_on_a_about_reference_world_nms`, `..._b_...` | Lever arm times impulse, plus the couple |
| `signed_gap_m` | Gap at the start of the tick, negative for overlap |
| `producer` | Which kind of contact: with the arm `arm_body_realtime` |

`subshape_id` is always null: the ledger does not say which part of a compound was touched.

`gravity`: impulse of the weight per body. `actuation`: the arm's joints and speeds before the motors act, the impulses of motors and
bias (weight and velocity terms together), and the mass matrix. These are not forces on a body.

A last-tick row of `last_contact_impulses(id)` is `(body is a, the other's kind, its id, impulse on b, normal part)`.

## What is missing

- Points with less than 1.6e-7 N s are left out, so a body's speed change can differ from the sum by a few of those.
- The torque of rolling resistance is not recorded.
- The arm's own momentum is not complete (`full_arm_momentum_complete=false`): weight and velocity terms are not separated.
- It is a record of the model, not a measurement. Where several points share a load, how they share it is the solver's choice.

Schema v1 (versions 0.5 and 0.6) also had `pose_corrections` and rows per substep. The step has neither.
