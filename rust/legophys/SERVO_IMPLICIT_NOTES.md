# Servo implicit mode (0.6.12 candidate) — branch notes

- `LEGOPHYS_SERVO_IMPLICIT=1`: MuJoCo position-actuator semantics. Actuator force
  `clamp(kp*e - kv_act*dq, ±forcerange)`; passive joint damping is unclamped. Damping (always) and
  kv_act (while unsaturated) are implicit: `M' = M + dt*diag(D_eff)`. Off: bit-identical to af166cc.
- Validation (servo-001 outputs): full --slow suite 109/116 vs 107. Fixed: servo_step x3, grasp 0.2/0.05.
  Regressed: arm identity goldens only. accept_068 ON 13/14 (8+8 drift q 2.1e-6 rad), OFF 14/14.
- Snapshots: worlds with an arm save as `LEGOPHYS\x00\x07` (Arm gained `damping`). Arm-free worlds stay
  byte-identical `\x06`. A `\x06` snapshot with an arm is rejected with an explicit error.

## When collection/training restarts
These check for the `LEGOPHYS\x00\x06` prefix and will reject format-7 arm snapshots. Update them to
accept `\x07`:
- src/so101/rust_demonstrations.py
- src/so101/rust_candidate_collection.py
- scripts/validate_rust_native_training.py
- tests/test_rust_candidate_collection.py, tests/test_rust_demonstrations.py
- rust/legophys/check_{annular,impulse_ledger,settlement,source_contacts}.py, qualify_normal_block.py
