# Rolling resistance for catalog contacts: frozen design and tests (before code)

Approved by the coordinator as an explicit contact law. Implementation lands on top of B's 0.6.5-rc1, as part of the final 0.6.5.

## Law

For each catalog-pile contact manifold with total normal impulse P_n in a step:

- Let w_rel be the relative angular velocity, and keep only its component tangential to the contact normal n: w_t = w_rel - n (n·w_rel). Spin about n is NOT resisted (that is torsional friction, out of scope).
- Apply an angular impulse J_r that opposes w_t. It is solved as a projected angular row: |J_r| ≤ mu_r · P_n.
  - mu_r is a rolling-resistance length in metres.
  - Inside the bound it stops the rolling exactly; at the bound it decelerates (Coulomb-like stick and slip for rolling).
- The row uses the manifold's load only; there is no warm start across producers.
- Robot/arm contacts and legacy scenes are untouched and must stay byte-identical.

## Parameter

**Nominal mu_r = 1.0e-5 m (10 µm). UNMEASURED.**

- Derivation: dimensionless rolling coefficient c_rr ≈ 0.001–0.003, typical of hard polymer rolling on a hard flat surface in engineering rolling-resistance tables. Multiplied by a characteristic catalog radius of about 4–8 mm, this gives 4–24 µm.
- This is not a LEGO/ABS measurement and must not be reported as one.
- Per material: optional manifest field `rolling_resistance_m`, defaulting to the nominal value. A pair uses max(a, b), mirroring friction.

## Predeclared tests (exact)

**T1 — rolling cylinder stops in a bounded distance.**
- Setup: B's solid cylinder (part 127 manifest inertials), lying on the table, given v0 = 0.0665 m/s in rolling (w = v0/r).
- Energy prediction: d = (1/2)(m + I/r²) v0² · r / (mu_r m g).
- PASS: it comes to rest, with speed < 1e-4 m/s and spin < 3e-3 rad/s within the run, at a distance of 0.8–1.25 × d.

**T2 — the law doesn't hold things on slopes.** On a table tilted by 5° (rolling threshold atan(mu_r/r) ≈ 0.08°):
- A lying cylinder and a lying annular tube must roll down. PASS: downhill COM travel > 20 mm in 1 s.
- A box on a slope steeper than the friction angle (atan 0.5 = 26.6°; test 30°) must still slide. PASS: travel > 20 mm in 1 s.

**T3 — controls unchanged.**
- Box 11036 repro002 stays GREEN.
- check_api, check_catalog and check_settlement are byte-identical to 0.6.3.
- Arm/robot-only 8+8-tick comparison and the 52-fixture guard are bit-identical.
- B's F2, F3 and F4 regressions stay GREEN.

**T4 — cylinder residual.** repro_cylinder_energy both cases settle under the path gate within 15 s.

One run per test. An unexpected error means STOP.
