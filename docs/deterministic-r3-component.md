# Opt-in exact R3 binary64 component v1 — CPU prototype only

## Scope and status

A standalone component now computes

**R3(a,b) = RN-even-binary64(exact rational sum of three exact binary64 products).**

It is **not imported/wired into an existing producer, FK, renderer, model,
consumer, normalization or training path**. It does not repair the original
NumPy/Accelerate backend, change old labels or clear the blocked appearance gate.
Independent-local-FK policy remains: unequal upstream operands (including the
ordinal10 camera differences) still block exact whole-label equality. No
canonical-operand substitution, camera/geometry tolerance, source correction,
new candidate, GPU, physics, optimizer or learning claim.

## Exact component contract

- Each vector is exactly a built-in `list` or `tuple` of length3. The list is
  snapshotted. Each entry must have **type(value) is float** and be finite.
  Integers, bools, NumPy scalars/arrays, subclasses, generators, nested vectors,
  infinities and NaNs reject with `R3InputError`. No silent conversion.
- The six input values are interpreted as their exact IEEE754 binary64 values.
  Three products and their sum are computed exactly, without intermediate float
  product rounding. Individual ordinary-float products may overflow while the
  exact sum cancels to a valid finite value.
- The final result is rounded once, nearest-even. Exact mathematical zero is
  **+0.0**. Nonzero underflow retains the sign, including **-0.0**. Subnormal ties
  and the carry to minimum normal follow IEEE nearest-even.
- If that correctly rounded final result would be nonfinite, raise explicit
  **`R3ResultError`**. Never clip, return infinity or hide overflow.
- Caller promotion from source arrays and shape/layout binding belong to a
  separately specified future caller. This component does not consume source
  arrays or infer units/history.

`src/so101/deterministic_r3.py` decomposes each value into signed integer
significand×power-of-two, multiplies and aligns three exact products as integers,
then uses quotient/remainder/halfway/even-bit logic on the final integer. Normal
results retain53 bits; subnormal results are rounded on the2^-1074 lattice.
IEEE result bits are constructed explicitly. No BLAS, NumPy matmul/dot/einsum,
Decimal/Fraction oracle, fenv setting or thread/library/global configuration is
used by the arithmetic implementation.

## Explicit bit-copy dependency: full CPython API, NOT Stable ABI

Input bit inspection requires the **one authorized proper C helper**
`src/so101/_r3_bitcopy.c`. It checks `PyFloat_CheckExact`, then uses well-defined
`memcpy` from the address of header-defined `PyFloatObject.ob_fval` into uint64.
There is no floating conversion/comparison, `PyFloat_AsDouble`, guessed offset,
ctypes object-memory read, private-symbol lookup or fenv operation.

This is deliberately **CPython full C API, not Stable ABI**. Actual available
Python.h/cpython/floatobject.h, SOABI, extension suffix, source and binary hashes,
compiler/linker command and compiled Python version are recorded and checked.
Mac build used CPython3.12.16 headers; helper reports sizeof(PyFloatObject)=24
and sizeof(double)=8. Linux must build independently with its actual headers.
A Mac binary is not portable to Linux merely because the numerical function is.

Build only into a NEW owned directory (never pip install/shared site-packages):

```
PYTHONPATH="$PWD/src" /Users/matt/lego-robot/.venv/bin/python \
  scripts/build_r3_bitcopy.py --output "$PWD/outputs/NEW-R3-HELPER"
```

The builder prints the helper and receipt paths. Explicit opt-in API:

```python
from so101.deterministic_r3 import load_r3_component
r3 = load_r3_component(helper_path, build_receipt_path)
answer = r3([1.0, 2.0, 3.0], [4.0, 5.0, 6.0])  # exact32.0
```

There is no import-time build/install or unsafe Python-packer fallback. Missing
or wrong helper/header/source/binary/SOABI provenance raises `R3DependencyError`
or an explicit I/O/build error before use. The helper is loaded in the owned
process only; existing interpreter/packages/libraries are not modified.

## Fixed validation and independent references

Predeclared population: **32 named boundary cases +64 finite-bit vectors** from
private `Random(0x5233)` plus **one saved ordinal0 original operand case**.
No adaptive search/state selection. Every input in those97 cases is finite;
**75 return finite binary64 values,22 require explicit result-overflow errors**.
All97 outcomes match both independent references and the named literal expected
boundary bits:

1. Decimal arithmetic at5000 significant digits with **Inexact/Rounded traps**,
   exact Decimal.from_float inputs and a final binary64 conversion. Finite-double
   expansions/products/sums fit this bounded exact precision (under2800 decimal
   significant digits even with extreme exponent mixing).
2. Independent Fraction exact rational products/sum and binary64 conversion.

Neither reference uses the component's bit decoding or integer rounding code.
Cases include normal/subnormal halfway-even decisions, signed zeros, nonzero
underflow sign, minimum/maximum finite values, overflow midpoint, cancellation,
low terms exposed after cancellation and finite-product-overflow cancellation.

The saved source uses exact original delta/right operands from receipt SHA
`57d121d26803fb51d1b9960ff5be311bbe4cf5af929c876224315eb5268066a7`.
Result bits **`3f69244488c7247a`** equal the parent exact-rational/Mac correctly
rounded result, not a hardcoded reuse of old Linux's lower bit pattern. Both
independent component oracles agree too. This is a unit operand demonstration,
**not** substituting canonical operands into local FK or the old pipeline.

## Warning/fenv behavior and retained failures

Owned scoped C fenv diagnostics save the actual main-thread environment, clear
flags for measurement only, call the component with warnings-as-errors, record
flags/mode, then restore the complete original environment. The component itself
never clears or changes fenv. Reference-oracle arithmetic occurs outside that
measurement window and can legitimately leave incoming flags, which are preserved.

Final v5: **97/97 valid-domain fixtures +12/12 invalid fixtures pass**; zero
unexpected warnings/errors, **zero component flags after every call**, and exact
saved flags/rounding restoration. Signaling NaN is rejected without setting
FE_INVALID using the proper C bit copy. No original matmul replay was run.

Earlier evidence remains honest and separate:

- CPUv1: a validation-writer path-shadow bug prevented final receipt;97 valid
  rows had already persisted, all correct/zero flags. Failure/source retained.
- CPUv2/v3: pure-Python standard/native struct input packing correctly rejected
  signaling NaN but set FE_INVALID. Acceptance remained **failed**, not waived;
  all97 finite-domain math results were still independently correct. Both
  failed full receipts and sources are retained, not relabeled.
- CPUv4: the one proper full-C-API helper first passes the same97+12 population.
- CPUv5: identical helper/math with final fail-closed loader provenance checks
  and the same population; current source/report checkpoint. No alternative
  native workaround chain or global error/fenv suppression was added.

The final v5 report SHA is
`c4ce9501574b0501ffcadb5c51b27cbce2f09d4dcfd47f918229f4f035bb3c64`.
It protects/rechecks old candidate002, manifest, inventory001, blocked preflight,
portable wrapper and old two-operator receipt hashes, plus saved operand/parent
reference and renderer source. Old labels and the original failures are unchanged.

## Tests, reproduction and limits

**121 new component tests** pass (including actual owned-helper build, exact
oracles, invalid types, helper provenance/ABI negatives); full focused suite
**227 passed, zero skipped**. This is correctness validation, not a speed or
learning benchmark. No timing improvement is claimed.

CPU diagnostic reproduction uses a fresh directory:

```
PYTHONPATH="$PWD/src" /Users/matt/lego-robot/.venv/bin/python \
 scripts/validate_deterministic_r3.py \
 --saved-operands "$DATA/outputs/actual-lm-Mac-numerics-v1/Mac_ordinal0_receipt.json" \
 --parent-reference "$DATA/outputs/actual-lm-Mac-numerics-v1/parent-validation/lego-parent-mac-first-difference.json" \
 --data-root "$DATA" --output "$PWD/outputs/NEW-R3-CPU-VALIDATION"
```

Artifacts: `DATA/outputs/deterministic-R3-component-cpu-v{1,2,3,4,5}/`. Final v5
contains source, helper/build/header/fenv provenance, every fixed/invalid outcome,
report and bundle; host binaries are artifacts, not installed or committed.
The earlier proposal927 document can accompany this as history, but its
canonical-operand option is **not selected/authorized**. This component does not
solve ordinal10/upstream differences, warning causes in the original backend,
consumer chunk/history eligibility or missing appearance proof. Parent Linux
validation is complete: 144 component/integer tests and 213 combined focused
tests passed without skips. A separately built Linux CPython helper reproduced
all 97 fixed-input outcomes and 12 invalid rejections, exactly matching both
oracles and the frozen Mac inputs/outcomes, with no new component flags or
unexpected warnings. Parent evidence is
`outputs/deterministic-R3-component-cpu-v5/parent-validation-linux001/validation.json`
under the data root. Explicit future caller/producer scope is still required;
no producer, FK, renderer or active runtime adoption follows.
