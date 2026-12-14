# R3 static correctness review (proof sketch, not new qualification)

This reviews the opt-in component in dc7771e. It adds no execution, test corpus,
producer integration, contract waiver, arithmetic variant, GPU work or learning
claim. It complements the existing independent-oracle tests; it is **not**
machine-checked formal verification or proof of the whole label/FK pipeline.

## 1. Exact input interpretation and bounded state

For each finite binary64 input, the copied bits encode an exact signed integer
significand `s` and integer power `p`, so `x = s*2**p`:

- Subnormal/zero exponent field0: `s = signed fraction`, `p = -1074`.
- Normal exponent fieldE: `s = signed(2**52 + fraction)`, `p = E-1075`.

Thus `abs(s) < 2**53` and `-1074 <= p <= 971`. The full-C-API helper copies
header-defined storage to integer bits; it does not convert or compare a C
floating value. Exponent field2047 is rejected using integer comparisons, before
any arithmetic on a NaN/infinity. Exact builtin-type checks prevent coercion or
subclass callbacks. Snapshotted literal list/tuple entries keep immutable float
objects alive during evaluation.

Each exact product is `t*2**q` with `abs(t) < 2**106` and
`-2148 <= q <= 1942`. Let `k` be the smallest power among nonzero products.
The implementation sums `t << (q-k)` exactly as Python integers. Every alignment
shift is nonnegative and at most4090. A conservative bound on the magnitude of the sum
is below `2**4198`. The internal integer sizes are therefore bounded by the fixed
six-binary64 input domain, not arbitrary caller integers or vector lengths.
Finite-product overflow/cancellation never requires constructing an overflowing
float. Zero products may be omitted without altering the exact real sum.

## 2. Nearest-even integer rounding primitive

For nonnegative integerN and positive shiftS, `divmod(N,2**S)` gives Q,R with
`0 <= R < 2**S`. Comparing R to half the denominator implements nearest rounding.
At equality, incrementing exactly when Q is odd implements ties-to-even. There
is no approximation in quotient, remainder or halfway comparison. Nonpositive
shifts are exact integer left shifts and require no rounding.

The implementation separates the sign from a nonzero exact sum, rounds its
magnitude symmetrically and restores the sign in the result bits. If the exact
sum is zero, the component's explicit policy returns +0.0, including cancellation
and all signed-zero products. This zero policy is not inferred from host FMA.

## 3. Normal result branch

Let the exact positive magnitude be `N*2**k` and L=N.bit_length(). The true floor
binary exponent is `L-1+k`. When it is at least-1022, rounding N to53 significant
bits represents the nearest points of the binary64 lattice at that scale.

The rounded significand is in `[2**52,2**53]`. The only possible excess is exactly
`2**53`; shifting it right once and increasing the power yields the correct
renormalized carry. After that, the significand is in `[2**52,2**53)` and the
unbiased exponent is `rounded_power+52`. Packing that exponent/fraction is exact.

If the final exponent exceeds1023, nearest-even rounding has reached a nonfinite
result and the component raises `R3ResultError` instead of clipping. This includes
the overflow midpoint: the carry goes to the even next power of two, rather than
silently saturating at the maximum finite significand. Values below the midpoint
can still round to maximum finite and are not prematurely rejected merely
because their exact sum is slightly larger than that finite endpoint.

## 4. Subnormal result branch

Below the minimum normal, all representable magnitudes lie on the fixed lattice
of multiples of2**-1074. Rounding the exact magnitude in those units gives
`round_even(N*2**(k+1074))`, exactly what the integer shift primitive computes.

The result cannot exceed2**52 units in this branch; equality is the carry to the
minimum normal. Smaller positive units pack directly as the fraction field.
Zero rounded units retain the sign of a **nonzero** exact sum, giving negative
zero for negative nonzero underflow. That differs intentionally from the exact
zero case. Half-minimum-subnormal and odd/even subnormal ties use the same exact
quotient/remainder rule, not a separate floating underflow path.

## 5. What the reasoning and measurements do NOT establish

- The reasoning assumes a correct exact header-defined bit copy and ordinary
  Python arbitrary-precision integer semantics. The helper is CPython full API,
  not Stable ABI; host/header/source/binary checks and a rebuild remain required.
- No unsafe struct fallback, guessed object offset or source-array promotion is
  justified. The failed pure-Python signaling-NaN inspections remain failures.
- Actual flags/warning behavior was measured with the owned scoped diagnostic in
  the recorded environment (rounding mode0). This review does not claim an
  exhaustive runtime qualification under every external tracing/fenv setting.
- The independent Decimal5000 oracle has enough precision for exact finite-input
  products/sums: decimal scales are no smaller than-2148 for products, and even
  alignment with the largest product requires fewer than2800 significant decimal
  digits. Traps prevent unobserved oracle arithmetic rounding; Fraction provides
  a second independent reference path. These tests are evidence, not exhaustive
  enumeration of every possible six-float tuple.
- Equal exact operands imply this component's same defined result. Unequal
  upstream local-FK/camera operands need not produce equal results. Ordinal10,
  the original backend warnings, producer/history eligibility and appearance
  proof remain separate unresolved gates. No canonical-operand substitution,
  tolerance, old-label rewrite or pipeline readiness follows from this sketch.
