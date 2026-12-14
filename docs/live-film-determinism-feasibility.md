# Live film determinism: bounded source inspection, not a proven PNG cause

## Useful conclusion

The installed renderer's repeated PNGs are not byte-identical on the preserved
workload. Pinned upstream source provides a credible producing-layer source of
order dependence: ImageBlock accumulates overlapping sample contributions with
floating-point atomic scatter-add. **No executed-kernel attribution establishes
that this caused the specific observed channels**, and no new GPU run was made.

There is no identified supported one-line determinism switch that preserves the
entire original sample/quality operator. Do not waive the failed exact-image gate
or try ignored/unsafe settings to make it appear fixed.

## Exact source evidence

Source inspected: Mitsuba3.9.1 commit478e193a183c21723f4a8251afc3ad29a8da4c5e,
with its pinned DrJit671cbb25244be8a9731ac7b0e40e60ff122b8f8d and
DrJit-core3b96411288b9938889045308654ba37d4ef24b71.

- `src/films/hdrfilm.cpp:273-286` creates a coalesced ImageBlock for JIT rendering.
- `src/render/integrator.cpp:309-355` seeds a wavefront of pixel*spp lanes, enables
  coalescing for spp>=4 and renders the sample wavefront into that block.
- `src/render/imageblock.cpp:107-124` implements accumulation with
  `scatter_reduce(Add, ...)` / packet scatter-reduce. Both coalesced and ordinary
  footprint paths call those accumulation methods. Disabling coalescing does
  not supply deterministic global ordering.
- `drjit-core/src/metal_scatter.cpp:77-163` implements local aggregation followed
  by relaxed floating atomic additions. Local aggregation reduces transactions;
  it does not impose a global sample-index summation order.

Floating addition is order-dependent. Re-seeding already happened in each
original call and cannot by itself order contending floating additions. This
source-level possibility is narrower than a complete causal explanation: path
tracing, JIT compilation and other backend operations have not been independently
falsified as contributors to the actual differences.

### Tempting non-fixes ruled out from source

- HDRFilm `compensate=true`: lines220-224 explicitly warn that Kahan-style
  compensation was removed and the option is **ignored**. Not a fix or test.
- ReduceMode.Expand: core/jit.h specifies it is **LLVM-only**; other backends
  interpret it as Auto. Not a Metal determinism switch.
- ReduceMode.NoConflicts: requires a caller guarantee that destinations do not
  conflict. The normal film plainly has multiple spp/filter contributions to
  pixels. Asserting this guarantee would be incorrect, not an optimization.
- Fewer samples, different filter, reduced resolution or lower path depth: change
  quality/operator and are outside the assigned unchanged-quality requirement.
- `samples_per_pass`: changes wavefront shape/sampler seeding/advance schedule in
  the integrator, not merely an accumulation-order flag. Keeping total spp64
  does not prove equal original rays/samples. It must not be slipped in as an
  unchanged-workload fix; no such experiment was run.
- A higher-precision output *file component format* is not evidence that the
  underlying float32 ImageBlock atomic accumulation changed.

## Genuine deterministic root-fix shape (not implemented)

One possible exact-quality redesign is to retain each original sample's radiance,
position and filter weights, then compute each destination pixel with a fixed
sample-index reduction order. It must retain the original independent sampler
wavefront, complete64spp/path depth, tent footprint, exposure/gamma and every
sample; no stochastic/sample/geometry substitute.

At320x240x64, there are4,915,200 sample lanes. Merely storing four float32 sample
channels costs78,643,200bytes (~75MiB), excluding positions/weights/indices and
path state. Naively materializing four tent-footprint contributions is roughly
four times that value storage. These are arithmetic storage estimates, **not
measured runtime or memory use**. A destination-centric gather/fixed tree could
avoid sorting but needs a carefully specified stable order and edge semantics.
A deterministic sum is not guaranteed to match a historical nondeterministic
sum's bytes; it needs a separately named/versioned qualification, with exact
rays and independent geometry/appearance falsifiers preserved.

The current stock C++ SamplingIntegrator calls ImageBlock methods directly;
there is no established process-local Python flag to substitute this algorithm.
An isolated custom integrator/film implementation or isolated backend build is
a materially broader source project than the measured camera fix. It should
have a bounded owner/protocol agreed with the coordinator before work, not turn
this helper into an unbounded generic renderer rewrite. Integer fixed-point
rounding, box-filter substitution or atomics marked conflict-free are not
acceptable shortcuts.

## Current identities and limits

Read-only hashes captured **after** the completed camera experiments (not
retroactively called preflight pins):

- Owned installed `plugins/hdrfilm.dylib`:
  `9862ffc20f5c7d3302ee3d4a0713b45e8fd81f804f9ca4b1cb62d3ebe9f0895e`.
- Owned installed `plugins/path.dylib`:
  `13a72c70f2e2cb1a03df5de80bb5f03636b87e012339879d5512c665ca84aaab`.
- Tagged `src/render/imageblock.cpp`:
  `f4240c48a7e1e4c4a08e0707f0416a2cdef34dd816a8b143ef4e5667b67459fc`.
- Tagged `src/films/hdrfilm.cpp`:
  `381e378066b746d9d0c4f1787770663631b256690f3eb0420b678fe885a3b19b`.

Matching version/header/source provenance is not proof that opaque installed
film binaries are an unmodified build of that tag. No installed/global source,
library, thread/error configuration or service was changed. No new render,
policy, optimizer, native step or training acceptance occurred in this inspection.

## Coordinator decision boundary

The packed camera candidate retains its real descriptive performance signal and
its failed exact-image criterion. The next practical choice is either a bounded
deterministic accumulation project, or prospective qualification of the separately
named forward-RGB repeatability contract already proposed. Neither choice clears
historical cross-host labels/FK/warnings or permits candidate adoption by itself.
