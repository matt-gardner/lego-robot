"""Bounded coarse MPS diagnostic on actual projection inputs, not per-op events."""
from __future__ import annotations

import torch


def measure_projection_replay(work, *, iterations=20, denoising_steps=10,
                              event_factory=None, synchronize=None):
    """Measure a complete group repeatedly; never fabricate tiny-event timings.

    work values contain actual first/last inputs+outputs and the original bound
    projection callable from one observed sampling call. This isolated warm replay
    is diagnostic, NOT an exact attribution of the original critical path.
    """
    if not 1 <= iterations <= 100 or not work:
        raise ValueError("A bounded nonempty projection workload is required")
    event_factory = event_factory or (lambda: torch.mps.Event(enable_timing=True))
    synchronize = synchronize or torch.mps.synchronize
    invariance = []
    with torch.inference_mode():
        for (layer, operation), values in work.items():
            same_input = torch.equal(values["first_input"], values["last_input"])
            same_output = torch.equal(values["first_output"], values["last_output"])
            if not same_input or not same_output:
                raise ValueError("Actual prefix projection inputs/outputs were not bitwise invariant within the call")
            invariance.append({"layer": layer, "operation": operation,
                               "same_input": same_input, "same_output": same_output,
                               "actual_sampling_calls": values["calls"],
                               "input_shape": list(values["first_input"].shape)})
        synchronize()
        first, last = event_factory(), event_factory()
        first.record()
        outputs = {}
        for _ in range(iterations):
            for key, values in work.items():
                outputs[key] = values["function"](values["first_input"])
        last.record()
        synchronize()
        last.synchronize()
        # An invalid event is an error, never a zero-cost kernel or a speedup.
        elapsed = first.elapsed_time(last)/1000.
        if elapsed <= 0:
            raise RuntimeError("Coarse projection timing returned no positive elapsed time")
        for key, value in outputs.items():
            if not torch.equal(value, work[key]["first_output"]):
                raise ValueError("Actual replayed projection output changed")
    return {"iterations": iterations, "distinct_projections": len(work), "invariance": invariance,
            "coarse_gpu_span_s": elapsed, "amortized_one_group_s": elapsed/iterations,
            "estimated_same_groups_for_denoising_s": elapsed/iterations*denoising_steps,
            "denoising_steps_unchanged": denoising_steps,
            "scope": "Warm isolated projection-group replay on actual inputs; NOT exact original critical-path share, no per-small-op event claims"}
