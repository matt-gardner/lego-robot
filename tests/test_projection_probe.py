"""Regression: use two coarse timing events, never invalid tiny per-op pairs."""
import pytest
import torch

from so101.control_model.projection_probe import measure_projection_replay


def workload():
    linear = torch.nn.Linear(3, 2, bias=False)
    calls = []
    def function(value):
        calls.append(1)
        return linear(value)
    result = {}
    for index, operation in enumerate(("k_proj", "v_proj")):
        value = torch.full((1, 4, 3), float(index))
        output = linear(value)
        result[(1, operation)] = {"first_input": value, "last_input": value.clone(),
            "first_output": output, "last_output": output.clone(), "function": function, "calls": 10}
    return result, calls


def test_coarse_group_has_only_two_events_and_all_actual_work_is_executed():
    work, calls = workload(); events = []; waits = []
    class Event:
        def __init__(self): events.append(self)
        def record(self): pass
        def synchronize(self): waits.append("end event")
        def elapsed_time(self, other):
            assert len(events) == 2  # A per-small-op implementation would fail.
            assert len(calls) == 40
            return 120.
    result = measure_projection_replay(work, iterations=20, event_factory=Event,
                                       synchronize=lambda: waits.append("stream"))
    assert result["distinct_projections"] == 2
    assert result["coarse_gpu_span_s"] == .12
    assert result["estimated_same_groups_for_denoising_s"] == .06
    assert all(v["same_input"] and v["same_output"] for v in result["invariance"])
    assert waits == ["stream", "stream", "end event"]


def test_invalid_gpu_event_is_not_converted_to_zero_or_a_speedup():
    work, _ = workload()
    class Event:
        def record(self): pass
        def synchronize(self): pass
        def elapsed_time(self, other): raise RuntimeError("End event was not recorded after start event")
    with pytest.raises(RuntimeError, match="End event"):
        measure_projection_replay(work, event_factory=Event, synchronize=lambda: None)


def test_changed_prefix_rejects_invariance_before_timing():
    work, _ = workload(); work[(1, "k_proj")]["last_input"] += 1
    with pytest.raises(ValueError, match="not bitwise invariant"):
        measure_projection_replay(work, event_factory=lambda: pytest.fail("must not time invalid inputs"))
