from dataclasses import replace
import io
import json
import math

import pytest
import torch
from torch import nn

from looped_delta_ngram.train.qwen38.drift import (
    CaptureSite, CapturedBatch, DriftBound, DriftCohort, DriftLocation,
    DriftProtocol, LastTokenCollector, NATIVE_LOCATIONS, ReferenceBank,
    RepresentationSnapshot, assess_benefit, evaluate_drift, require_accepted,
)


CHECKPOINT, CONTRACT, PRECISION, CAPTURE = (c * 64 for c in "abcd")
EMPTY, TASK, CURRENT = (c * 64 for c in "ef1")


def protocol(bound=.4):
    cohorts = (
        DriftCohort("math", "big_math", ("m0", "m1"), "2" * 64, EMPTY),
        DriftCohort("code", "big_code", ("c0",), "3" * 64, EMPTY),
        DriftCohort("old", "small_task", ("o0",), "4" * 64, TASK, "task-1"),
    )
    locations = (DriftLocation("layer.0", 4), DriftLocation("lm_head_input", 2))
    bounds = tuple(DriftBound("later", c.name, l.name, bound) for c in cohorts for l in locations)
    return DriftProtocol(CHECKPOINT, CONTRACT, PRECISION, CAPTURE,
                         cohorts, bounds, locations, "explicit_fixture")


def snapshot(p, cohort, *, reference=False, values=None, state=CURRENT, dtype=torch.float64):
    c = next(c for c in p.cohorts if c.name == cohort)
    values = values or {l.name: torch.ones(len(c.probe_ids), l.width, dtype=dtype) for l in p.locations}
    return RepresentationSnapshot(p, cohort,
        c.reference_observation if reference else "later",
        c.reference_state_sha256 if reference else state,
        [CapturedBatch(p.sha256, c.probe_ids, values)])


def fixture(p):
    refs = ReferenceBank(p, {c.name: snapshot(p, c.name, reference=True) for c in p.cohorts})
    observations = {("later", c.name): snapshot(p, c.name) for c in p.cohorts}
    return refs, observations


class TinyRepresentations(nn.Module):
    def __init__(self, sequence_first=False):
        super().__init__()
        self.layer = nn.Identity()
        self.reduce = nn.Linear(4, 2, bias=False)
        self.head = nn.Linear(2, 3, bias=False)
        self.sequence_first = sequence_first
        with torch.no_grad():
            self.reduce.weight.copy_(torch.tensor([[1., 0., 1., 0.], [0., 1., 0., 1.]]))

    def forward(self, x):
        value = self.layer(x)
        value = value.flatten(start_dim=2)
        return self.head(self.reduce(value))


@pytest.mark.parametrize("sequence_first", [False, True])
def test_real_module_hooks_select_last_true_prompt_token_and_flatten_four_streams(sequence_first):
    p = protocol()
    model = TinyRepresentations(sequence_first).eval()
    layout = "sequence_first" if sequence_first else "batch_first"
    sites = {"layer.0": CaptureSite(model.layer, "output", layout),
             "lm_head_input": CaptureSite(model.head, "input", layout)}
    x = torch.arange(2 * 4 * 4, dtype=torch.float32).reshape(2, 4, 4, 1).requires_grad_()
    mask = torch.tensor([[True, True, False, False], [False, True, False, True]])
    model_x = x.transpose(0, 1) if sequence_first else x
    with LastTokenCollector(p, sites) as collector:
        output, captured = collector.run(["m0", "m1"], mask, lambda: model(model_x))
        assert not output.requires_grad
        values = captured.tensors()
        wanted = x.detach()[torch.arange(2), torch.tensor([1, 3])].flatten(1)
        torch.testing.assert_close(values["layer.0"], wanted)
        torch.testing.assert_close(values["lm_head_input"], model.reduce(wanted))
        assert values["layer.0"].device.type == "cpu" and not values["layer.0"].requires_grad
        values["layer.0"].zero_()
        assert captured.tensors()["layer.0"].sum() != 0
    assert not model.layer._forward_hooks and not model.head._forward_pre_hooks
    assert x.grad is None


def test_collector_failure_clears_pending_state_removes_hooks_and_detects_memory_write():
    p, model = protocol(), TinyRepresentations().eval()
    sites = {"layer.0": CaptureSite(model.layer, "output", "batch_first"),
             "lm_head_input": CaptureSite(model.head, "input", "batch_first")}
    x, mask = torch.ones(1, 2, 4), torch.ones(1, 2, dtype=torch.bool)
    state = [0]
    with LastTokenCollector(p, sites) as collector:
        with pytest.raises(RuntimeError, match="every registered"):
            collector.run(["c0"], mask, lambda: model.layer(x))
        def mutating_forward():
            state[0] += 1
            return model(x)
        with pytest.raises(RuntimeError, match="mutated"):
            collector.run(["c0"], mask, mutating_forward, memory_identity=lambda: str(state[0]))
        _, captured = collector.run(["c0"], mask, lambda: model(x))
        assert captured.probe_ids == ("c0",)
        with pytest.raises(RuntimeError, match="more than once"):
            collector.run(["c0"], mask, lambda: (model(x), model(x)))
        with pytest.raises(ValueError, match="registered probe"):
            collector.run(["invented"], mask, lambda: model(x))
        with pytest.raises(ValueError, match="at least one"):
            collector.run(["c0"], torch.zeros_like(mask), lambda: model(x))
        model.train()
        with pytest.raises(ValueError, match="eval-mode"):
            collector.run(["c0"], mask, lambda: model(x))
    assert not model.layer._forward_hooks
    with pytest.raises(RuntimeError, match="installed"):
        collector.run(["c0"], mask, lambda: model(x))


def test_snapshot_batches_preserve_probe_order_dtype_and_identity():
    p = protocol()
    batches = [CapturedBatch(p.sha256, [probe], {l.name: torch.ones(1, l.width) for l in p.locations})
               for probe in ("m0", "m1")]
    s = RepresentationSnapshot(p, "math", "later", CURRENT, batches)
    with pytest.raises(AttributeError, match="immutable"):
        s.observation = "another"
    with pytest.raises(ValueError, match="order"):
        RepresentationSnapshot(p, "math", "later", CURRENT, reversed(batches))
    bad = CapturedBatch(p.sha256, ["m1"], {l.name: torch.ones(1, l.width, dtype=torch.float64) for l in p.locations})
    with pytest.raises(ValueError, match="dtype"):
        RepresentationSnapshot(p, "math", "later", CURRENT, [batches[0], bad])
    payload = s.state_dict()
    payload["values"]["layer.0"].zero_()
    assert s.tensors()["layer.0"].sum() == 8
    with pytest.raises(ValueError, match="content"):
        RepresentationSnapshot.from_state_dict(payload, protocol=p)


def test_unrelated_thread_forward_does_not_contaminate_active_collection():
    from concurrent.futures import ThreadPoolExecutor
    p, model = protocol(), TinyRepresentations().eval()
    sites = {"layer.0": CaptureSite(model.layer, "output", "batch_first"),
             "lm_head_input": CaptureSite(model.head, "input", "batch_first")}
    x, mask = torch.ones(1, 2, 4), torch.ones(1, 2, dtype=torch.bool)
    with LastTokenCollector(p, sites) as collector, ThreadPoolExecutor(max_workers=1) as pool:
        def forward():
            pool.submit(lambda: model(5 * x)).result()
            return model(x)
        _, captured = collector.run(["c0"], mask, forward)
    torch.testing.assert_close(captured.tensors()["layer.0"], torch.ones(1, 4))


def test_pooled_relative_rms_is_not_mean_of_per_probe_ratios():
    p = protocol(.02)
    refs, observations = fixture(p)
    values = {l.name: torch.zeros(2, l.width, dtype=torch.float64) for l in p.locations}
    for value in values.values():
        value[:, 0] = torch.tensor([1., 100.])
    ref_math = snapshot(p, "math", reference=True, values=values)
    references = {c.name: snapshot(p, c.name, reference=True) for c in p.cohorts}
    references["math"] = ref_math
    refs = ReferenceBank(p, references)
    for value in values.values():
        value[0, 0] = 2.
    observations[("later", "math")] = snapshot(p, "math", values=values)
    report = evaluate_drift(p, refs, observations)
    assert report.accepted
    for m in report.measurements[:2]:
        assert m.relative_rms == pytest.approx(1 / math.sqrt(10001))
        assert m.relative_rms != pytest.approx(.5)


def test_cohorts_and_old_task_references_are_not_pooled_or_rolled_forward():
    p = protocol(.4)
    references = {c.name: snapshot(p, c.name, reference=True) for c in p.cohorts}
    references["old"] = snapshot(p, "old", reference=True,
        values={l.name: torch.full((1, l.width), 3., dtype=torch.float64) for l in p.locations})
    refs = ReferenceBank(p, references)
    observations = {("later", c.name): snapshot(p, c.name) for c in p.cohorts}
    observations[("later", "old")] = snapshot(p, "old",
        values={l.name: torch.full((1, l.width), 4., dtype=torch.float64) for l in p.locations})
    observations[("later", "code")] = snapshot(p, "code",
        values={l.name: torch.full((1, l.width), 2., dtype=torch.float64) for l in p.locations})
    report = evaluate_drift(p, refs, observations)
    assert not report.accepted
    assert [m.relative_rms for m in report.measurements if m.cohort == "math"] == [0., 0.]
    assert [m.relative_rms for m in report.measurements if m.cohort == "code"] == [1., 1.]
    assert [m.relative_rms for m in report.measurements if m.cohort == "old"] == pytest.approx([1/3, 1/3])
    references["old"] = snapshot(p, "old", state=TASK)
    with pytest.raises(ValueError, match="post-write"):
        ReferenceBank(p, references)


@pytest.mark.parametrize("failure", ["missing", "nan", "zero_reference", "mixed_states", "dtype", "wrong_point", "extra"])
def test_missing_invalid_or_misaligned_measurements_fail_closed(failure):
    p = protocol(1.)
    refs, observations = fixture(p)
    if failure == "missing":
        del observations[("later", "code")]
    elif failure == "nan":
        values = observations[("later", "code")].tensors()
        values["layer.0"][0, 0] = float("nan")
        observations[("later", "code")] = snapshot(p, "code", values=values)
    elif failure == "zero_reference":
        all_refs = {c.name: snapshot(p, c.name, reference=True) for c in p.cohorts}
        all_refs["code"] = snapshot(p, "code", reference=True,
            values={l.name: torch.zeros(1, l.width, dtype=torch.float64) for l in p.locations})
        refs = ReferenceBank(p, all_refs)
    elif failure == "mixed_states":
        observations[("later", "code")] = snapshot(p, "code", state="9" * 64)
    elif failure == "dtype":
        observations[("later", "code")] = snapshot(p, "code", dtype=torch.float32)
    elif failure == "wrong_point":
        observations[("later", "code")] = snapshot(p, "code", reference=True)
    else:
        observations[("unregistered", "code")] = snapshot(p, "code")
    report = evaluate_drift(p, refs, observations)
    assert not report.accepted
    json.dumps(report.state_dict(), allow_nan=False)
    with pytest.raises(ValueError, match="fails"):
        require_accepted(p, report, checkpoint_sha256=CHECKPOINT)


def test_hard_bounds_precede_benefit_callback_and_reject_changed_coverage():
    p = protocol(0.)
    refs, observations = fixture(p)
    report = evaluate_drift(p, refs, observations)
    assert report.accepted
    called = []
    assert assess_benefit(p, report, checkpoint_sha256=CHECKPOINT,
                          measure=lambda: called.append("benefit") or .9) == .9
    assert called == ["benefit"]
    truncated = replace(report, measurements=report.measurements[:-1])
    assert not truncated.accepted
    with pytest.raises(ValueError, match="complete"):
        assess_benefit(p, truncated, checkpoint_sha256=CHECKPOINT, measure=lambda: called.append("bad"))
    with pytest.raises(ValueError, match="different"):
        require_accepted(p, report, checkpoint_sha256="9" * 64)
    assert called == ["benefit"]


def test_preregistered_manifest_cannot_be_loosened_and_reference_restore_is_exact(tmp_path):
    p = protocol()
    path = tmp_path / "protocol.json"
    assert p.publish(path) == p.publish(path) == p.sha256
    state = json.loads(path.read_text())
    restored = DriftProtocol.from_state_dict(state, expected_sha256=p.sha256)
    assert restored == p
    state["bounds"][0]["upper_bound"] = 999.
    with pytest.raises(ValueError, match="identity changed"):
        DriftProtocol.from_state_dict(state, expected_sha256=p.sha256)
    with pytest.raises(ValueError, match="cannot be replaced"):
        protocol(.5).publish(path)
    refs, observations = fixture(p)
    stream = io.BytesIO()
    torch.save(refs.state_dict(), stream)
    stream.seek(0)
    copied = ReferenceBank.from_state_dict(torch.load(stream, weights_only=True), protocol=p)
    assert evaluate_drift(p, copied, observations) == evaluate_drift(p, refs, observations)


def test_native_manifest_enforces_48_stream_concatenations_head_and_probe_counts():
    cohorts = (
        DriftCohort("math", "big_math", tuple(f"m{i}" for i in range(128)), "2" * 64, EMPTY),
        DriftCohort("code", "big_code", tuple(f"c{i}" for i in range(64)), "3" * 64, EMPTY),
    )
    bounds = tuple(DriftBound("after_write", c.name, l.name, .1) for c in cohorts for l in NATIVE_LOCATIONS)
    p = DriftProtocol(CHECKPOINT, CONTRACT, PRECISION, CAPTURE, cohorts, bounds)
    assert len(p.locations) == 49 and p.locations[-1].width == 2560
    assert all(l.width == 10240 for l in p.locations[:-1])
    with pytest.raises(ValueError, match="48"):
        replace(p, locations=NATIVE_LOCATIONS[:-1])
    with pytest.raises(ValueError, match="math-128"):
        replace(p, cohorts=(replace(cohorts[0], probe_ids=("m0",)), cohorts[1]))
    with pytest.raises(ValueError, match="every required location"):
        replace(p, bounds=p.bounds[:-1])
    sites = {l.name: CaptureSite(nn.Identity(), "input" if l.name == "lm_head_input" else "output",
                                "sequence_first") for l in p.locations}
    LastTokenCollector(p, sites)
    sites["lm_head_input"] = replace(sites["lm_head_input"], kind="output")
    with pytest.raises(ValueError, match="LM-head input"):
        LastTokenCollector(p, sites)
    sites["lm_head_input"] = replace(sites["lm_head_input"], kind="input")
    sites["layer.1"] = sites["layer.0"]
    with pytest.raises(ValueError, match="distinct"):
        LastTokenCollector(p, sites)


@pytest.mark.parametrize("value", [-1, True, float("inf"), float("nan"), None])
def test_numeric_upper_bounds_must_be_explicit_and_finite(value):
    with pytest.raises((ValueError, TypeError)):
        protocol(value)


def test_large_finite_representations_do_not_overflow_squared_norms():
    p = protocol(2.)
    all_refs = {c.name: snapshot(p, c.name, reference=True,
        values={l.name: torch.full((len(c.probe_ids), l.width), 1.e308, dtype=torch.float64) for l in p.locations})
        for c in p.cohorts}
    observations = {("later", c.name): snapshot(p, c.name,
        values={l.name: torch.full((len(c.probe_ids), l.width), -1.e308, dtype=torch.float64) for l in p.locations})
        for c in p.cohorts}
    report = evaluate_drift(p, ReferenceBank(p, all_refs), observations)
    assert report.accepted
    assert all(m.relative_rms == 2. for m in report.measurements)
