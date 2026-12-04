import json

import torch
import pytest
from bucket_delta.audit import tiny_runner
from bucket_delta.binding_probe import BindingProbe, binding_contrasts
from test_key_diagnostics import fixture
from test_cli import local_run, prepare, dump


@pytest.mark.parametrize("arm", ["R", "X"])
def test_binding_actual_tiny_forward_cells_controls_and_after_update(arm):
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        runner = tiny_runner()
        runner.readout_arm = arm
        _, sample = fixture()
        sample.update(split="train", world_id="mini")
        sample["metadata"]["source_events"][1]["year"] = 2020
        sample["source_blocks"][1] = sample["source_blocks"][1].replace("2021", "2020")
        sample["question"]["question"] = "What was Ada's home address in 2020?"
        with pytest.raises(ValueError, match="training facts"):
            BindingProbe(runner, dict(sample, split="val"))
        probe = BindingProbe(runner, sample)
        # Use an exact zero physical read as a calibrating null control.
        with torch.no_grad():
            runner.memory.reader.up.weight.zero_()
            runner.memory.reader.up.bias.zero_()
        initial_stats = runner.write_metrics()
        initial = probe.measure(runner, 0, factorial=True)
        assert len(initial["cells"]) == 12
        assert all(c["net_A_minus_B"] == 0 for c in initial["cells"])
        assert len([c for c in initial["cells"] if c["correct"] == "unknown"]) == 4
        assert all(
            c["full"]["unknown_minus_best_address"] == c["baseline_only"]["unknown_minus_best_address"]
            for c in initial["cells"]
        )
        assert initial["contrasts"]["net_binding_gain"] == 0 and runner.write_metrics() == initial_stats
        assert initial["contrasts"]["first_divergent_consistent_flips_out_of_four"] == 0
        # A real gradient step through a memory QA task activates the previously zero value path.
        optimizer = torch.optim.SGD(runner.memory.parameters(), lr=0.1)
        runner.qa_loss(sample).loss.backward()
        optimizer.step()
        after = probe.measure(runner, 1, factorial=False)
        assert any(r["write_value_diff_norm"] > 0 for r in after["awakening"]["conflict_rows"])
        assert any(max(r["bd_ratio"]) > 0 for r in after["awakening"]["anchor_reads"])
        assert all(c["write_value_diff_norm"] == 0 for c in initial["awakening"]["conflict_rows"])
    finally:
        torch.set_num_threads(before)


def test_net_binding_gain_cancels_address_frequencies_entity_and_write_order_preferences():
    cells = []
    for s in (0, 1):
        for r in (0, 1):
            for i in range(3):
                direction = 1 if i ^ s == 0 else -1
                effect = 9 + 2 * r + 3 * i + (0 if i == 2 else 0.25 * direction)
                cells.append(
                    dict(
                        binding_swapped=bool(s),
                        write_order_reversed=bool(r),
                        entity_index=i,
                        net_A_minus_B=effect,
                        net_first_divergent_A_minus_B=2 * direction if i != 2 else 0,
                    )
                )
    contrast = binding_contrasts(cells)
    assert contrast["net_binding_gain"] == pytest.approx(0.25)
    assert contrast["consistent_flips_out_of_four"] == 0
    assert contrast["first_divergent_net_binding_gain"] == 2
    assert contrast["first_divergent_consistent_flips_out_of_four"] == 4
    assert all(
        c["net_A_minus_B_normal_minus_swapped_half"] == 0
        for c in contrast["by_entity_order"]
        if c["entity_index"] == 2
    )


def test_training_checkpoint_cli_roundtrip(local_run):
    from bucket_delta.binding_probe import main as probe_main
    from bucket_delta.cli import main as train_main
    from bucket_delta.training import file_hash

    # All entities and candidate values use distinct tokens in the offline HF model.
    _, record = fixture()
    record.update(split="train", kind="qa")
    blocks = ["source had home address a in 2020.", "where had home address b in 2020."]
    record["source_blocks"] = blocks
    for event, entity, value in zip(record["metadata"]["source_events"], ["source", "where"], ["a", "b"]):
        event.update(entity=entity, home=value, year=2020)
    record["question"].update(
        question="where is source?",
        answer="a",
        recall=blocks[:1],
        query=dict(entity="source", relation="home", time=2020),
    )
    dump(local_run["train"], record)
    prepare(local_run)
    base = local_run["root"]
    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        train_main(["train", "--prepared", str(local_run["prepared"]), "--output", str(base / "run")])
        checkpoint = base / "run" / "step-000001.pt"
        report = base / "binding.json"
        probe_main(
            [
                "--prepared",
                str(local_run["prepared"]),
                "--checkpoint",
                str(checkpoint),
                "--output",
                str(report),
            ]
        )
    finally:
        torch.set_num_threads(old_threads)
    result = json.loads(report.read_text(encoding="utf-8"))
    assert result["step"] == 1 and len(result["cells"]) == 12
    assert result["checkpoint_sha256"] == file_hash(checkpoint)
    assert (
        result["checkpoint_content_sha256"] == torch.load(checkpoint, weights_only=True)["content_sha256"]
    )
