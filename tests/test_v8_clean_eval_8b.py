"""Exercise clean-checkpoint validation with the real runner and a small CPU Qwen."""
import json
from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import eval_v8_clean as evaluation
import train_v8_clean as trainer
import v7_curriculum_inputs as inputs
import v8_clean_runtime as runtime
from test_v6_runtime import question
from test_v7_raw_lm import episode
from test_v8_clean_runtime_8b import clean
from v8_clean_raw_lm import raw_evaluate_episode, raw_train_update


@pytest.fixture(scope="module", autouse=True)
def cpu_threads():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


def validation_fixture():
    q = {**question(), "fact_identity": "fixture red key"}
    world = {"id": "val-world", "group_id": "one", "family": "babi_qa1", "difficulty": 1, "variant": "base",
             "split": "val", "blocks": ["A red key."], "questions": [q], "metadata": {"evaluation_role": "checkpoint_selection"}}
    item = {key: world[key] for key in ("group_id", "family", "difficulty", "variant")}
    item.update(id="occ1", world_id=world["id"], question_id=q["id"], stratum="babi_qa1/memory",
                world_sha256=inputs.canonical(world), question_sha256=inputs.canonical(q))
    plan = {"schema": inputs.VALIDATION_SCHEMA, "split": "val", "seed": 17, "data_revision": inputs.DATA_REVISION,
            "selection_uses_model_outputs": False, "items": [item], "strata": [item["stratum"]],
            "dataset_sha256": "a" * 64, "counts": {"occurrences": 1, "by_kind": {"memory": 1}}}
    plan["plan_sha256"] = inputs.canonical(plan)
    return [world], plan


@pytest.mark.parametrize("arm", ["R", "X"])
def test_actual_checkpoint_restores_writer_and_runs_free_generation_and_qa_loss(tmp_path, monkeypatch, arm):
    config = {"architecture": trainer.SCHEMA, "arm": arm, "readout_arm": arm, "seed": 17}
    def build(config):
        return clean(config["arm"]), {"test_backbone": "two-layer Qwen"}
    monkeypatch.setattr(runtime, "build_runner", build)
    torch.manual_seed(17)
    original, pooling = build(config)
    training = evaluation.training
    worlds, plan = validation_fixture()
    config_path = tmp_path / "config.json"
    training.dump(config_path, config)
    contract = {"schema": trainer.SCHEMA, "readout_arm": arm, "config_sha256": training.file_sha(config_path),
                "sources": trainer.source_fingerprints(), "pooling": pooling, "v8_clean": runtime.protocol_contract(),
                "input_files": {}, "writer_initialization": original.memory.initialization_receipt,
                "validation": {"plan_sha256": plan["plan_sha256"]}, "dataset_sha256": plan["dataset_sha256"],
                "frozen_input_files": {}, "joint_inputs": {},
                "initial_writer_sha256": training.tensor_hash(original.writer.state_dict().items())}
    training.dump(tmp_path / "method_contract.json", contract)
    checkpoint = tmp_path / "step_001024.pt"
    try:
        with torch.no_grad():
            original.writer.next_token_projection.weight.fill_(.125)
        trainer.save_checkpoint(checkpoint, original, torch.optim.AdamW(original.writer.parameters()),
                                contract=contract, cursor=1024, ledger={"attempted_updates": 1024})
    finally:
        original.close()
    runner, _, _, receipt = evaluation.load_checkpoint(tmp_path, checkpoint, device="cpu")
    try:
        assert receipt["writer_sha256"] != contract["initial_writer_sha256"]
        assert receipt["checkpoint_sha256"] == training.file_sha(checkpoint)
        assert torch.all(runner.writer.next_token_projection.weight == .125)
        result = evaluation.evaluate_plan(runner, worlds, plan, tmp_path / "val", arm=arm,
                                          dataset_sha256=plan["dataset_sha256"], max_new_tokens=64)
        outputs = (tmp_path / "val" / "outputs.jsonl").read_text("utf-8").splitlines()
        assert result["full_plan"] and result["writer_sha256"] == receipt["writer_sha256"] and len(outputs) == 1
        generation = json.loads(outputs[0])["generation"]
        assert generation["provided_action_prefix"] == "" and generation["vocabulary_mask"] is False
        assert generation["memory_readonly"] is True and generation["first_generated_token_id"] is not None
        assert result["macro_selection_accuracy"] == result["lenient_macro"]
        qa = evaluation.evaluate_qa_loss(runner, worlds, plan, dataset_sha256=plan["dataset_sha256"])
        assert qa["target_tokens"] == len(runner.target_encoding(worlds[0]["questions"][0])["target_ids"])
        assert qa["full_ce_nats_per_token"] > 0 and not qa["selects_checkpoint"]
    finally:
        runner.close()
    if arm == "X":
        # Only the registered dataset loader and the 8B model loader are replaced.
        # CLI validation, checkpoint reconstruction, generation and evidence are real.
        monkeypatch.setattr(trainer, "load_inputs", lambda args: (
            worlds, {"dataset_sha256": plan["dataset_sha256"]}, {}, plan, {}, {"source_files": {}, "joint_inputs": {}}))
        directory = tmp_path / "standalone"
        evaluation.main(["--run", str(tmp_path), "--checkpoint", str(checkpoint), "--device", "cpu",
                         "--out", str(directory), "--kind", "generation"])
        assert json.loads((directory / "checkpoint.json").read_text("utf-8")) == receipt
        summary = json.loads((directory / "summary.json").read_text("utf-8"))
        assert summary["runtime"] == receipt and summary["plan_sha256"] == plan["plan_sha256"]
    corrupt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    corrupt["writer"]["next_token_projection.weight"][0, 0] = 0.
    torch.save(corrupt, checkpoint)
    with pytest.raises(ValueError, match="digest"):
        evaluation.load_checkpoint(tmp_path, checkpoint, device="cpu")


def test_selection_uses_lenient_macro_even_when_strict_generation_fails():
    worlds, plan = validation_fixture()
    row = {**plan["items"][0], "readout_arm": "R", "reference": worlds[0]["questions"][0],
           "generation": {"text": "red", "completed": True}}
    result = evaluation._selection_metrics([row], arm="R", plan=plan, full_plan=True)
    assert result["selection_metric"] == "lenient_macro"
    assert result["macro_selection_accuracy"] == result["lenient_macro"] == 1.
    assert result["macro_strict_accuracy"] == result["strict_macro"] == 0.


def test_raw_512_writes_before_continuation_and_keeps_the_validation_writer_fixed(tmp_path):
    runner = clean("X")
    try:
        ids = (runner.pilot.ids("A red key.") * 100)[:517]
        item = episode(ids, split="val")
        expected = raw_evaluate_episode(runner, item)
        assert expected["target_tokens"] == 5 and expected["source_write_calls"] == 4
        assert expected["source_written_tokens"] == 512 and expected["raw_blocks"][1]["state_write_calls_before_score"] == 4
        before = evaluation.training.tensor_hash(runner.writer.state_dict().items())
        result = evaluation.evaluate_raw_validation(runner, [item], tmp_path / "raw", step=1,
            joint={"raw_manifest_sha256": "r", "joint_schedule_sha256": "s"})
        assert result["raw_loss_sum"] == expected["raw_loss_sum"] and not result["selects_checkpoint"]
        assert evaluation.training.tensor_hash(runner.writer.state_dict().items()) == before
        parameters = [p for p in runner.writer.parameters() if p.requires_grad]
        update = raw_train_update(runner, torch.optim.SGD(parameters, lr=.01),
                                  {**item, "split": "train"}, checkpoint_reader=True)
        assert update["full_ce_nats_per_token"] == expected["full_ce_nats_per_token"]
        assert update["target_tokens"] == 5 and update["writer_gradient_norm_before_clip"] > 0
        assert update["optimizer_step_applied"] and "gate" not in update
    finally:
        runner.close()
