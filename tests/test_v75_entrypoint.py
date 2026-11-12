"""The public 8B entry must not silently select V7 or a QA-only recipe."""
import hashlib
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import train_v75 as entry


def arguments(tmp_path, *, binding=None):
    path = tmp_path / "inputs.json"
    path.write_text(json.dumps(binding or {
        "schema": "v75_frozen_slim_inputs_v1", "settings": {"long_fraction": 0.}
    }), encoding="utf-8")
    return ["--dataset", "dataset.jsonl", "--curriculum", "curriculum.json",
            "--schedule", "schedule.json", "--validation-plan", "validation.json",
            "--out", str(tmp_path / "run"), "--arm", "R", "--protocol", "protocol.md",
            "--inputs-manifest", str(path), "--inputs-manifest-sha256",
            hashlib.sha256(path.read_bytes()).hexdigest(),
            "--joint-inputs-manifest", "joint.json", "--joint-inputs-manifest-sha256", "1" * 64]


@pytest.fixture
def delegated(monkeypatch):
    calls = []
    monkeypatch.setattr(entry.training, "main", lambda argv: calls.append(argv))
    return calls


@pytest.mark.parametrize("prepare", [False, True])
def test_entry_delegates_explicit_v75_recipe_and_keeps_operational_arguments(tmp_path, delegated, prepare):
    argv = arguments(tmp_path) + ["--stop-after-updates", "5", "--device", "cpu"]
    if prepare:
        argv.append("--prepare-only")
    entry.main(argv)
    assert len(delegated) == 1
    parsed = entry.training.parser_for_training().parse_args(delegated[0])
    assert parsed.write_mode == "fixed_bias_corrected_ema"
    assert parsed.fixed_ema_alpha == .99
    assert parsed.next_token_feature == "first_input_then_output"
    assert parsed.stop_after_updates == 5 and parsed.device == "cpu"
    assert parsed.prepare_only is prepare
    assert delegated[0][:len(argv)] == argv


@pytest.mark.parametrize("override", [
    ["--write-mode", "learned_simplex"], ["--next-token-feature", "none"],
    ["--fixed-ema-alpha", ".95"], ["--seed", "18"],
])
def test_entry_rejects_other_training_methods_before_delegating(tmp_path, delegated, override):
    with pytest.raises(SystemExit):
        entry.main(arguments(tmp_path) + override)
    assert delegated == []


def test_entry_rejects_qa_only_invocation(tmp_path, delegated):
    with pytest.raises(SystemExit):
        entry.main(arguments(tmp_path)[:-4])
    assert delegated == []


@pytest.mark.parametrize("binding", [
    {"schema": "v7_frozen_curriculum_inputs_v2", "settings": {"long_fraction": 0.}},
    {"schema": "v75_frozen_slim_inputs_v1", "settings": {"long_fraction": .02}},
    {"schema": "v75_frozen_slim_inputs_v1"},
])
def test_entry_rejects_inputs_outside_published_slim_recipe(tmp_path, delegated, binding):
    with pytest.raises(SystemExit):
        entry.main(arguments(tmp_path, binding=binding))
    assert delegated == []


def test_entry_does_not_bypass_manifest_hash_check(tmp_path, delegated):
    argv = arguments(tmp_path)
    argv[argv.index("--inputs-manifest-sha256") + 1] = "0" * 64
    with pytest.raises(SystemExit):
        entry.main(argv)
    assert delegated == []
