"""CPU checks of distribution arithmetic and strict token-prefix alignment."""
import json
import math
import re
from types import SimpleNamespace

import pytest
import torch

from looped_delta_ngram.diagnostics.distribution_gap import (
    COLORS, aggregate, build_color_probe, color_metrics, compare_runs,
    full_vocab_metrics, generated_color_positions, memory_snapshot,
    normalized_logs, parity_passes, select_samples, validate_checkpoint_config,
)


class WordTokenizer:
    def __init__(self):
        words = ["The", "color", "is", "red", "blue", "green", "yellow", ".", "Again"]
        self.vocab = {word: index for index, word in enumerate(words)}
        self.reverse = {index: word for word, index in self.vocab.items()}

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        matches = list(re.finditer(r"\w+|[^\w\s]", text))
        return {"input_ids": [self.vocab[match[0]] for match in matches],
                "offset_mapping": [match.span() for match in matches]}

    def decode(self, ids, skip_special_tokens=False):
        return " ".join(self.reverse[index] for index in ids)


def test_full_vocab_kl_direction_and_jsd_against_scalar_reference():
    p, q = [0.6, 0.3, 0.1], [0.2, 0.3, 0.5]
    result = full_vocab_metrics(torch.tensor(p, dtype=torch.float64).log(),
                                torch.tensor(q, dtype=torch.float64).log())
    forward = sum(b * math.log(b / a) for a, b in zip(p, q))
    reverse = sum(a * math.log(a / b) for a, b in zip(p, q))
    jsd = 0.5 * sum(a * math.log(a / ((a + b) / 2)) +
                    b * math.log(b / ((a + b) / 2)) for a, b in zip(p, q))
    assert result["forward_kl_q_teacher_p_student"] == pytest.approx(forward, abs=1e-7)
    assert result["reverse_kl_p_student_q_teacher"] == pytest.approx(reverse, abs=1e-7)
    assert result["jsd"] == pytest.approx(jsd, abs=1e-7)
    assert result["forward_kl_q_teacher_p_student"] != result["reverse_kl_p_student_q_teacher"]
    assert result["student_top1_id"] == 0 and result["teacher_top1_id"] == 2


def test_identity_shift_invariance_float32_and_no_gradient():
    p = torch.tensor([0.1, 3.0, -2.0], dtype=torch.float64, requires_grad=True)
    lp, lq = normalized_logs(p, p + 10)
    assert lp.dtype == lq.dtype == torch.float32
    assert not lp.requires_grad and not lq.requires_grad
    metrics = full_vocab_metrics(p, p + 10)
    assert metrics["forward_kl_q_teacher_p_student"] < 1e-6
    assert metrics["reverse_kl_p_student_q_teacher"] < 1e-6
    assert metrics["jsd"] < 1e-6
    assert p.grad is None


def test_full_vocab_mass_is_not_top64_renormalized():
    p = torch.zeros(100)
    q = torch.linspace(-2, 2, 100)
    result = full_vocab_metrics(p, q)
    q_probs = q.softmax(0)
    assert result["teacher_top64_count"] == 64
    assert result["teacher_top64_mass"] == pytest.approx(float(q_probs[-64:].sum()), abs=3e-7)
    assert result["student_mass_on_teacher_top64"] == pytest.approx(0.64, abs=1e-7)
    expected = float((q_probs * (q.log_softmax(0) - p.log_softmax(0))).sum())
    assert result["forward_kl_q_teacher_p_student"] == pytest.approx(expected, abs=1e-7)


@pytest.mark.parametrize("p,q", [
    (torch.empty(0), torch.empty(0)),
    (torch.zeros(3), torch.zeros(4)),
    (torch.zeros(1, 3), torch.zeros(1, 3)),
    (torch.tensor([float("nan"), 0.0]), torch.zeros(2)),
    (torch.zeros(2), torch.tensor([float("inf"), 0.0])),
])
def test_invalid_distributions_fail_loudly(p, q):
    with pytest.raises(ValueError):
        full_vocab_metrics(p, q)


def test_four_color_alternatives_share_single_token_prefix():
    tokenizer = WordTokenizer()
    probe = build_color_probe(tokenizer, "The color is blue.", "blue")
    assert probe["position"] == 3
    assert probe["prefix_ids"] == [0, 1, 2]
    assert probe["token_ids"] == dict(zip(COLORS, [3, 4, 5, 6]))
    logits = torch.tensor([0., 0., 0., 1., 2., 3., 4., 0., 0.])
    result = color_metrics(logits, logits + 2, probe, [0, 1, 2])
    assert result["student_correct_color_probability"] == pytest.approx(float(logits.softmax(0)[4]))
    conditional = torch.arange(1., 5.).softmax(0)
    for index, color in enumerate(COLORS):
        assert result["teacher_four_color_conditional"][color] == pytest.approx(float(conditional[index]))
    assert result["student_conditional_top1_color"] == "yellow"
    assert not result["teacher_top1_is_gold_color_token"]


def test_wrong_actual_response_prefix_cannot_receive_gold_color_probability():
    tokenizer = WordTokenizer()
    probe = build_color_probe(tokenizer, "The color is blue.", "blue")
    with pytest.raises(ValueError, match="different response prefix"):
        color_metrics(torch.zeros(9), torch.zeros(9), probe, [0, 1, 8])


def test_multi_token_color_fails():
    class SplitColor(WordTokenizer):
        def __call__(self, text, **kwargs):
            result = super().__call__(text, **kwargs)
            if "red" in text:
                index = result["input_ids"].index(3)
                start, stop = result["offset_mapping"][index]
                result["input_ids"][index:index + 1] = [3, 3]
                result["offset_mapping"][index:index + 1] = [(start, start + 1), (start + 1, stop)]
            return result
    with pytest.raises(ValueError, match="not exactly one token"):
        build_color_probe(SplitColor(), "The color is blue.", "blue")


def test_alternative_prefix_drift_fails():
    class PrefixDrift(WordTokenizer):
        def __call__(self, text, **kwargs):
            result = super().__call__(text, **kwargs)
            if "yellow" in text:
                result["input_ids"][0] = 8
            return result
    with pytest.raises(ValueError, match="same token prefix"):
        build_color_probe(PrefixDrift(), "The color is blue.", "blue")


def test_repeated_gold_color_annotation_fails():
    with pytest.raises(ValueError, match="exactly one"):
        build_color_probe(WordTokenizer(), "blue blue", "blue")


def test_free_colors_require_actual_token_roundtrip():
    tokenizer = WordTokenizer()
    assert generated_color_positions(tokenizer, [0, 1, 2, 4, 7]) == ({3: "blue"}, None)
    class NonRoundtrip(WordTokenizer):
        def decode(self, ids, **kwargs):
            return "red"
    result, warning = generated_color_positions(NonRoundtrip(), [4])
    assert result == {} and warning == "generated_text_does_not_roundtrip_to_actual_token_ids"


def test_sample_selection_covers_distinct_worlds_before_permutations():
    samples = [{"id": "a", "world": [["Ann", "red"]]},
               {"id": "b", "world": [["Ann", "red"]]},
               {"id": "c", "world": [["Ann", "blue"]]}]
    assert [s["id"] for s in select_samples(samples, 2)] == ["a", "c"]


def test_checkpoint_behavior_must_match_even_if_weights_have_same_shape():
    config = {"input_mode": "recompose", "score_mode": "cosine", "temperature": 0.2,
              "gate_policy": "question_only"}
    assert validate_checkpoint_config({"args": dict(config)}, config) == config
    changed = {**config, "input_mode": "hidden_feedback"}
    with pytest.raises(ValueError, match="Checkpoint/source behavior mismatch"):
        validate_checkpoint_config({"args": changed}, config)


def test_strict_state_parity_includes_betas_and_zero_row_case():
    state = SimpleNamespace(owner="test", delta={}, counts={}, commits={"D1": 0},
                            events={"D1": 0}, beta_values={"D1": [torch.tensor(0.5)]})
    first = {"memory": memory_snapshot(state), "reply_ids": [[3]], "completion": [True], "loss": 1.0}
    assert parity_passes(compare_runs(first, first))
    state.beta_values["D1"][0] = torch.tensor(0.6)
    changed = {**first, "memory": memory_snapshot(state)}
    comparison = compare_runs(first, changed)
    assert comparison["memory_values_bit_exact"]
    assert not comparison["memory_metadata_equal"]
    assert not parity_passes(comparison)


def test_color_other_aggregates_keep_counts_separate():
    metrics = full_vocab_metrics(torch.zeros(4), torch.tensor([0., 1., 2., 3.]))
    rows = [{**metrics, "token_group": group, "color_metrics": None} for group in ("color", "other", "other")]
    result = aggregate(rows)
    assert result["all"]["n"] == 3
    assert result["color"]["n"] == 1 and result["other"]["n"] == 2
    assert result["aligned_color_probe"]["n"] == 0


@pytest.mark.parametrize('historical', [False, True])
def test_main_uses_verified_checkpoint_metadata_and_saved_asset_paths(tmp_path, monkeypatch, historical):
    from looped_delta_ngram.diagnostics import distribution_gap as diagnostic
    root = tmp_path / 'experiment'
    run = tmp_path / 'relocated_run'
    run.mkdir()
    checkpoint_path = run / 'final_addons.pt'
    checkpoint_path.write_bytes(b'mocked-checkpoint')
    settings = {'model': 'assets/custom-backbone', 'writer_bundle': 'assets/custom-writer',
                'device': 'cpu', 'input_mode': 'recompose', 'seed': 17,
                'score_mode': 'cosine', 'temperature': 0.2, 'gate_policy': 'question_only',
                'retrieval_space': 'registered'}
    # New runs have no source_sha256/legacy source_snapshot; compatibility
    # defaults, when needed, come from the central loader's verified receipt.
    (run / 'config.json').write_text(json.dumps({'input_mode': 'recompose'}), encoding='utf-8')
    (run / 'data.json').write_text(json.dumps({'train': [{'id': 'test'}]}), encoding='utf-8')
    receipt = {'effective_args': settings, 'source_origin': 'mock_verified_package'}
    if historical:
        receipt.update(source_origin='historical_run_source_snapshot',
                       historical_source_sha256={'runner.py': 'verified-legacy-hash'})
    payload = {'args': {'input_mode': 'recompose'}, 'step': 17, 'addons': {}}
    monkeypatch.setattr(diagnostic, 'load_checkpoint', lambda path, purpose: (payload, receipt))
    monkeypatch.setattr(diagnostic, 'load_addons_strict', lambda pilot, addons: None)
    monkeypatch.setattr(diagnostic, 'configure_diagnostic_runtime', lambda: {'mock': True})
    monkeypatch.setattr(diagnostic, 'package_source_hashes', lambda: {'model/pilot.py': 'current-package'})
    calls = []

    class Probe:
        def __init__(self, *args, **kwargs):
            calls.append((args, kwargs))

        def eval(self):
            return self

        def requires_grad_(self, value):
            return self

    monkeypatch.setattr(diagnostic, 'make_probe_pilot', lambda api: Probe)
    state = SimpleNamespace(owner='test', delta={}, counts={}, commits={}, events={}, beta_values={})
    episode = {'loss': 0.0, 'reply_ids': [], 'completion': [], 'memory': memory_snapshot(state),
               'predictions': [], 'records': [], 'contexts': []}
    monkeypatch.setattr(diagnostic, 'execute_episode', lambda *args: episode)
    out = root / 'results' / 'distribution'
    diagnostic.main(['--root', str(root), '--run', str(run), '--out', str(out)])
    args, kwargs = calls[0]
    assert args == (str(root / settings['model']), 'cpu', 'recompose', 17)
    assert kwargs == {'writer_bundle': str(root / settings['writer_bundle']),
                      'score_mode': 'cosine', 'temperature': 0.2,
                      'gate_policy': 'question_only', 'diagnostics': True,
                      'retrieval_space': 'registered'}
    summary = json.loads((out / 'summary.json').read_text(encoding='utf-8'))
    assert summary['status'] == 'complete'
    assert summary['checkpoint_compatibility'] == receipt
    assert summary['package_source_sha256'] == {'model/pilot.py': 'current-package'}
    assert summary['source_sha256'] == receipt.get('historical_source_sha256', {})
    assert summary['source_snapshot'] == (str(run / 'source_snapshot') if historical else None)
