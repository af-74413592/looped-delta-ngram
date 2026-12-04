from types import SimpleNamespace
import copy
import json
import math

import pytest
import torch

from looped_delta_ngram.qwen8b.bucket_delta.evaluation import evaluate_records, score_answer, _align_probe
from looped_delta_ngram.common.text import target_text, encode_target


class CharacterTokenizer:
    eos_token_id = 2
    def decode(self, ids, **kwargs):
        return ''.join(chr(i) for i in ids)
    def encode(self, text, **kwargs):
        return [ord(c) for c in text]
    def __call__(self, text, **kwargs):
        return {"input_ids": self.encode(text), "offset_mapping": [(i, i + 1) for i in range(len(text))]}
    def apply_chat_template(self, messages, **kwargs):
        return messages[0]["content"] + "\nassistant:\n"


class FakeBackbone:
    tokenizer = CharacterTokenizer()
    def logits(self, hidden):
        assert not torch.is_grad_enabled()
        result = torch.zeros(len(hidden), 256)
        result[:, ord("P")] = hidden[:, 1] * (1 + hidden[:, 0] / 100)
        return result


class FakeRunner:
    def __init__(self):
        self.backbone = FakeBackbone()
        self.memory = SimpleNamespace(empty=lambda: False)
        self.lm_head_chunk_tokens = 7
        self.writes, self.forwards, self.generations = 0, [], 0
    def write_sources(self, blocks):
        assert not torch.is_grad_enabled()
        self.writes += 1
        return True
    def _forward(self, state, ids):
        assert not torch.is_grad_enabled()
        self.forwards.append((state, tuple(ids)))
        hidden = torch.stack((torch.arange(len(ids)).float(), torch.full((len(ids),), float(state))), -1)
        read = SimpleNamespace(hits=torch.full((len(ids),), state, dtype=torch.bool),
                               diagnostics={"query_norms": torch.tensor([[.3, .4]]).expand(len(ids), 2),
                                            "precap_ratio": torch.full((len(ids),), 1.2)})
        return SimpleNamespace(hidden=hidden), read
    def generate(self, state, question, *, max_new_tokens):
        assert state is True and type(question) is str
        self.generations += 1
        return {"text": "Recall:\n A fact.\nAnswer: PARIS", "token_ids": [3, 2], "stopped_on_eos": True}


def record(identifier="a", *, probes=True):
    question = {"question": "Where is Mary?", "answer": "Paris", "needs_recall": True,
                "recall": ["Mary had home address Paris."]}
    target = target_text(question)
    start = target.index("Paris")
    result = {"id": identifier, "split": "val", "kind": "qa", "source_blocks": question["recall"][:],
              "question": question, "tags": ["memory", "latest"]}
    if probes:
        result["probes"] = [{"name": "recall_place", "target_char_start": start,
                             "target_char_end": start + 5, "support_write_index": 2}]
    return result


def test_paired_token_probe_alignment_summary_and_no_mutation():
    runner = FakeRunner()
    sample = record()
    original = copy.deepcopy(sample)
    rows, summary = evaluate_records(runner, [sample])
    assert runner.writes == 1 and runner.generations == 1
    assert len(runner.forwards) == 2
    assert runner.forwards[0][0] is True and runner.forwards[1][0] is False
    assert runner.forwards[0][1] == runner.forwards[1][1]
    probe = rows[0]["probes"][0]
    assert probe["token_id"] == ord("P") and probe["token_text"] == "P"
    target_length = rows[0]["teacher_forced"]["target_tokens"]
    prefix_length = len(runner.forwards[0][1]) - target_length + 1
    position = prefix_length - 1 + probe["token_index"]
    boosted = 1 + position / 100
    expected = math.exp(boosted) / (255 + math.exp(boosted))
    assert probe["memory_probability"] == pytest.approx(expected, rel=1e-6)
    assert probe["empty_probability"] == pytest.approx(1 / 256, rel=1e-6)
    assert probe["log_probability_gain"] > 0
    assert summary["normalized_exact_accuracy"] == 1
    assert summary["exact_accuracy"] == 0
    assert summary["probes_by_annotated_support_write"]["repeated"]["count"] == 1
    assert summary["by_tag"]["latest"]["questions"] == 1
    assert rows[0]["read"]["prediction_positions"] == target_length
    assert rows[0]["read"]["query_head_norm_mean"] == pytest.approx([.3, .4])
    assert sample == original
    json.dumps({"rows": rows, "summary": summary}, allow_nan=False)


def test_default_probe_is_explicitly_answer_not_recall_place():
    runner = FakeRunner()
    rows, summary = evaluate_records(runner, [record(probes=False)], generate=False)
    probe = rows[0]["probes"][0]
    assert probe["name"] == probe["kind"] == "answer_first_token"
    assert probe["target_char_start"] == target_text(record()["question"]).rfind("Paris")
    assert probe["support_write_index"] is None
    assert summary["generation_count"] == 0 and summary["exact_accuracy"] is None
    assert runner.generations == 0


@pytest.mark.parametrize("split", ["test", "train", None, "VAL"])
def test_non_val_fails_before_any_source_write(split):
    runner = FakeRunner()
    second = record("b")
    second["split"] = split
    with pytest.raises(ValueError, match="val"):
        evaluate_records(runner, [record(), second])
    assert runner.writes == 0 and not runner.forwards


@pytest.mark.parametrize("mutation", [
    lambda r: r["probes"][0].update(target_char_start=-1),
    lambda r: r["probes"][0].update(target_char_end=10000),
    lambda r: r["probes"][0].update(support_write_index=0),
    lambda r: r.update(tags=[""]),
    lambda r: r.update(probes=r["probes"] * 2),
])
def test_malformed_probe_or_metadata_fails_before_write(mutation):
    runner, sample = FakeRunner(), record()
    mutation(sample)
    with pytest.raises(ValueError):
        evaluate_records(runner, [sample])
    assert runner.writes == 0


def test_real_fast_tokenizer_offsets_reject_partial_token_span():
    pytest.importorskip("transformers")
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import WhitespaceSplit
    from transformers import PreTrainedTokenizerFast
    raw = Tokenizer(WordLevel({"<unk>": 0, "<eos>": 1, "Q": 2, "Answer:": 3, "Paris.": 4}, unk_token="<unk>"))
    raw.pre_tokenizer = WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=raw, unk_token="<unk>", eos_token="<eos>")
    target = "Answer: Paris."
    encoded = encode_target(tokenizer, "Q\n", target)
    start = target.index("Paris")
    probe = {"name": "place", "target_char_start": start, "target_char_end": start + 5}
    with pytest.raises(ValueError, match="overlaps"):
        _align_probe(probe, target, encoded)
    probe["target_char_end"] += 1
    aligned = _align_probe(probe, target, encoded)
    assert aligned["token_id"] == 4 and aligned["token_text"] == "Paris."


def test_leading_space_token_is_allowed_but_content_overlap_is_not():
    target = "Answer: Paris"
    encoded = {"target_ids": [1, 2], "target_offsets": [[0, 7], [7, 13]]}
    probe = {"name": "place", "target_char_start": 8, "target_char_end": 13}
    assert _align_probe(probe, target, encoded)["token_text"] == " Paris"
    encoded["target_offsets"][1][0] = 6
    with pytest.raises(ValueError, match="overlaps"):
        _align_probe(probe, target, encoded)


def test_answer_scoring_is_exact_not_alias_or_loose():
    assert score_answer("Answer: Paris", "Paris")["exact"]
    assert not score_answer("Answer: PARIS", "Paris")["exact"]
    assert score_answer("Answer: PARIS", "Paris")["normalized_exact"]
    assert score_answer("Answer: 7.", "7")["normalized_exact"]
    for generated in ["Paris", "Answer: Paris\nextra", "Answer: Lyon\nAnswer: Paris", "Answer: the city of Paris"]:
        assert not score_answer(generated, "Paris")["normalized_exact"]


def test_duplicate_ids_rejected_before_write():
    runner = FakeRunner()
    with pytest.raises(ValueError, match="unique"):
        evaluate_records(runner, [record(), record()])
    assert runner.writes == 0
