import copy
import pytest

from bucket_delta.text import (canonical_source_text, canonical_numeric_answer,
                               tokenize_source_blocks, question_prompt, target_text,
                               encode_target, RECALL_INSTRUCTION)


class CharacterTokenizer:
    eos_token_id = 2
    def encode(self, text, add_special_tokens=False):
        return [ord(char) for char in text]
    def __call__(self, text, **kwargs):
        return {"input_ids": self.encode(text),
                "offset_mapping": [(i, i + 1) for i in range(len(text))]}
    def apply_chat_template(self, messages, **kwargs):
        self.messages, self.options = messages, kwargs
        return messages[0]["content"] + "\nassistant:"


def test_source_boundary_preserves_indentation_and_newlines():
    text = "Alice\r\n\tBob\n  Carol\r\n\t \n"
    expected = " Alice\r\n\t Bob\n  Carol\r\n\t \n"
    assert canonical_source_text(text) == expected
    assert canonical_source_text(expected) == expected


def test_chunks_tokenize_whole_block_before_slicing():
    tokenizer = CharacterTokenizer()
    chunks = tokenize_source_blocks(tokenizer, ["abcd", "ef"], max_block_tokens=2)
    assert chunks == [[32, 97], [98, 99], [100], [32, 101], [102]]


@pytest.mark.parametrize("value,expected", [("7.", "7"), ("3.14.", "3.14"),
    ("U.S.", "U.S."), ("  +2e3. ", "+2e3"), ("44th.", "44th.")])
def test_numeric_only_period(value, expected):
    assert canonical_numeric_answer(value) == expected


def test_question_prompt_never_sees_gold_and_disables_thinking():
    tokenizer = CharacterTokenizer()
    prompt = question_prompt(tokenizer, "Where is Mary?")
    assert tokenizer.messages == [{"role": "user", "content": RECALL_INSTRUCTION + "Where is Mary?"}]
    assert tokenizer.options["enable_thinking"] is False
    assert "Mary?" in prompt


def test_targets_preserve_gold_and_source_boundary():
    record = {"needs_recall": True, "answer": "7.", "recall": ["Alice moved.", " Bob stayed."]}
    original = copy.deepcopy(record)
    assert target_text(record) == "Recall:\n Alice moved.\n Bob stayed.\nAnswer: 7"
    assert target_text(record, arm="X") == "7"
    assert record == original


def test_supervises_first_target_and_eos():
    encoded = encode_target(CharacterTokenizer(), "question\n", "Answer: 7")
    assert encoded["target_ids"] == [ord(c) for c in "Answer: 7"] + [2]
    assert encoded["loss_mask"] == [1] * 10
    assert encoded["loss_denominator"] == 10
    assert encoded["all_ids"] == encoded["prompt_ids"] + encoded["target_ids"]


def test_rejects_boundary_merging():
    class BadTokenizer(CharacterTokenizer):
        def __call__(self, text, **kwargs):
            result = super().__call__(text, **kwargs)
            if "Answer" in text:
                result["input_ids"][0] += 1
            return result
    with pytest.raises(ValueError, match="changed prompt"):
        encode_target(BadTokenizer(), "question\n", "Answer: 7")


def test_rejects_incomplete_record_and_invalid_arm():
    with pytest.raises(ValueError, match="supporting"):
        target_text({"needs_recall": True, "answer": "yes"})
    with pytest.raises(ValueError, match="arm"):
        target_text({}, arm="old")
    with pytest.raises(ValueError, match="single-line"):
        target_text({"needs_recall": False, "answer": "two\nlines"})
