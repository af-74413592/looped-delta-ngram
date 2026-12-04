from copy import deepcopy
from types import SimpleNamespace
import weakref

import pytest
import torch

from looped_delta_ngram.qwen8b.bucket_delta.source_trace import SourceWriteTrace
from looped_delta_ngram.common.text import tokenize_source_blocks
from test_bucket_runner import tiny_runner


def state(*items):
    return SimpleNamespace(rows={row_id: SimpleNamespace(key=key, blocks=count)
                                for row_id, key, count in items})


def test_current_lifetime_ordinals_ignore_untouched_blocks_and_use_zero_based_sources():
    trace = SourceWriteTrace()
    row = (2, 13)
    trace.observe(state((row, ("moved", "to", "the"), 1)), 0)
    trace.observe(state((row, ("moved", "to", "the"), 1)), 1)
    trace.observe(state((row, ("moved", "to", "the"), 2)), 14)
    first = trace.resolve(row, [0])
    later = trace.resolve(row, [14])
    assert first["status"] == later["status"] == "verified"
    assert first["support_write_index"] == 1 and later["support_write_index"] == 2
    assert later["write_count"] == 2 and later["source_block_indices"] == [0, 14]
    assert trace.resolve(row, [13])["status"] == "lost"


def test_collision_eviction_and_reintroduction_drop_old_lifetime_provenance():
    trace, row = SourceWriteTrace(), (0, 7)
    trace.observe(state((row, ("old",), 1)), 0)
    trace.observe(state((row, ("new",), 1)), 4)
    assert trace.resolve(row, [0])["status"] == "lost"
    assert trace.resolve(row, [4])["support_write_index"] == 1
    trace.observe(state(), 5)  # Physical budget eviction.
    assert trace.resolve(row, [4])["status"] == "lost"
    trace.observe(state((row, ("new",), 1)), 6)
    assert trace.resolve(row, [4])["support_write_index"] is None
    assert trace.resolve(row, [6])["support_write_index"] == 1
    trace.reset()
    assert trace.resolve(row, [6])["status"] == "lost"
    assert trace.resolve(None, [6])["status"] == "no_hit"


def test_split_source_block_and_multiple_supports_remain_ambiguous():
    trace, row = SourceWriteTrace(), (1, 9)
    trace.observe(state((row, ("a", "b"), 1)), 0)
    trace.observe(state((row, ("a", "b"), 2)), 0)
    result = trace.resolve(row, [0])
    assert result["status"] == "ambiguous" and result["support_write_index"] is None
    assert result["candidate_write_indices"] == [1, 2]
    trace.observe(state((row, ("a", "b"), 3)), 1)
    assert trace.resolve(row, [0, 1])["status"] == "ambiguous"
    assert trace.resolve(row, [1])["support_write_index"] == 3


def test_preexisting_or_missing_observations_never_claim_unique_provenance():
    trace, row = SourceWriteTrace(), (0, 1)
    trace.reset(state((row, ("a",), 3)))
    trace.observe(state((row, ("a",), 4)), 0)
    result = trace.resolve(row, [0])
    assert result["status"] == "unknown_history" and result["support_write_index"] is None
    trace.reset()
    trace.observe(state((row, ("a",), 2)), 0)
    assert trace.resolve(row, [0])["status"] == "unknown_history"
    assert trace.resolve(row, None)["status"] == "missing_support"


@pytest.mark.parametrize("indices", [[-1], [True], [1.0], "0"])
def test_invalid_support_metadata_is_rejected(indices):
    with pytest.raises(ValueError, match="zero-based"):
        SourceWriteTrace().resolve(None, indices)


def test_real_runner_trace_preserves_chunk_stream_and_state_without_retaining_graphs():
    runner = tiny_runner()
    reference = deepcopy(runner)
    blocks = ["aba", "", "a" * 20, " \r\n cab"]
    expected_chunks = tokenize_source_blocks(runner.backbone.tokenizer, blocks, max_block_tokens=8)
    trace = SourceWriteTrace()
    seen = []
    original = runner.write_block
    def observe(current, tokens, **kwargs):
        seen.append(list(tokens))
        return original(current, tokens, **kwargs)
    # A Mock call history itself retains the previous states, so use a plain
    # recorder while auditing the trace's graph lifetime.
    runner.write_block = observe
    try:
        actual = runner.write_sources(blocks, trace=trace)
    finally:
        runner.write_block = original
    expected = reference.write_sources(blocks)
    assert seen == expected_chunks and actual.write_blocks == expected.write_blocks
    assert actual.rows.keys() == expected.rows.keys()
    for row_id, row in actual.rows.items():
        other = expected.rows[row_id]
        assert row.key == other.key and row.blocks == other.blocks
        torch.testing.assert_close(row.matrix, other.matrix, atol=0, rtol=0)
        torch.testing.assert_close(row.mask, other.mask, atol=0, rtol=0)
    a_row = (0, runner.memory.addressing.hash_key(("a",)))
    assert trace.resolve(a_row, [2])["status"] == "ambiguous"
    references = [weakref.ref(actual)] + [weakref.ref(row.matrix) for row in actual.rows.values()]
    del row, actual
    assert all(ref() is None for ref in references)
    for metadata in trace.rows.values():
        assert all(isinstance(piece, str) for piece in metadata.key)
        assert all(type(index) is int or index is None for index in metadata.sources)
