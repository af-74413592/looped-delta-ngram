"""Numerical locks against an explicitly supplied, read-only reference tree."""
from dataclasses import fields, is_dataclass, replace
import importlib
import os
from pathlib import Path
import sys

import pytest
import torch

from looped_delta_ngram.common.addressing import DictKeyFrequency, TokenNormalizer
from looped_delta_ngram.qwen8b.bucket_delta.config import MemoryConfig
from looped_delta_ngram.qwen8b.bucket_delta.features import SourceFeatures, successor_embeddings
from looped_delta_ngram.qwen8b.bucket_delta.memory import BucketMemory
from looped_delta_ngram.qwen8b.bucket_delta.checkpoint import load_checkpoint


@pytest.fixture(scope='module')
def reference():
    root = os.environ.get('LDN_BUCKET_REFERENCE')
    if root is None:
        pytest.skip('Set LDN_BUCKET_REFERENCE to the preserved reference repository')
    source = Path(root).resolve()/'src'
    assert (source/'bucket_delta').is_dir()
    sys.path.insert(0, str(source))
    modules = {name: importlib.import_module('bucket_delta.'+name)
               for name in ('config', 'features', 'memory', 'addressing', 'checkpoint')}
    yield modules
    sys.path.remove(str(source))


def pair(reference, *, formal=False, **updates):
    kwargs = dict(hidden_size=8, writer_width=4, value_dim=4, head_dim=3,
                  key_dim=3, buckets=17, cap_max=3., cap_frequency_scale=.15, budget=.7)
    if formal:
        kwargs = dict(cap_max=11.76, cap_frequency_scale=.1176)
    kwargs.update(updates)
    pieces = {0:'a', 1:'b', 2:'c', 3:'Answer', 4:':', 5:'Recall', 6:'\u0120a'}
    models = []
    for old in (True, False):
        cfg = reference['config'].MemoryConfig if old else MemoryConfig
        norm = reference['addressing'].TokenNormalizer if old else TokenNormalizer
        frequency = reference['addressing'].DictKeyFrequency if old else DictKeyFrequency
        feature = reference['features'].SourceFeatures if old else SourceFeatures
        memory = reference['memory'].BucketMemory if old else BucketMemory
        models.append(memory(cfg(**kwargs), norm(pieces=pieces), frequency(9, {}),
            source_features=feature(torch.zeros(12, 12), .1, .2)))
    return models


def same(left, right):
    if isinstance(left, torch.Tensor):
        assert left.dtype == right.dtype and left.shape == right.shape
        torch.testing.assert_close(left, right, atol=1e-7, rtol=0)
    elif is_dataclass(left):
        for field in fields(left):
            same(getattr(left, field.name), getattr(right, field.name))
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            same(left[key], right[key])
    elif isinstance(left, (list, tuple)):
        assert len(left) == len(right)
        for a, b in zip(left, right):
            same(a, b)
    else:
        assert left == right


def test_full_width_seed_parameter_shapes_and_initial_bits(reference):
    old, new = pair(reference, formal=True)
    assert sum(p.numel() for p in old.parameters()) == sum(p.numel() for p in new.parameters()) == 5_855_717
    assert list(dict(old.named_parameters())) == list(dict(new.named_parameters()))
    for name, value in old.state_dict().items():
        assert torch.equal(value, new.state_dict()[name]), name
    assert new.config.stored_value_dim == 129


@pytest.mark.parametrize('settings', [dict(), dict(buckets=1, orders=(1,)), dict(budget=.19)])
def test_three_adam_updates_match_all_states_masks_scores_losses_and_gradients(reference, settings):
    old, new = pair(reference, **settings)
    opts = [torch.optim.AdamW(m.parameters(), lr=3e-4, weight_decay=.01) for m in (old, new)]
    states = [m.empty() for m in (old, new)]
    generator = torch.Generator().manual_seed(17)
    blocks = ([0, 1, 0, 1, 2], [2, 0, 2, 1, 0], [1, 2, 0, 0, 1])
    for step, tokens in enumerate(blocks):
        hidden = torch.randn(len(tokens), 8, generator=generator)
        observed = torch.randn(len(tokens), 8, generator=generator)
        attention = torch.rand(len(tokens), len(tokens), generator=generator).tril()
        query = torch.randn(7, 8, generator=generator)
        # One exact key at the end; preceding template tokens are never eligible for a read.
        query_tokens = [3, 4, 5, 4, *tokens[-3:]]
        results, reads, losses = [], [], []
        for index, (model, opt) in enumerate(zip((old, new), opts)):
            opt.zero_grad(set_to_none=True)
            context = model.source_features(hidden, attention)
            successors = successor_embeddings(observed)
            assert torch.equal(successors[-1], torch.zeros_like(successors[-1]))
            result = model.write(states[index], tokens, context, successors, key_hidden=hidden)
            read = model.read(result.state, query_tokens, query, address_start=4)
            loss = read.residual.square().sum() + .03*sum(row.score.square() for row in result.state.rows.values())
            results.append(result)
            reads.append(read)
            losses.append(loss)
        same(results[0].state, results[1].state)
        same(results[0].beta, results[1].beta)
        same(reads[0].residual, reads[1].residual)
        same(losses[0], losses[1])
        for loss in losses:
            loss.backward()
        for (name, a), (_, b) in zip(old.named_parameters(), new.named_parameters()):
            if a.grad is None:
                assert b.grad is None, name
            else:
                same(a.grad, b.grad)
        for opt in opts:
            opt.step()
        for name, value in old.state_dict().items():
            same(value, new.state_dict()[name])
        states = [result.state.detached() for result in results]


def test_archived_checkpoint_strict_load_restores_calibration_and_all_tensors(reference, tmp_path):
    old, new = pair(reference)
    with torch.no_grad():
        old.reader.mu.copy_(torch.arange(8).float()/100)
    path = tmp_path/'endpoint.pt'
    reference['checkpoint'].save_checkpoint(path, old, step=48322, contract={'arm':'R'})
    result = load_checkpoint(path, new, strict=True, restore_rng=False)
    assert result['step'] == 48322
    assert torch.equal(old.reader.mu, new.reader.mu)
    for name, value in old.state_dict().items():
        assert torch.equal(value, new.state_dict()[name]), name
    with pytest.raises(ValueError, match='strict'):
        load_checkpoint(path, new, strict=False)


def test_zero_mask_pruning_and_rebirth_match_reference(reference):
    models = pair(reference, orders=(1,), budget=.1)
    results = []
    for model in models:
        hidden = torch.arange(8).float()[None]/7
        context = model.source_features(hidden, torch.ones(1, 1))
        successor = successor_embeddings(hidden)
        first = model.write(model.empty(), [0], context, successor, key_hidden=hidden).state
        row_id = next(iter(first.rows))
        first = replace(first, rows={row_id: replace(first.rows[row_id], score=hidden.new_tensor(-200.))})
        pruned = model.write(first, [1], context, successor, key_hidden=hidden).state
        assert row_id not in pruned.rows and pruned.pruned_rows == 1
        reborn = model.write(pruned, [0], context, successor, key_hidden=hidden).state
        fresh = model.write(model.empty(), [0], context, successor, key_hidden=hidden).state
        assert reborn.rows[row_id].blocks == 1
        same(reborn.rows[row_id].matrix, fresh.rows[row_id].matrix)
        same(reborn.rows[row_id].mean, fresh.rows[row_id].mean)
        same(reborn.rows[row_id].event_counts, fresh.rows[row_id].event_counts)
        results.append((pruned, reborn))
    same(*[r[0] for r in results])
    same(*[r[1] for r in results])
