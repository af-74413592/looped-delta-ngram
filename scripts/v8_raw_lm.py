"""V8 raw reads and auxiliary objective over the unchanged V7 causal writer.

Only the block reader and the group objective are adapted. Episode plans,
source encoding, writes, target chronology, clipping and Adam are the original
functions in private globals copies. Every auxiliary tensor is returned through
checkpoint and collected once by its owning group; modules retain no loss graph.
"""
from __future__ import annotations

import math

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

import v7_raw_lm as original
from train_v7_curriculum import _local_function
from v8_readout import V8Residual, V8Runner

UPDATE_SCHEMA = 'v8_raw_lm_update_v1'
AUX_KIND = 'v8_slot_attraction'


def _score_block(runner, state, prefix, targets, *, checkpoint_reader,
                 lm_head_chunk_tokens=None):
    """Return separate differentiable CE/aux tensors, never a replay counter."""
    original._validate_lm_head_chunk_tokens(lm_head_chunk_tokens)
    ids, targets = tuple(prefix) + tuple(targets[:-1]), tuple(targets)
    residual = runner.native(state, ids)
    if not isinstance(residual, V8Residual):
        raise TypeError('V8 raw prediction requires the V8 non-source reader')
    gold = torch.tensor(targets, dtype=torch.long, device=runner.pilot.device)
    calls, diagnostics = 0, {}

    def score(residual=residual, ids=ids, gold=gold, prefix_length=len(prefix)):
        nonlocal calls
        first = calls == 0
        calls += 1
        # The explicit flag reaches the V8 hook and its inner checkpoint.
        # The old _NoRepeatedReadStats wrapper has no V8 qa_forward method.
        hidden, _, auxiliary, _ = runner.pilot.run_read_base(
            runner.pilot.embeddings(ids), residual, record_stats=first)
        predicted = hidden[prefix_length - 1:]
        if predicted.shape[0] != len(targets):
            raise RuntimeError('raw continuation prediction positions are misaligned')
        if lm_head_chunk_tokens is None:
            logits = runner.pilot.logit(predicted)
            ce = F.cross_entropy(logits, gold, reduction='sum')
            correct = int((logits.detach().argmax(-1) == gold).sum()) if first else 0
        else:
            losses, correct = [], 0
            for start in range(0, len(targets), lm_head_chunk_tokens):
                end = start + lm_head_chunk_tokens
                piece, piece_correct = original._score_lm_head_chunk(
                    runner, predicted[start:end], gold[start:end], record_top1=first)
                losses.append(piece)
                correct += piece_correct
            ce = torch.stack(losses).sum()
        if first:
            two = residual.hits & residual.available[:, 1] & residual.available[:, 2]
            diagnostics.update(loss_sum=float(ce.detach()), aux_loss_sum=float(auxiliary.detach()),
                top1_correct=correct, target_tokens=len(targets), prefix_tokens=prefix_length,
                input_tokens=len(ids), two_slot_reads=int(two.sum()),
                auxiliary_loss_kind=AUX_KIND,
                auxiliary_denominator='same group-wide raw target-token denominator as CE')
        return ce, auxiliary

    ce, auxiliary = (checkpoint(score, use_reentrant=False, preserve_rng_state=True)
                     if checkpoint_reader else score())
    if (not bool(torch.isfinite(ce)) or not bool(torch.isfinite(auxiliary))
            or bool(auxiliary < 0)):
        raise RuntimeError('nonfinite or negative V8 raw objective component')
    return ce, auxiliary, diagnostics


def raw_train_update(runner, optimizer, episode, **kwargs):
    """Optimize loss_weight * (sum CE + sum auxiliary) / total raw targets.

The original group and training loops enforce causality and optimizer identity.
Their private replacements return the new objective while the final detached
record restores pure CE measurements and reports the auxiliary separately.
"""
    if not isinstance(runner, V8Runner) or runner.auxiliary_loss_kind != AUX_KIND:
        raise TypeError('V8 raw training requires an attached V8 runner')
    measurement = {}

    def forward_group(*args, **options):
        auxiliary_terms = []

        def score_and_collect(*block_args, **block_options):
            ce, auxiliary, diagnostic = _score_block(*block_args, **block_options)
            # This is outside the checkpoint closure: replay never appends.
            auxiliary_terms.append(auxiliary)
            return ce, diagnostic

        forward = _local_function(original._forward_group, {'_score_block': score_and_collect})
        ce, records, episode_records, writes, written, top1 = forward(*args, **options)
        auxiliary = torch.stack(auxiliary_terms).sum()
        measurement.update(ce=float(ce.detach()), auxiliary=float(auxiliary.detach()),
            two_slot_reads=sum(row.get('two_slot_reads', 0) for row in records))
        return ce + auxiliary, records, episode_records, writes, written, top1

    train = _local_function(original.raw_train_update,
        {'_forward_group': forward_group, 'UPDATE_SCHEMA': UPDATE_SCHEMA})
    result = train(runner, optimizer, episode, **kwargs)
    ce, auxiliary = measurement['ce'], measurement['auxiliary']
    total, weight = result['full_token_loss_sum'], result['loss_weight']
    if not math.isclose(total, ce + auxiliary, rel_tol=2e-6, abs_tol=1e-6):
        raise RuntimeError('V8 raw objective lost its declared CE/auxiliary accounting')
    result.update(full_token_loss_sum=ce, raw_loss_sum=ce,
        full_ce_nats_per_token=ce / result['target_tokens'],
        auxiliary_loss_kind=AUX_KIND, aux_loss_sum=auxiliary,
        weighted_aux_loss_sum=auxiliary * weight, two_slot_reads=measurement['two_slot_reads'])
    result['protocol'].update(
        read_scope='V8 selector on every non-source read; source encoding retains mask*raw_mixed',
        auxiliary_objective='loss_weight * (sum raw CE + sum slot attraction) / total raw target tokens',
        normalization='one weighted group (CE + auxiliary) sum / total measured raw target tokens',
        auxiliary_checkpoint_contract='CE and auxiliary returned as separate tensors; each block collected once',
        ce_metrics_exclude_auxiliary=True, legacy_bias_and_gamma_used=False)
    return result
