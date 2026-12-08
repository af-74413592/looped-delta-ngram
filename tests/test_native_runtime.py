"""CPU checks for native loading boundaries, inference and calibration receipts."""
from dataclasses import replace
from datetime import datetime, timedelta, timezone
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from looped_delta_ngram.qwen38.mean_slot.backend import NativeForwardFrame
from looped_delta_ngram.qwen38.mean_slot.model_binding import Qwen38ModelBinding
from looped_delta_ngram.qwen38.mean_slot.runtime import (
    MODEL_REPO, MODEL_REVISION, checked_max_length, native_arguments,
    native_dispatch_scope, frozen_guard, verified_model, digest,
    verify_prepared_tokenizer,
)
from looped_delta_ngram.qwen38.mean_slot.calibration import (
    CalibratedCaps, calibration_settings, online_settings, calibrate_features_and_caps,
    select_calibration_blocks, load_expert_dev,
)


class TinyPLE(nn.Module):
    hidden_size, hc_count = 2560, 4

    def __init__(self):
        super().__init__()
        self.ple_embedding = nn.Embedding(1, 1)

    def compute(self, value):
        return value

    def forward(self, value):
        return value


class TinyNative(nn.Module):
    def __init__(self, layout='BT'):
        super().__init__()
        self.config = SimpleNamespace(tensor_model_parallel_size=1, pipeline_model_parallel_size=1,
            context_parallel_size=1, expert_model_parallel_size=1, sequence_parallel=False,
            hidden_size=2560, hc_count=4, ple_layer_ids=[2], task_type='causal_lm')
        layer = nn.Module()
        layer.layer_number, layer.ple = 2, TinyPLE()
        self.decoder = nn.Module()
        self.decoder.layers = nn.ModuleList([layer])
        self.output_layer = nn.Identity()
        self.pre_process = self.post_process = True
        self.layout, self.calls = layout, []
        self.requires_grad_(False).eval()

    def forward(self, *, input_ids, position_ids, attention_mask, labels):
        self.calls.append((input_ids.clone(), position_ids.clone(), attention_mask.clone(), labels))
        values = torch.nn.functional.one_hot(input_ids % 7, 7).float()
        values = self.output_layer(self.decoder.layers[0].ple(values))
        if labels is not None:
            return labels.clamp_min(0).float() + 1
        return values.transpose(0, 1) if self.layout == 'TB' else values


def binding(layout='BT'):
    model = TinyNative(layout)
    scope = SimpleNamespace(ple_module=model.decoder.layers[0].ple,
                            run=lambda call, **kwargs: call())
    return Qwen38ModelBinding(model, scope)


def frame(tokens=(1, 2, 3), **updates):
    ids = torch.tensor([tokens])
    mask = torch.ones_like(ids, dtype=torch.bool)
    value = NativeForwardFrame(ids, mask, mask, None, torch.zeros_like(mask), torch.zeros_like(mask), 0, inference_only=True)
    return replace(value, **updates)


@pytest.mark.parametrize('layout', ['BT', 'TB'])
@pytest.mark.parametrize('tokens', [(1,), (1, 2, 3)])
def test_logits_full_native_forward_preserves_unlabelled_positions(layout, tokens):
    bound, item = binding(layout), frame(tokens)
    reached = []
    handle = bound.output_layer.register_forward_pre_hook(lambda module, args: reached.append(True))
    try:
        with torch.no_grad():
            result = bound.logits_forward(item, torch.zeros(1, len(tokens), 2560))
    finally:
        handle.remove()
    assert result.shape == (1, len(tokens), 7)
    assert result.argmax(-1).tolist() == [list(tokens)] and reached == [True]
    _, positions, mask, labels = bound.model.calls[0]
    assert labels is None and positions.tolist() == [list(range(len(tokens)))]
    assert torch.equal(mask[0, 0], torch.ones(len(tokens), len(tokens), dtype=torch.bool).triu(1))


def test_logits_rejects_gradients_labels_padding_and_nonfinite_outputs():
    bound, item = binding(), frame()
    zeros = torch.zeros(1, 3, 2560)
    with pytest.raises(RuntimeError, match='disabled autograd'):
        bound.logits_forward(item, zeros)
    with torch.no_grad():
        for changed in (replace(item, labels=item.input_ids), replace(item, inference_only=False)):
            with pytest.raises(ValueError, match='inference frame'):
                bound.logits_forward(changed, zeros)
        with pytest.raises(ValueError, match='unpadded'):
            bound.logits_forward(replace(item, attention_mask=torch.tensor([[True, False, True]])), zeros)
        handle = bound.output_layer.register_forward_hook(lambda module, args, output: output * float('nan'))
        try:
            with pytest.raises(ValueError, match='finite'):
                bound.logits_forward(item, zeros)
        finally:
            handle.remove()


def test_existing_query_callback_keeps_preshifted_labels_and_autograd_rule():
    bound = binding()
    labels = torch.tensor([[-100, 2, 3]])
    item = frame(labels=labels, inference_only=False)
    result = bound.query_forward(item, torch.zeros(1, 3, 2560))
    assert result.tolist() == [[0., 3., 4.]]
    assert bound.model.calls[-1][-1] is labels
    with torch.no_grad(), pytest.raises(RuntimeError, match='preserve autograd'):
        bound.query_forward(item, torch.zeros(1, 3, 2560))


@pytest.mark.parametrize('value', [True, 1, 3, 4095, 4.0])
def test_runtime_rejects_invalid_sequence_ceiling(value):
    with pytest.raises(ValueError, match='even integer'):
        checked_max_length(value)


def test_runtime_arguments_use_single_lane_ep4_and_large_sequences(tmp_path):
    args = native_arguments({'model_path': 'native-model', 'max_length': 4096}, tmp_path / 'empty', tmp_path)
    values = dict(zip(args[::2], args[1::2]))
    assert values['--max_length'] == '4096'
    for key, expected in {'tensor_model_parallel_size': '1', 'pipeline_model_parallel_size': '1',
                          'expert_model_parallel_size': '4', 'expert_tensor_parallel_size': '1',
                          'context_parallel_size': '1', 'sequence_parallel': 'false',
                          'micro_batch_size': '1', 'global_batch_size': '4',
                          'cross_entropy_loss_fusion': 'false', 'recompute_granularity': 'none'}.items():
        assert values['--' + key] == expected


def dispatch_objects():
    def raw(value):
        return value + 1
    def wrapped(value):
        return raw(value)
    wrapped._torchdynamo_orig_callable = raw
    ple = SimpleNamespace(gather_ple_rows=lambda *args: 'native')
    hc = SimpleNamespace(_mix_elementwise=wrapped, _mix_and_reduce=wrapped)
    routers = [SimpleNamespace(training=False, router_replay=None,
                              config=SimpleNamespace(moe_router_fusion=False, moe_router_group_topk=False)) for _ in range(3)]
    return ple, hc, routers


def test_three_dispatch_bindings_restore_on_exception_and_sorted_order_is_fixed():
    ple, hc, routers = dispatch_objects()
    old_gather, old_mix, old_reduce = ple.gather_ple_rows, hc._mix_elementwise, hc._mix_and_reduce
    with pytest.raises(RuntimeError, match='deliberate'):
        with native_dispatch_scope(ple, routers, hc):
            assert ple.gather_ple_rows(None) is None
            assert hc._mix_elementwise is old_mix._torchdynamo_orig_callable
            scores = torch.tensor([[.2, .8, .5]])
            grad = routers[0].router_replay.get_replay_topk(scores, 2, None, None, None)
            with torch.no_grad():
                nograd = routers[0].router_replay.get_replay_topk(scores, 2, None, None, None)
            assert grad.indices.tolist() == nograd.indices.tolist() == [[1, 2]]
            raise RuntimeError('deliberate')
    assert (ple.gather_ple_rows, hc._mix_elementwise, hc._mix_and_reduce) == (old_gather, old_mix, old_reduce)
    assert all(router.router_replay is None for router in routers)


def test_dispatch_rejects_existing_replay_without_patching():
    ple, hc, routers = dispatch_objects()
    before = ple.gather_ple_rows
    routers[1].router_replay = object()
    with pytest.raises(ValueError, match='no replay'):
        with native_dispatch_scope(ple, routers, hc):
            pytest.fail('invalid dispatch must not enter')
    assert ple.gather_ple_rows is before and routers[0].router_replay is None


@pytest.mark.parametrize('change', ['pointer', 'version', 'mode', 'host'])
def test_frozen_guard_detects_pointer_version_mode_and_host_mutation(change):
    model = nn.Linear(2, 2).requires_grad_(False).eval()
    embedding = SimpleNamespace(host_table=torch.zeros(3, 2))
    guard = frozen_guard(model, embedding)
    if change == 'pointer':
        model.weight.data = model.weight.clone()
    elif change == 'version':
        model.weight.add_(1)
    elif change == 'mode':
        model.train()
    else:
        embedding.host_table = embedding.host_table.clone()
    with pytest.raises(ValueError, match='frozen'):
        guard()


def model_receipt(root):
    root.mkdir()
    shards = [f'model-{index:05d}-of-00131.safetensors' for index in range(131)]
    for name in shards:
        (root / name).write_bytes(b'synthetic shard')
    config = {'model_type': 'qwen4_exp', 'text_config': dict(vocab_size=248320, hidden_size=2560, hc_count=4,
        eos_token_id=248044, ple_layer_ids=[2], num_hidden_layers=48, heads_per_ngram=8, ngram_size=3)}
    (root / 'config.json').write_text(json.dumps(config), encoding='utf-8')
    (root / 'model.safetensors.index.json').write_text(json.dumps({'weight_map': {str(i): name for i, name in enumerate(shards)}}), encoding='utf-8')
    (root / 'tokenizer.json').write_text('{}', encoding='utf-8')
    (root / 'tokenizer_config.json').write_text('{}', encoding='utf-8')
    files = [{'path': path.name, 'size': path.stat().st_size, 'verified': True, 'sha256': digest(path)} for path in root.iterdir()]
    report = dict(repo=MODEL_REPO, revision=MODEL_REVISION, all_file_hashes_verified=True, files=files,
                  finished_at=(datetime.now(timezone.utc) + timedelta(seconds=5)).isoformat())
    target = root.parent / 'verification.json'
    target.write_text(json.dumps(report), encoding='utf-8')
    return target


def test_model_verification_checks_fixed_revision_all_shards_and_small_hashes(tmp_path):
    root = tmp_path / 'model'
    report = model_receipt(root)
    checked = verified_model(root, report)
    assert checked['revision'] == MODEL_REVISION and checked['tokenizer_sha256'] == digest(root / 'tokenizer.json')
    (root / 'tokenizer.json').write_text('[]', encoding='utf-8')
    with pytest.raises(ValueError, match='runtime input changed'):
        verified_model(root, report)
    value = json.loads(report.read_bytes())
    value['revision'] = 'unregistered'
    report.write_text(json.dumps(value), encoding='utf-8')
    with pytest.raises(ValueError, match='pinned'):
        verified_model(root, report)


def test_prepared_tokenizer_and_chat_eos_must_match_native_checkpoint(tmp_path):
    model = {'tokenizer_sha256': 'a' * 64, 'tokenizer_config_sha256': 'b' * 64}
    prepared = {'tokenizer': {'files': {'tokenizer.json': 'a' * 64, 'tokenizer_config.json': 'b' * 64}, 'eos_token_id': 4}, 'eos_token_id': 4}
    path = tmp_path / 'prepared.json'
    path.write_text(json.dumps(prepared), encoding='utf-8')
    assert verify_prepared_tokenizer(tmp_path, model, SimpleNamespace(eos_token_id=4)) == digest(path)
    with pytest.raises(ValueError, match='chat EOS'):
        verify_prepared_tokenizer(tmp_path, model, SimpleNamespace(eos_token_id=5))
    with pytest.raises(ValueError, match='tokenizer files'):
        verify_prepared_tokenizer(tmp_path, {**model, 'tokenizer_sha256': 'c' * 64}, SimpleNamespace(eos_token_id=4))


def settings():
    return calibration_settings(dict(native_state_cap=1., budget=10., cap_quantile=.5,
        cap_epsilon_ratio=.01, prior_alpha=1., prior_beta=1., calibration_samples=2))


def test_calibration_requires_only_explicit_native_measurement_scales_and_smoothing():
    with pytest.raises(ValueError, match='explicit native'):
        calibration_settings({})
    value = settings()
    assert value['seed'] == 17
    assert not {'budget', 'native_state_cap', 'accumulation'} & value.keys()
    assert calibration_settings({**value, 'budget': None, 'native_state_cap': None}) == value
    assert calibration_settings({**value, 'budget': .1, 'native_state_cap': 7., 'accumulation': 'native'}) == value
    with pytest.raises(ValueError, match='invalid native'):
        calibration_settings({**value, 'cap_epsilon_ratio': 0})


@pytest.mark.parametrize('key,value', [('budget', None), ('budget', 0), ('budget', True),
    ('budget', float('nan')), ('native_state_cap', None), ('native_state_cap', -1),
    ('native_state_cap', float('inf')), ('accumulation', None), ('accumulation', 'other')])
def test_online_binding_requires_positive_explicit_scales_and_legal_accumulation(key, value):
    with pytest.raises(ValueError, match='online'):
        online_settings({**dict(budget=2., native_state_cap=.5, accumulation='float32'), key: value})


def test_online_settings_cannot_inherit_missing_scales():
    with pytest.raises(ValueError, match='explicit positive'):
        online_settings({})
    assert online_settings({'budget': 2., 'native_state_cap': .5}) == dict(budget=2., native_state_cap=.5, accumulation='float32')


def test_unigram_caps_use_only_written_token_probabilities():
    class Prior:
        def lookup_batch(self, bank, ids):
            assert bank == 'unigram' and ids.tolist() == [1, 2, 3]
            return np.array([0., .01, .2])
    source = SimpleNamespace(frame=SimpleNamespace(input_ids=torch.tensor([[99, 1, 2, 3]]), write_mask=torch.tensor([[False, True, True, True]])))
    result = CalibratedCaps(Prior(), {'c_max': 10., 'epsilon': .1})(source)
    assert result['native_caps'] is None
    assert result['unigram_caps'].tolist() == [10., 10., .5]
    assert result['unigram_caps'].dtype == torch.float32 and not result['unigram_caps'].requires_grad


def test_two_pass_calibration_observes_full_attention_and_actual_ple_entry():
    ple = nn.Identity()
    tokenizer = SimpleNamespace(encode=lambda text, **kwargs: [9, 8])
    runtime = SimpleNamespace(binding=SimpleNamespace(ple_module=ple), tokenizer=tokenizer,
                              capture=SimpleNamespace(contract=SimpleNamespace(identity_sha256='a' * 64)), identity={'model': {'sha256': 'b' * 64}})
    def capture(tokens):
        length = len(tokens) + 2
        ple(torch.full((length, 1, 10240), float(tokens[0])))
        attention = torch.ones(1, length, length).tril() * float(tokens[0])
        write = torch.ones(1, length, dtype=torch.bool)
        write[:, :2] = False
        base = SimpleNamespace(base_rows=torch.full((1, length, 16, 160), float(tokens[0])),
                               valid_mask=torch.ones_like(write), write_mask=write)
        return None, SimpleNamespace(base=base), attention
    runtime.capture_source = capture
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        norms = []
        payload = calibrate_features_and_caps(runtime, [(1,) * 128, (3,) * 128], settings(), native_t0_norms=norms)
    finally:
        torch.set_num_threads(previous)
    assert payload['baseline'].shape == (130, 130)
    assert payload['baseline'][129, 0].item() == 2
    assert payload['kappa_forward_init'] == payload['kappa_backward_init'] == .5
    assert payload['contract']['statistics']['two_pass_attention_bitexact'] is True
    assert payload['contract']['caps']['positions'] == 1024
    assert len(norms) == 2 and all(value.shape == (128, 16) and value.device.type == 'cpu' for value in norms)
    torch.testing.assert_close(norms[0], torch.full((128, 16), 160 ** .5))
    torch.testing.assert_close(norms[1], torch.full((128, 16), 3 * 160 ** .5))
    assert 'native_t0_norms' not in payload
    assert not ple._forward_pre_hooks


def test_sample_selection_excludes_short_blocks_and_is_deterministic():
    from looped_delta_ngram.qwen38.mean_slot.data import FrozenTokenizedData, TokenizedQA, TokenizedRaw
    data = FrozenTokenizedData((TokenizedQA('q', 'world', ((7,) * 128, (9,)), (1,), (2,)),),
                              (TokenizedRaw('r', tuple(range(2048))),))
    a = select_calibration_blocks(data, 3)
    assert a == select_calibration_blocks(data, 3) and all(len(block) == 128 for block in a)
    assert all(9 not in block or len(set(block)) > 1 for block in a)


def test_expert_dev_rejects_train_leakage_and_precomputed_labels(tmp_path):
    prepared = tmp_path / 'prepared'
    prepared.mkdir()
    (prepared / 'prepared.json').write_text(json.dumps({'protected_groups': {'train': ['train'], 'test': ['test']}}), encoding='utf-8')
    record = dict(id='dev', group_id='heldout', source_blocks=[[1, 2]], prompt_ids=[3], supported_source_positions=[[0, 1]])
    path = tmp_path / 'dev.json'
    def write(value):
        path.write_text(json.dumps({'split': 'dev', 'tokenizer_sha256': 'a' * 64, 'records': [value]}), encoding='utf-8')
    write(record)
    assert load_expert_dev(path, prepared=prepared, tokenizer_sha256='a' * 64) == [record]
    write({**record, 'group_id': 'train'})
    with pytest.raises(ValueError, match='overlap'):
        load_expert_dev(path, prepared=prepared, tokenizer_sha256='a' * 64)
    write({key: value for key, value in record.items() if key != 'supported_source_positions'})
    with pytest.raises(ValueError, match='independently labelled'):
        load_expert_dev(path, prepared=prepared, tokenizer_sha256='a' * 64)
