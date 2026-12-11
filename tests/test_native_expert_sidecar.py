"""Sidecar native expert-code DEV preparation, calibration, checkpoint compatibility and read provenance."""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from looped_delta_ngram.qwen38.mean_slot import (
    calibration,
    cli,
    drift,
    evaluation,
    expert_dev,
    prepare as prep,
    training,
)
from looped_delta_ngram.qwen38.mean_slot.adapter import NativePLEAdapter
from looped_delta_ngram.qwen38.mean_slot.backend import NativeTrainingBackend
from looped_delta_ngram.qwen38.mean_slot.checkpoint import _content_sha256, _module_state, _parameters, _STATE_SCHEMA
from looped_delta_ngram.qwen38.mean_slot.distributed import DistributedTopology
from looped_delta_ngram.qwen38.mean_slot.expert_code import select_expert_rows
from looped_delta_ngram.qwen38.mean_slot.framing import source_framing
from looped_delta_ngram.qwen38.mean_slot.fusion import ScopedUnigramFusion
from looped_delta_ngram.qwen38.mean_slot.layout import PLELayout
from looped_delta_ngram.qwen38.mean_slot.model_binding import Qwen38ModelBinding
from looped_delta_ngram.qwen38.mean_slot.native_capture import NativeBaseCollector
from looped_delta_ngram.qwen38.mean_slot.readout_binding import _emit_expert_reads, _expert_trace
from looped_delta_ngram.qwen38.mean_slot.runtime import RuntimeContext, digest, identity_sha
from looped_delta_ngram.qwen38.mean_slot.source_observer import FrozenInputSuccessorLookup, SourceObserver
from test_native_preparation import NativeTokenizer, fixture_bundle


MEASUREMENTS = dict(
    cap_quantile=0.5,
    cap_epsilon_ratio=0.01,
    prior_alpha=1.0,
    prior_beta=0.0,
    calibration_samples=2,
)
POLICY = dict(budget=0.4, native_state_cap=0.5, accumulation='float32')


@pytest.fixture(autouse=True)
def single_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


class TopKRouter(nn.Module):
    """Named TopKRouter so production calibrate_router_means discovers and wraps .gating()."""
    def __init__(self, config, hidden_width=16, experts=6, seed=0):
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        weight = torch.randn(experts, hidden_width, generator=gen)
        self.register_buffer('weight', weight)
        self.config = config
        self.enable_expert_bias = False
        self.router_replay = None
        self.router_replay_action = None

    def gating(self, hidden_states):
        return F.linear(hidden_states[..., :self.weight.shape[1]].float(), self.weight)

    def forward(self, hidden_states):
        scores = self.gating(hidden_states)
        top = torch.topk(scores, k=2, dim=-1, sorted=True).values.mean(dim=-1, keepdim=True)
        return hidden_states + 0.001 * top.to(hidden_states.dtype)


class SidecarPLETable(nn.Module):
    def __init__(self):
        super().__init__()
        self.cpu_offload = False
        self.ngram_size = 3
        self.heads_per_ngram = 8
        self.register_buffer('ngram_heads_offsets', torch.arange(16) * 8)
        self.register_buffer('ngram_heads_vocab_sizes', torch.full((16,), 8))
        self.ngram_embedding = nn.Embedding(128, 160)
        nn.init.normal_(self.ngram_embedding.weight, mean=0.0, std=0.05)
        self.ngram_embedding.weight.data[:, 0] = 1.0

    def forward(self, ids):
        rows = ids[..., None].remainder(8) + self.ngram_heads_offsets
        return self.ngram_embedding(rows).flatten(-2)


class SidecarPLE(nn.Module):
    hidden_size, hc_count = 2560, 4

    def __init__(self):
        super().__init__()
        self.ple_embedding = SidecarPLETable()
        self.key_proj = nn.Linear(2560, 16, bias=False)
        self.value_proj = nn.Linear(2560, 16, bias=False)

    def compute(self, hidden_states, input_ids):
        return self.ple_embedding(input_ids).repeat(1, 1, 4) * 0.02 + hidden_states * 0.01

    def forward(self, hidden_states, input_ids):
        return self.compute(hidden_states.transpose(0, 1), input_ids).transpose(0, 1).contiguous()


class ObservableReadScope(ScopedUnigramFusion):
    """Lightweight CPU read scope supporting production observe_expert_reads events."""
    readout_mode = 'mean_slot'

    def __init__(self, adapter, fusion):
        super().__init__(adapter.ple_layer, fusion)
        self.adapter = adapter
        self._bound = ContextVar('sidecar_test_bound', default=None)

    def contract(self):
        return {'schema': 'sidecar_test_readout', 'readout': 'mean_slot'}

    @contextmanager
    def observe_expert_reads(self, observer):
        token = _expert_trace.set((self, observer))
        try:
            yield
        finally:
            _expert_trace.reset(token)

    @contextmanager
    def bind(self, frame, view, *, expert_index=None, expert_codes=None, native_state_cap=None):
        assert self._bound.get() is None
        if expert_index is not None:
            assert frame.labels is not None or getattr(frame, 'inference_only', False) is True
        token = self._bound.set((frame, view, expert_index, expert_codes))
        try:
            yield
        finally:
            self._bound.reset(token)

    def run(self, model_call, *, unigram, valid_mask):
        frame, view, expert_index, expert_codes = self._bound.get()
        ids = frame.input_ids
        lane_owners = torch.tensor(frame.lane_owners, dtype=torch.long, device=ids.device)
        token_indices = valid_mask.flatten().nonzero().flatten()
        token_lanes = torch.div(token_indices, ids.shape[1], rounding_mode='floor')
        trace = None if expert_index is None else _expert_trace.get()
        observer = trace[1] if trace is not None and trace[0] is self else None

        def read_bank(bank_name, physical):
            bank, masks = getattr(view, bank_name + '_rows'), getattr(view, bank_name + '_masks')
            heads = physical.shape[-1]
            dense = bank.delta.new_zeros((ids.numel(), heads * bank.width))
            if not len(token_indices):
                return dense.reshape(*ids.shape, heads * bank.width)
            receivers = physical.reshape(-1, heads)[token_indices].flatten()
            if not len(bank):
                if observer is not None:
                    _emit_expert_reads(observer, frame, bank_name, heads, token_indices, receivers)
                return dense.reshape(*ids.shape, heads * bank.width)
            rows = receivers
            owners = lane_owners[token_lanes][:, None].expand(-1, heads).reshape(-1)
            if expert_index is not None:
                flat_codes = expert_codes.flatten(0, 1)[token_indices]
                codes = flat_codes[:, None].expand(-1, heads, -1, -1).flatten(0, 1)
                rows, _ = select_expert_rows(
                    expert_index, bank_name, view, owners, rows, codes,
                    layout=self.adapter.layout if bank_name == 'native' else None,
                )
            positions = bank._positions(bank._queries(owners, rows))
            if observer is not None:
                _emit_expert_reads(
                    observer, frame, bank_name, heads, token_indices, receivers,
                    selected=torch.where(positions >= 0, rows, -1),
                )
            at = positions.clamp_min(0)
            values = torch.where((positions >= 0)[:, None], masks[at, None] * bank.delta[at], 0.0)
            dense = dense.index_copy(0, token_indices, values.reshape(-1, heads * bank.width))
            return dense.reshape(*ids.shape, heads * bank.width)

        unigram_values = read_bank('unigram', ids[..., None])

        def inject_native(module, args, output):
            capture = self.adapter._current().capture
            delta = read_bank('native', capture.physical_rows)
            delta = torch.where(valid_mask[..., None], delta, 0.0)
            return output + 0.02 * delta.repeat(1, 1, 4).transpose(0, 1)

        handle = self.ple_module.register_forward_hook(inject_native)
        try:
            return super().run(model_call, unigram=unigram_values, valid_mask=valid_mask)
        finally:
            handle.remove()


class SidecarHead(nn.Module):
    def __init__(self, vocab_size, generator):
        super().__init__()
        self.projection = nn.Linear(16, vocab_size, bias=False)
        self.projection.weight.data.normal_(0.0, 0.02, generator=generator)

    def forward(self, hidden_states):
        return self.projection(hidden_states[..., :16])


class SidecarBackbone(nn.Module):
    def __init__(self, vocab_size, eos_token_id):
        super().__init__()
        self.eos_token_id = eos_token_id
        self.config = SimpleNamespace(
            tensor_model_parallel_size=1,
            pipeline_model_parallel_size=1,
            context_parallel_size=1,
            expert_model_parallel_size=1,
            expert_tensor_parallel_size=1,
            sequence_parallel=False,
            hidden_size=2560,
            hc_count=4,
            ple_layer_ids=[2],
            task_type='causal_lm',
            padded_vocab_size=vocab_size,
            recompute_granularity=None,
            recompute_method=None,
            mtp_num_layers=None,
            moe_input_jitter_eps=None,
            moe_router_force_load_balancing=False,
            moe_router_force_biased=False,
            force_load_balancing=False,
            moe_expert_capacity_factor=None,
            moe_router_enable_expert_bias=False,
            router_replay_action=None,
        )
        self.pre_process = self.post_process = True
        self.mtp_process = False
        self.embedding = nn.Module()
        gen = torch.Generator().manual_seed(17)
        self.embedding.word_embeddings = nn.Embedding(vocab_size, 2560)
        self.embedding.word_embeddings.weight.data.normal_(0.0, 0.05, generator=gen)
        layer1 = nn.Module()
        layer1.layer_number, layer1.ple = 1, None
        layer1.router = TopKRouter(self.config, seed=11)
        layer2 = nn.Module()
        layer2.layer_number, layer2.ple = 2, SidecarPLE()
        layer2.router = TopKRouter(self.config, seed=29)
        self.decoder = nn.Module()
        self.decoder.layers = nn.ModuleList([layer1, layer2])
        self.output_layer = SidecarHead(vocab_size, gen)
        self.capture = None
        self.requires_grad_(False).eval()

    def forward(self, *, input_ids, position_ids, attention_mask, labels):
        batch, length = input_ids.shape
        hidden = self.embedding.word_embeddings(input_ids).repeat(1, 1, 4).transpose(0, 1)
        hidden = self.decoder.layers[0].router(hidden)
        hidden = hidden + self.decoder.layers[1].ple(hidden, input_ids)
        hidden = self.decoder.layers[1].router(hidden)
        collapsed = hidden.reshape(length, batch, 4, 2560).mean(dim=2)
        if self.capture is not None and self.capture.active:
            allowed = (~attention_mask[:, 0]).float() * (1.0 + (input_ids[:, None, :] % 5).float())
            self.capture.sum = allowed / allowed.sum(dim=-1, keepdim=True).clamp_min(1.0)
        logits_tb = self.output_layer(collapsed)
        logits = logits_tb.transpose(0, 1).contiguous()
        if labels is not None:
            return F.cross_entropy(
                logits.flatten(0, 1), labels.flatten(), ignore_index=-100, reduction='none',
            ).reshape_as(labels)
        # Emit EOS after 2 generated tokens so 256-ceiling evaluation completes fast on CPU.
        bias = torch.zeros_like(logits)
        for lane in range(batch):
            valid_len = int((~attention_mask[lane, 0, -1]).sum()) if attention_mask.ndim == 4 else length
            target_tok = self.eos_token_id if length >= 18 else 66
            bias[lane, :, target_tok] = 50.0
        return logits + bias


class CaptureStub:
    def __init__(self, model):
        self.model = model
        self.contract = SimpleNamespace(identity_sha256='a' * 64)
        self.active = False
        self.sum = None
        model.capture = self

    def begin(self):
        self.active = True
        self.sum = None

    def end(self):
        self.active = False
        return self.sum

    def abort(self):
        self.active = False
        self.sum = None


class SidecarRuntime(RuntimeContext):
    """CPU RuntimeContext running real MeanSlotAddons, TopKRouter and FrozenRouterCodeProvider."""
    def __init__(self, prepared, tokenizer):
        vocab_size = max(tokenizer.get_vocab().values()) + 1
        model = SidecarBackbone(vocab_size, tokenizer.eos_token_id)
        ple = model.decoder.layers[1].ple
        layout = PLELayout(tuple(8 * i for i in range(16)), (8,) * 16)
        adapter = NativePLEAdapter(ple, layout)
        capture = CaptureStub(model)
        clean_scope = SimpleNamespace(
            ple_module=ple,
            _bound=SimpleNamespace(get=lambda: None),
            run=lambda call, **kwargs: call(),
        )
        clean_binding = Qwen38ModelBinding(model, clean_scope)
        tok_sha = json.loads((Path(prepared) / 'prepared.json').read_bytes())['tokenizer']['identity_sha256']
        identity = {
            'model': {'tokenizer_sha256': tok_sha, 'revision': 'cpu-sidecar-fixture'},
            'prepared_sha256': digest(Path(prepared) / 'prepared.json'),
            'sources': {'runtime': '1' * 64, 'adapter': '2' * 64, 'binding': '3' * 64, 'capture': '4' * 64},
        }
        super().__init__(
            model, adapter, tokenizer, DistributedTopology(), torch.device('cpu'), 4096,
            identity, capture, clean_binding, lambda: None,
        )
        self.eos_token_id = tokenizer.eos_token_id

    def _backend(self, *, bridge=None, inference_only=False, expert_fallback=False):
        if self.module is None:
            raise ValueError('training and inference require a completed native calibration')
        self.assert_online_policy()
        scope = ObservableReadScope(self.adapter, self.module.fusion)
        binding = Qwen38ModelBinding(self.model, scope)
        provider = None
        if expert_fallback:
            if self.expert_spec is None:
                raise ValueError('expert inference requires native DEV threshold evidence')
            provider = calibration._validate_expert_spec(self, self.expert_spec)
            provider.bind(binding, self.adapter)
        lookup = FrozenInputSuccessorLookup(
            self.model.embedding.word_embeddings, vocab_size=self.module.writer.vocab_size,
        )
        return NativeTrainingBackend(
            adapter=self.adapter,
            output_layer=self.model.output_layer,
            writer=self.module.writer,
            feature_producer=self.module.features,
            policy=self.policy,
            prior_probabilities=self.priors.priors,
            prior_contract_sha256=self.priors.sha256,
            framing=source_framing(self.tokenizer),
            source_forward=binding.source_forward,
            query_forward=binding.query_forward,
            fusion_identity='sidecar_cpu_test_readout',
            execution_topology='single_process',
            bridge=bridge,
            caps_provider=self.caps_provider,
            source_observer=SourceObserver(self.capture, lookup),
            read_scope=scope,
            expert_provider=provider,
            inference_only=inference_only,
            topology=self.topology,
        )

    def close(self):
        if self.priors is not None:
            self.priors.close()
        self.adapter.close()


def _bundle_with_heldout_dev_questions():
    bundle = fixture_bundle()
    train_worlds = []
    families = ('babi_qa1', 'controlled_relation_time', 'hotpotqa')
    for idx in range(16):
        wid = f'train-full-{idx}'
        block_text = chr(65 + (idx % 20)) * 140
        train_worlds.append({
            'id': wid,
            'group_id': wid + '-group',
            'split': 'train',
            'family': families[idx % 3],
            'blocks': [block_text, 'extra ' + chr(97 + (idx % 20)) * 10],
            'questions': [{
                'id': wid + '-q0',
                'question': 'Where is it?',
                'answer': 'here',
                'needs_recall': True,
                'recall': [block_text],
                'kind': 'memory',
            }],
        })
    refs = [{'world_id': w['id'], 'question_id': w['questions'][0]['id']} for w in train_worlds]
    val_worlds = [w for w in bundle['worlds'] if w['split'] == 'val']
    # Rebuild validation_plan BEFORE adding extra non-plan DEV questions, then update world_sha256.
    for idx, world in enumerate(val_worlds):
        first_block = f'alpha fact {idx} ' + ('x' * 130)
        second_block = f'beta fact {idx} target'
        world['blocks'] = [first_block, second_block]
        world['questions'][0]['recall'] = [second_block]
        # Add held-out non-evaluation questions inside the same val world (matching real corpus structure).
        world['questions'].append({
            'id': f"{world['id']}-dev-mem",
            'question': f'Locate beta item {idx}?',
            'answer': 'target',
            'needs_recall': True,
            'recall': [second_block],
            'support_block_indices': [1],
            'kind': 'memory',
        })
        world['questions'].append({
            'id': f"{world['id']}-dev-mem-recall-only",
            'question': f'Locate long alpha {idx}?',
            'answer': 'alpha',
            'needs_recall': True,
            'recall': [first_block],
            'kind': 'memory',
        })
        world['questions'].append({
            'id': f"{world['id']}-dev-absent",
            'question': f'Unknown property {idx}?',
            'answer': 'unknown',
            'needs_recall': False,
            'kind': 'absent',
        })
    val_plan = {
        'items': [{
            'id': w['id'] + '-item',
            'world_id': w['id'],
            'question_id': w['questions'][0]['id'],
            'world_sha256': prep.canonical(w),
            'question_sha256': prep.canonical(w['questions'][0]),
        } for w in val_worlds],
    }
    drift_plan = {'worlds': [{'world_id': w['id'], 'world_sha256': prep.canonical(w)} for w in val_worlds]}
    test_worlds = [w for w in bundle['worlds'] if w['split'] == 'test']
    return {
        **bundle,
        'worlds': train_worlds + val_worlds + test_worlds,
        'qa_entries': [{'questions': refs[i:i + 4]} for i in range(0, 16, 4)],
        'validation_plan': val_plan,
        'drift_plan': drift_plan,
    }


def test_prepare_expert_dev_excludes_eval_items_maps_multichunk_spans_and_subsamples(tmp_path, monkeypatch):
    bundle = _bundle_with_heldout_dev_questions()
    monkeypatch.setattr(prep, 'read_frozen_bundle', lambda cfg: bundle)
    monkeypatch.setattr(expert_dev, 'read_frozen_bundle', lambda cfg: bundle)
    tokenizer = NativeTokenizer()
    prepared_dir = tmp_path / 'prepared_b1'
    prep.prepare({'planned_endpoint_updates': 9, 'qa_trajectories_per_update': 1}, prepared_dir, tokenizer=tokenizer)

    dev_full = tmp_path / 'expert_dev_full.json'
    payload = expert_dev.prepare_expert_dev(
        {'prepared': str(prepared_dir)}, dev_full, tokenizer=tokenizer,
    )
    assert payload['split'] == 'dev'
    assert payload['summary']['eligible_records'] == 48
    assert payload['summary']['selected_records'] == 48
    assert payload['summary']['counts_by_kind'] == {'absent': 16, 'memory': 32}

    val_eval_pairs = {(r['world_id'], r['question_id']) for r in prep.load_evaluation_records(prepared_dir, 'val')}
    dev_pairs = {(r['world_id'], r['question_id']) for r in payload['records']}
    assert not (val_eval_pairs & dev_pairs)

    # Multi-chunk raw block 0 (>128 tokens) maps across both chunks 0 and 1; raw block 1 maps to chunk 2.
    recall_only = next(r for r in payload['records'] if r['question_id'].endswith('-dev-mem-recall-only'))
    assert len(recall_only['source_blocks']) == 3
    assert {pair[0] for pair in recall_only['supported_source_positions']} == {0, 1}
    explicit_mem = next(r for r in payload['records'] if r['question_id'].endswith('-dev-mem'))
    assert {pair[0] for pair in explicit_mem['supported_source_positions']} == {2}
    absent_rec = next(r for r in payload['records'] if r['kind'] == 'absent')
    assert absent_rec['supported_source_positions'] == []

    # Stratified max_records is deterministic and preserves immutable file guarantees.
    dev_sub = tmp_path / 'expert_dev_12.json'
    sub1 = expert_dev.prepare_expert_dev(
        {'prepared': str(prepared_dir)}, dev_sub, tokenizer=tokenizer, max_records=12,
    )
    sub2 = expert_dev.prepare_expert_dev(
        {'prepared': str(prepared_dir)}, dev_sub, tokenizer=tokenizer, max_records=12,
    )
    assert sub1 == sub2
    assert sub1['summary']['counts_by_kind'] == {'absent': 4, 'memory': 8}
    with pytest.raises(ValueError, match='immutable'):
        expert_dev.prepare_expert_dev(
            {'prepared': str(prepared_dir)}, dev_sub, tokenizer=tokenizer, max_records=6,
        )

    # External DEV worlds leaking a TRAIN or TEST group must fail closed.
    leaked_file = tmp_path / 'leaked_dev.jsonl'
    train_group = bundle['worlds'][0]['group_id']
    leaked_file.write_text(json.dumps({
        'id': 'ext-dev-0',
        'group_id': train_group,
        'split': 'dev',
        'family': 'babi_qa1',
        'blocks': ['clean fact'],
        'questions': [{
            'id': 'q0', 'question': 'What?', 'answer': 'clean',
            'needs_recall': True, 'support_block_indices': [0], 'kind': 'memory',
        }],
    }) + '\n', encoding='utf8')
    with pytest.raises(ValueError, match='leaks TRAIN or TEST'):
        expert_dev.prepare_expert_dev(
            {'prepared': str(prepared_dir)}, tmp_path / 'bad_dev.json',
            tokenizer=tokenizer, dev_worlds=leaked_file,
        )

    # Changed chat_template with identical vocabulary and EOS must fail closed.
    bad_template_tok = NativeTokenizer()
    bad_template_tok.chat_template = 'changed-chat-template'
    with pytest.raises(ValueError, match='chat_template'):
        expert_dev.prepare_expert_dev(
            {'prepared': str(prepared_dir)}, tmp_path / 'bad_template_dev.json',
            tokenizer=bad_template_tok,
        )

    # Changed tokenizer_config.json SHA256 with identical in-memory chat_template must also fail closed.
    tok_dir_a = tmp_path / 'tok_a'
    tok_dir_b = tmp_path / 'tok_b'
    tok_dir_a.mkdir()
    tok_dir_b.mkdir()
    for folder, cfg_bytes in ((tok_dir_a, b'{"chat_template":"a"}'), (tok_dir_b, b'{"chat_template":"b"}')):
        (folder / 'tokenizer.json').write_bytes(b'{"vocab":{}}')
        (folder / 'tokenizer_config.json').write_bytes(cfg_bytes)
    prepared_with_files = tmp_path / 'prepared_tok_files'
    prep.prepare(
        {'planned_endpoint_updates': 9, 'qa_trajectories_per_update': 1, 'tokenizer_path': str(tok_dir_a)},
        prepared_with_files, tokenizer=tokenizer,
    )
    with pytest.raises(ValueError, match='tokenizer_config.json'):
        expert_dev.prepare_expert_dev(
            {'prepared': str(prepared_with_files), 'tokenizer_path': str(tok_dir_b)},
            tmp_path / 'bad_tok_cfg_dev.json', tokenizer=tokenizer,
        )


def test_sidecar_expert_calibration_reuse_preserves_base_calibration_and_checkpoint_identity(tmp_path, monkeypatch):
    bundle = _bundle_with_heldout_dev_questions()
    monkeypatch.setattr(prep, 'read_frozen_bundle', lambda cfg: bundle)
    monkeypatch.setattr(expert_dev, 'read_frozen_bundle', lambda cfg: bundle)
    monkeypatch.setattr(calibration, '_peers', lambda value: [value] * 4)
    tokenizer = NativeTokenizer()

    # 1. Prepare B=1 (calibration corpus) and B=2 (reseated formal training corpus).
    prepared_b1 = tmp_path / 'prepared_b1'
    prepared_b2 = tmp_path / 'prepared_b2'
    prep.prepare({'planned_endpoint_updates': 9, 'qa_trajectories_per_update': 1}, prepared_b1, tokenizer=tokenizer)
    prep.prepare({'planned_endpoint_updates': 5, 'qa_trajectories_per_update': 2}, prepared_b2, tokenizer=tokenizer)

    # 2. Run initial measurement calibration on B=1 WITHOUT expert_dev ("expert": false).
    cal_dir = tmp_path / 'calibration_base'
    rt_cal = SidecarRuntime(prepared_b1, tokenizer)
    rank_blocks = [
        tuple(tuple(b) for b in calibration.training_blocks(prep.load_prepared(prepared_b1, r).data))
        for r in range(4)
    ]

    def peer_gather(value):
        if isinstance(value, dict) and set(value) == {'error', 'blocks'} and value['error'] is None:
            size = len(value['blocks'])
            result = [value]
            for r in range(1, 4):
                items = []
                for b in rank_blocks[r][:size]:
                    ids, obs = rt_cal.capture_addresses(b)
                    items.append((b, calibration._address_packet(ids, obs)))
                while len(items) < size:
                    items.append(None)
                result.append({'error': None, 'blocks': items})
            return result
        return [value] * 4

    monkeypatch.setattr(calibration, '_peers', peer_gather)
    try:
        cal_manifest = calibration.calibrate(
            {**MEASUREMENTS, 'budget': None, 'native_state_cap': None},
            cal_dir, prepared_b1, runtime=rt_cal,
        )
    finally:
        rt_cal.close()
    monkeypatch.setattr(calibration, '_peers', lambda value: [value] * 4)
    assert cal_manifest['expert'] is False
    assert not (cal_dir / 'expert.pt').exists()
    cal_snapshot = {
        str(p.relative_to(cal_dir)): p.read_bytes()
        for p in sorted(cal_dir.rglob('*')) if p.is_file()
    }

    # 3. Build isolated expert DEV JSON on B=2.
    dev_json = tmp_path / 'expert_dev.json'
    expert_dev.prepare_expert_dev(
        {'prepared': str(prepared_b2)}, dev_json, tokenizer=tokenizer, max_records=2,
    )

    # 4. Simulate the bound runtime identity of a formal B=2 run trained against cal_dir (expert=False).
    run_cfg = {
        **MEASUREMENTS,
        **POLICY,
        'prepared': str(prepared_b2),
        'calibration_prepared': str(prepared_b1),
        'calibration': str(cal_dir),
        'allow_calibration_reuse': True,
        'expert_top_k': 2,
        'expert_dev': str(dev_json),
    }
    rt_train = SidecarRuntime(prepared_b2, tokenizer)
    try:
        calibration.bind_calibration(rt_train, run_cfg, cal_dir)
        expected_checkpoint_runtime_identity = json.loads(json.dumps(rt_train.identity))
        assert rt_train.expert_spec is None
    finally:
        rt_train.close()

    # Refuses to write inside the immutable base calibration directory.
    with pytest.raises(ValueError, match='disjoint'):
        calibration.calibrate_expert_sidecar(
            run_cfg, cal_dir / 'nested_sidecar',
            prepared=prepared_b2, calibration=cal_dir,
        )

    # 5. Calibrate sidecar expert.pt using allow_calibration_reuse=True across B=1 -> B=2!
    sidecar_dir = tmp_path / 'expert_sidecar'
    rt_sidecar = SidecarRuntime(prepared_b2, tokenizer)
    try:
        calibration.bind_calibration(rt_sidecar, run_cfg, cal_dir)
        sidecar_manifest = calibration.calibrate_expert_sidecar(
            run_cfg, sidecar_dir,
            prepared=prepared_b2, calibration=cal_dir, runtime=rt_sidecar,
        )
    finally:
        rt_sidecar.close()

    assert sidecar_manifest['status'] == 'complete'
    assert sidecar_manifest['base_calibration_sha256'] == cal_manifest['identity_sha256']
    assert sidecar_manifest['threshold_origin'] == 'native_dev_zero_observed_unsupported'
    assert (sidecar_dir / 'expert.pt').is_file()
    assert (sidecar_dir / 'expert_calibration.json').is_file()
    # Base calibration directory must remain 100% untouched byte-for-byte!
    after_snapshot = {
        str(p.relative_to(cal_dir)): p.read_bytes()
        for p in sorted(cal_dir.rglob('*')) if p.is_file()
    }
    assert after_snapshot == cal_snapshot

    # Bare expert.pt without sibling expert_calibration.json must be rejected.
    bare_renamed = tmp_path / 'bare_copy.pt'
    bare_renamed.write_bytes((sidecar_dir / 'expert.pt').read_bytes())
    bare_dir = tmp_path / 'bare_dir'
    bare_dir.mkdir()
    (bare_dir / 'expert.pt').write_bytes((sidecar_dir / 'expert.pt').read_bytes())

    # 6. Bind sidecar expert.pt on a fresh B=2 evaluation runtime: runtime.identity MUST match
    #    expected_checkpoint_runtime_identity bit-for-bit, and VAL + drift + borrow telemetry must run!
    rt_eval = SidecarRuntime(prepared_b2, tokenizer)
    try:
        calibration.bind_calibration(rt_eval, run_cfg, cal_dir)
        assert rt_eval.identity == expected_checkpoint_runtime_identity
        for invalid_spec in (bare_renamed, bare_dir, bare_dir / 'expert.pt'):
            with pytest.raises(ValueError, match='expert_calibration.json'):
                calibration.bind_expert_spec(rt_eval, invalid_spec, calibration=cal_dir)
        assert rt_eval.expert_spec is None

        receipt = calibration.bind_expert_spec(rt_eval, sidecar_dir / 'expert.pt', calibration=cal_dir)
        assert receipt == calibration.bind_expert_spec(rt_eval, sidecar_dir, calibration=cal_dir)
        assert receipt['expert_pt_sha256'] == sidecar_manifest['files']['expert.pt']
        assert receipt['sidecar_calibration_sha256'] == sidecar_manifest['identity_sha256']
        assert receipt['base_calibration_sha256'] == cal_manifest['identity_sha256']
        assert rt_eval.identity == expected_checkpoint_runtime_identity
        assert rt_eval.expert_spec is not None

        val_records = prep.load_evaluation_records(prepared_b2, 'val')[:3]
        with pytest.raises(ValueError, match='expert_fallback=True'):
            evaluation.evaluate_records(
                rt_eval, val_records, split='val', expert_fallback=False,
                batch_size=2, expert_receipt=receipt,
            )
        rows_off, summary_off = evaluation.evaluate_records(
            rt_eval, val_records, split='val', expert_fallback=False, batch_size=2,
        )
        assert 'expert_reads' not in summary_off and all('expert_reads' not in r for r in rows_off)
        assert 'expert_calibration' not in summary_off

        rows_on, summary_on = evaluation.evaluate_records(
            rt_eval, val_records, split='val', expert_fallback=True, batch_size=2,
        )
        assert summary_on['expert_calibration'] == receipt
        assert 'expert_reads' in summary_on
        agg = summary_on['expert_reads']
        for row in rows_on:
            info = row['expert_reads']
            expected_tokens = row['generation']['prompt_tokens'] + row['generation']['generated_tokens']
            assert info['trajectory_tokens'] == expected_tokens
            # 16 native heads + 1 unigram = 17 addressed reads per deduplicated trajectory token!
            assert info['query_reads'] == 17 * expected_tokens
            assert info['by_bank']['native']['query_reads'] == 16 * expected_tokens
            assert info['by_bank']['unigram']['query_reads'] == expected_tokens
            assert info['exact_hits'] + info['exact_misses'] == info['query_reads']
            assert info['borrowed'] + info['rejected_misses'] == info['exact_misses']
            assert info['support_label_known'] is True
            assert info['supported_write_blocks'] == [2]
            assert info['determinate_borrows'] == info['borrowed']
            assert info['indeterminate_borrows'] == 0
        assert agg['query_reads'] == sum(r['expert_reads']['query_reads'] for r in rows_on)
        assert agg['memory_questions_support_proxy']['label_known_questions'] == 3

        # Drift with sidecar expert_fallback=True also runs cleanly without mutating parameters.
        drift_rows = prep.load_drift_records(prepared_b2)[:1]
        d_rows, d_summary = drift.evaluate_drift_records(rt_eval, drift_rows, expert_fallback=True)
        assert len(d_rows) == 16 and d_summary['expert_fallback'] is True
        assert d_summary['expert_calibration'] == receipt

        # Reject mismatched online policy on bind_expert_spec!
        rt_wrong_policy = SidecarRuntime(prepared_b2, tokenizer)
        try:
            calibration.bind_calibration(
                rt_wrong_policy, {**run_cfg, 'budget': 99.0}, cal_dir,
            )
            with pytest.raises(ValueError, match='online policy differs'):
                calibration.bind_expert_spec(rt_wrong_policy, sidecar_dir, calibration=cal_dir)
        finally:
            rt_wrong_policy.close()
    finally:
        rt_eval.close()


def test_cli_wires_prepare_expert_dev_calibrate_expert_and_sidecar_evaluation(tmp_path, monkeypatch):
    cfg_path = tmp_path / 'config.json'
    run_dir = tmp_path / 'run'
    run_dir.mkdir()
    base_cfg = {
        **MEASUREMENTS,
        **POLICY,
        'planned_endpoint_updates': 5,
        'qa_trajectories_per_update': 2,
        'eval_batch_size': 2,
        'prepared': str(tmp_path / 'prepared'),
        'calibration_prepared': str(tmp_path / 'cal_prepared'),
        'calibration': str(tmp_path / 'calibration'),
        'allow_calibration_reuse': True,
    }
    cfg_path.write_text(json.dumps(base_cfg), encoding='utf8')
    (run_dir / 'config.json').write_text(json.dumps(base_cfg), encoding='utf8')
    (run_dir / 'final.pt').write_bytes(b'placeholder')

    # Passing --expert-spec without --expert-fallback must fail before loading any runtime!
    with pytest.raises(ValueError, match='--expert-spec requires --expert-fallback'):
        cli.main([
            'evaluate', '--run', str(run_dir),
            '--expert-spec', str(tmp_path / 'sidecar'),
            '--out', str(tmp_path / 'bad_eval'),
        ])

    calls = []
    monkeypatch.setattr(
        expert_dev, 'prepare_expert_dev',
        lambda cfg, out, **kw: calls.append(('prepare-expert-dev', out, kw['max_records'])) or {'ok': True},
    )
    assert cli.main([
        'prepare-expert-dev', '--config', str(cfg_path),
        '--max-records', '16', '--out', str(tmp_path / 'dev.json'),
    ]) == {'ok': True}
    assert calls[-1] == ('prepare-expert-dev', str(tmp_path / 'dev.json'), 16)

    monkeypatch.setattr(
        calibration, 'calibrate_expert_sidecar',
        lambda cfg, out, **kw: calls.append((
            'calibrate-expert', out, cfg['expert_top_k'], cfg['expert_dev'], kw['run'],
        )) or {'sidecar': True},
    )
    assert cli.main([
        'calibrate-expert', '--run', str(run_dir),
        '--expert-dev', str(tmp_path / 'dev.json'),
        '--expert-top-k', '16',
        '--out', str(tmp_path / 'sidecar'),
    ]) == {'sidecar': True}
    assert calls[-1] == (
        'calibrate-expert', str(tmp_path / 'sidecar'), 16,
        str((tmp_path / 'dev.json').resolve()), str(run_dir),
    )

    events = []

    @contextmanager
    def fake_build_runtime(config, prepared=None, calibration=None):
        rt = SimpleNamespace(identity={'immutable': True}, expert_spec=None)
        events.append(('build_runtime', dict(rt.identity)))
        yield rt

    fake_receipt = {
        'source': 'sidecar',
        'sidecar_calibration_sha256': '1' * 64,
        'sidecar_manifest_sha256': '2' * 64,
        'base_calibration_sha256': '3' * 64,
        'pool_contract_sha256': '4' * 64,
        'train_blocks_sha256': '5' * 64,
        'expert_pt_sha256': '6' * 64,
        'provider_identity_sha256': '7' * 64,
        'threshold_identity_sha256': '8' * 64,
        'threshold_origin': 'native_dev_zero_observed_unsupported',
        'min_overlap': 3,
        'maximum_overlap': 4,
        'checkpoint': None,
    }

    def fake_bind_expert_spec(runtime, spec_path, *, calibration=None):
        events.append(('bind_expert_spec', spec_path, calibration, dict(runtime.identity)))
        runtime.expert_spec = {'bound': True}
        return dict(fake_receipt)

    def fake_load_ckpt(runtime, checkpoint, prepared, *, run=None, split='test'):
        # Verify runtime.identity is still untouched when load_evaluation_checkpoint runs!
        assert runtime.identity == {'immutable': True}
        assert runtime.expert_spec == {'bound': True}
        events.append(('load_ckpt', split))
        return {'completed_updates': 5, 'planned_endpoint_updates': 5, 'is_planned_endpoint': True}

    monkeypatch.setattr('looped_delta_ngram.qwen38.mean_slot.runtime.build_runtime', fake_build_runtime)
    monkeypatch.setattr(calibration, 'bind_expert_spec', fake_bind_expert_spec)
    monkeypatch.setattr(training, 'load_evaluation_checkpoint', fake_load_ckpt)
    monkeypatch.setattr(prep, 'load_evaluation_records', lambda p, s: ['val-rows'])
    monkeypatch.setattr(prep, 'load_drift_records', lambda p: ['drift-rows'])
    monkeypatch.setattr(
        evaluation, 'evaluate',
        lambda rt, recs, out, **kw: events.append((
            'evaluate', kw['expert_fallback'], kw['batch_size'], kw['expert_receipt'],
        )) or {'eval': True},
    )
    monkeypatch.setattr(
        drift, 'evaluate_drift',
        lambda rt, recs, out, **kw: events.append((
            'drift', kw['expert_fallback'], kw['expert_receipt'],
        )) or {'drift': True},
    )

    assert cli.main([
        'evaluate', '--run', str(run_dir), '--split', 'val',
        '--expert-fallback', '--expert-spec', str(tmp_path / 'sidecar'),
        '--out', str(tmp_path / 'val_out'),
    ]) == {'eval': True}
    assert cli.main([
        'evaluate-drift', '--run', str(run_dir),
        '--expert-fallback', '--expert-spec', str(tmp_path / 'sidecar'),
        '--out', str(tmp_path / 'drift_out'),
    ]) == {'drift': True}
    assert [e[0] for e in events] == [
        'build_runtime', 'bind_expert_spec', 'load_ckpt', 'evaluate',
        'build_runtime', 'bind_expert_spec', 'load_ckpt', 'drift',
    ]
    assert events[3][3] == fake_receipt
    assert events[7][2] == fake_receipt


def test_formal_evaluate_and_drift_publish_sidecar_provenance_to_summary_and_protocol(tmp_path, monkeypatch):
    from native_collective_fixture import CollectiveRuntime, drift_records, validation_records

    receipt = {
        'source': 'sidecar',
        'sidecar_calibration_sha256': '1' * 64,
        'sidecar_manifest_sha256': '2' * 64,
        'base_calibration_sha256': '3' * 64,
        'pool_contract_sha256': '4' * 64,
        'train_blocks_sha256': '5' * 64,
        'expert_pt_sha256': '6' * 64,
        'provider_identity_sha256': '7' * 64,
        'threshold_identity_sha256': '8' * 64,
        'threshold_origin': 'native_dev_zero_observed_unsupported',
        'min_overlap': 2,
        'maximum_overlap': 4,
        'checkpoint': None,
    }
    rt = CollectiveRuntime()
    monkeypatch.setattr('torch.distributed.all_reduce', lambda *a, **k: None)
    monkeypatch.setattr(evaluation, 'collective_info', lambda runtime: (0, 4, None))
    monkeypatch.setattr(drift, 'collective_info', lambda runtime: (0, 4, None))
    monkeypatch.setattr(
        evaluation, '_ordered_rows',
        lambda runtime, local, records: [
            next(row for row in local if row['id'] == rec['id']) for rec in records
        ],
    )
    monkeypatch.setattr(evaluation, 'gather_objects', lambda runtime, value: [value] * 4)
    monkeypatch.setattr(drift, 'gather_objects', lambda runtime, value: [value, [], [], []])
    try:
        # Simulate single-rank execution covering all seats so formal 320 / 16-world checks pass fast.
        monkeypatch.setattr(
            evaluation, 'bucket_seats',
            lambda records, seats=4: [
                {'source_blocks': 1, 'indices': [i] * seats, 'real_seats': 1}
                for i in range(len(records))
            ],
        )
        monkeypatch.setattr(
            drift, 'bucket_seats',
            lambda records, seats=4: [
                {'source_blocks': len(rec['source_blocks']), 'indices': [i] * seats, 'real_seats': 1}
                for i, rec in enumerate(records)
            ],
        )
        qa_out = tmp_path / 'formal_qa'
        qa_summary = evaluation.evaluate(
            rt, validation_records(), qa_out,
            split='val', expert_fallback=True, expert_receipt=receipt,
        )
        assert qa_summary['expert_calibration'] == receipt
        assert json.loads((qa_out / 'summary.json').read_text(encoding='utf8'))['expert_calibration'] == receipt
        assert json.loads((qa_out / 'protocol.json').read_text(encoding='utf8'))['expert_calibration'] == receipt

        drift_out = tmp_path / 'formal_drift'
        drift_summary = drift.evaluate_drift(
            rt, drift_records(), drift_out,
            expert_fallback=True, expert_receipt=receipt,
        )
        assert drift_summary['expert_calibration'] == receipt
        assert json.loads((drift_out / 'summary.json').read_text(encoding='utf8'))['expert_calibration'] == receipt
        assert json.loads((drift_out / 'protocol.json').read_text(encoding='utf8'))['expert_calibration'] == receipt
    finally:
        rt.close()
