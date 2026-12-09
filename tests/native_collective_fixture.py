"""Small native-interface PLE/MoE fixture with real collective participation.

The production model binding, adapter, source encoder, two-bank writer,
online memory and training backend are used directly. The frozen backbone
and attention/source features are intentionally small deterministic fixtures;
the fixture read scope uses linear PLE residuals rather than claiming native
GPU split-precision kernels. No numerical production component is replaced.
"""
from contextlib import contextmanager
from dataclasses import asdict
from types import SimpleNamespace

import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F

from looped_delta_ngram.qwen38.mean_slot.adapter import NativePLEAdapter
from looped_delta_ngram.qwen38.mean_slot.backend import NativeTrainingBackend, SourceFraming
from looped_delta_ngram.qwen38.mean_slot.data import FrozenTokenizedData, StreamRecipe, TokenizedQA, TokenizedRaw, TokenizedUpdateStream
from looped_delta_ngram.qwen38.mean_slot.distributed import DistributedTopology
from looped_delta_ngram.qwen38.mean_slot.expert_code import ExpertCodeConfig, FrozenRouterCodeProvider, select_expert_rows
from looped_delta_ngram.qwen38.mean_slot.fusion import ScopedUnigramFusion, UnigramFusionConfig, UnigramResidualFusion
from looped_delta_ngram.qwen38.mean_slot.layout import PLELayout
from looped_delta_ngram.qwen38.mean_slot.model_binding import Qwen38ModelBinding
from looped_delta_ngram.qwen38.mean_slot.online import OnlinePolicy, BudgetPopulation
from looped_delta_ngram.qwen38.mean_slot.runner import TrainingSession
from looped_delta_ngram.qwen38.mean_slot.source_observer import FrozenInputSuccessorLookup, SourceObserver
from looped_delta_ngram.qwen38.mean_slot.state import StateCapConfig, StateCapPolicy
from looped_delta_ngram.qwen38.mean_slot.successor import SuccessorConfig
from looped_delta_ngram.qwen38.mean_slot.writer import TwoBankWriter, BankWriterConfig, WriterFeatures


class NativeCollective(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value, statistics, enabled):
        ctx.statistics, ctx.enabled = statistics, enabled
        statistics['forwards'] += 1
        if enabled:
            dist.all_reduce(value.new_zeros(()))
        return value * 1.001

    @staticmethod
    def backward(ctx, gradient):
        ctx.statistics['backwards'] += 1
        if ctx.enabled:
            dist.all_reduce(gradient.new_zeros(()))
        return gradient * 1.001, None, None


class NativeTable(nn.Module):
    def __init__(self):
        super().__init__()
        self.cpu_offload, self.ngram_size, self.heads_per_ngram = False, 3, 8
        self.register_buffer('ngram_heads_offsets', torch.arange(16) * 4)
        self.register_buffer('ngram_heads_vocab_sizes', torch.full((16,), 4))
        self.ngram_embedding = nn.Embedding(64, 160)

    def forward(self, ids):
        rows = ids[..., None].remainder(4) + self.ngram_heads_offsets
        return self.ngram_embedding(rows).flatten(-2)


class NativePLE(nn.Module):
    hidden_size, hc_count = 2560, 4

    def __init__(self):
        super().__init__()
        self.ple_embedding = NativeTable()

    def compute(self, hidden_states, input_ids):
        return self.ple_embedding(input_ids).repeat(1, 1, 4) * .03 + hidden_states * .01

    def forward(self, hidden_states, input_ids):
        return self.compute(hidden_states.transpose(0, 1), input_ids).transpose(0, 1).contiguous()


class NativeLayer(nn.Module):
    def __init__(self, number):
        super().__init__()
        self.layer_number = number
        self.ple = NativePLE() if number == 2 else None


class NativeHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.projection = nn.Linear(8, 16, bias=False)

    def forward(self, hidden_states):
        return self.projection(hidden_states[..., :8])


class NativeMoE(nn.Module):
    def __init__(self, statistics, collectives):
        super().__init__()
        self.router = nn.Linear(4, 4, bias=False)
        self.statistics, self.collectives = statistics, collectives

    def forward(self, hidden):
        scores = self.router(hidden[..., :4])
        chosen = torch.topk(scores, 2, dim=-1, sorted=True).values.mean(-1, keepdim=True)
        return NativeCollective.apply(hidden * (1 + .001 * chosen.tanh()), self.statistics, self.collectives)


class NativeModel(nn.Module):
    def __init__(self, *, expert_parallel_size, collectives):
        super().__init__()
        self.config = SimpleNamespace(tensor_model_parallel_size=1, pipeline_model_parallel_size=1,
            context_parallel_size=1, expert_model_parallel_size=expert_parallel_size,
            expert_tensor_parallel_size=1, sequence_parallel=False, hidden_size=2560, hc_count=4,
            ple_layer_ids=[2], task_type='causal_lm', recompute_granularity=None,
            recompute_method=None, mtp_num_layers=None)
        self.pre_process = self.post_process = True
        self.mtp_process = False
        self.embedding = nn.Module()
        self.embedding.word_embeddings = nn.Embedding(16, 2560)
        self.decoder = nn.Module()
        self.decoder.layers = nn.ModuleList([NativeLayer(1), NativeLayer(2)])
        self.statistics = dict(forwards=0, backwards=0, source=0, query=0, logits=0, expert=0)
        self.moe = NativeMoE(self.statistics, collectives)
        self.output_layer = NativeHead()
        self.capture = None
        self.phase = 'logits'

    def forward(self, input_ids, position_ids, attention_mask, labels):
        batch, length = input_ids.shape
        expected_positions = torch.arange(length, device=input_ids.device, dtype=torch.long).unsqueeze(0).expand(batch, length)
        assert batch >= 1 and torch.equal(position_ids, expected_positions)
        self.statistics[self.phase] += 1
        hidden = self.embedding.word_embeddings(input_ids).repeat(1, 1, 4).transpose(0, 1)
        hidden = hidden + self.decoder.layers[1].ple(hidden, input_ids)
        hidden = hidden.reshape(*hidden.shape[:2], 4, 2560).mean(2)
        if self.capture is not None and self.capture.active:
            allowed = (~attention_mask[:, 0]).float()
            self.capture.value = allowed / allowed.sum(-1, keepdim=True)
        # A native collective sits before the source encoder's head boundary,
        # and its autograd callback participates in every query backward.
        hidden = self.moe(hidden)
        logits = self.output_layer(hidden).transpose(0, 1).contiguous()
        if labels is not None:
            return F.cross_entropy(logits.flatten(0, 1), labels.flatten(), ignore_index=-100,
                                   reduction='none').reshape_as(labels)
        bias = None
        for lane in range(batch):
            marker = int(input_ids[lane, 0])
            if marker in (8, 9, 10, 11):
                stop = {8: 2, 9: 5, 10: 9, 11: None}[marker]
                if bias is None:
                    bias = torch.zeros_like(logits)
                for step in range(length):
                    chosen = 0 if step == stop else 1 + (marker + step) % 4
                    bias[lane, step, chosen] = 100.
        if bias is not None:
            logits = logits + bias
        return logits


class Features(nn.Module):
    def __init__(self):
        super().__init__()
        self.gain = nn.Parameter(torch.tensor([.2, .3, .4, .5]))

    def forward(self, hidden, mask, *, summed_attention):
        assert summed_attention.shape == (hidden.shape[0], hidden.shape[1], hidden.shape[1])
        return WriterFeatures(hidden[..., :4].float() * self.gain, mask)


class Addons(nn.Module):
    readout_mode = 'mean_slot'

    def __init__(self):
        super().__init__()
        self.features = Features()
        native = BankWriterConfig(4, 4, .02, .001, 0., 'none', target_parameterization='base_plus_residual')
        unigram = BankWriterConfig(4, 4, .02, .001, 0., 'none')
        self.writer = TwoBankWriter(feature_dim=4, native_head_dim=2, unigram_head_dim=2,
            vocab_size=16, native=native, unigram=unigram,
            successor=SuccessorConfig('input_embedding', unigram_direct_bypass=True))
        self.fusion = UnigramResidualFusion(UnigramFusionConfig('broadcast', 'fixed', (1., 1., 1., 1.), None, 'float32'))

    def contract(self):
        return dict(schema='native_collective_fixture_addons', readout='mean_slot',
                    trainable_parameters=sum(parameter.numel() for parameter in self.parameters()))


class AttentionCapture:
    def __init__(self, model):
        self.model, self.active, self.value = model, False, None
        model.capture = self

    def begin(self):
        assert not self.active
        self.active, self.value = True, None

    def end(self):
        assert self.active and self.value is not None
        self.active = False
        return self.value

    def abort(self):
        self.active, self.value = False, None


class ReadScope(ScopedUnigramFusion):
    readout_mode = 'mean_slot'

    def __init__(self, adapter, fusion):
        super().__init__(adapter.ple_layer, fusion)
        self.adapter, self.bound = adapter, None

    def contract(self):
        return dict(schema='native_collective_fixture_readout', readout='mean_slot')

    @contextmanager
    def bind(self, frame, view, *, expert_index=None, expert_codes=None, native_state_cap=None):
        assert self.bound is None
        if expert_index is not None:
            assert frame.labels is not None or frame.inference_only
        self.bound = (frame, view, expert_index, expert_codes)
        try:
            yield
        finally:
            self.bound = None

    def run(self, model_call, *, unigram, valid_mask):
        frame, view, expert, codes = self.bound
        ids = frame.input_ids
        lane_owners = torch.tensor(frame.lane_owners, dtype=torch.long, device=ids.device)
        def read(name, row_ids):
            rows, masks = getattr(view, name + '_rows'), getattr(view, name + '_masks')
            shape, flat = row_ids.shape, row_ids.flatten()
            heads = 1 if row_ids.ndim == 2 else row_ids.shape[2]
            owners = lane_owners[:, None, None].expand(ids.shape[0], ids.shape[1], heads).reshape(-1)
            if expert is not None:
                token_codes = codes[:, :, None].expand(-1, -1, heads, -1, -1).reshape(len(flat), *codes.shape[-2:])
                flat, _ = select_expert_rows(expert, name, view, owners, flat, token_codes,
                    layout=self.adapter.layout if name == 'native' else None)
            base = torch.zeros(len(flat), rows.width, device=ids.device)
            if not len(rows):
                return base.reshape(*shape, rows.width)
            positions = rows._positions(rows._queries(owners, flat))
            indices = positions.clamp_min(0)
            value = torch.where((positions >= 0)[:, None], masks[indices, None] * rows.delta[indices], 0.)
            return value.reshape(*shape, rows.width)
        values = read('unigram', ids)
        def inject_native(module, args, output):
            capture = self.adapter._current().capture
            delta = read('native', capture.physical_rows).flatten(-2)
            delta = torch.where(valid_mask[..., None], delta, 0.)
            return output + .03 * delta.repeat(1, 1, 4).transpose(0, 1)
        handle = self.ple_module.register_forward_hook(inject_native)
        try:
            return super().run(model_call, unigram=values, valid_mask=valid_mask)
        finally:
            handle.remove()


class ExpertProvider(FrozenRouterCodeProvider):
    """A separate real native forward supplies deterministic fixture router IDs."""
    def __init__(self, binding, adapter):
        self.binding, self.adapter = binding, adapter
        self.config = ExpertCodeConfig(2, 4, 2, 2, 'a' * 64, 'b' * 64)

    def contract(self):
        return {**self.config.contract(), 'schema': 'native_collective_fixture_codes'}

    def __call__(self, frame):
        model = self.binding.model
        previous, model.phase = model.phase, 'expert'
        try:
            inputs = self.binding._inputs(frame, query=False) if frame.labels is None else self.binding._inputs(
                type(frame)(**{**frame.__dict__, 'labels': None}), query=False)
            self.adapter.run_native(lambda: model(**inputs), input_ids=frame.input_ids,
                valid_mask=frame.attention_mask,
                owner_ids=torch.zeros(frame.input_ids.shape[0], dtype=torch.long, device=frame.input_ids.device),
                mode='evidence', state=None)
        finally:
            model.phase = previous
        return torch.tensor([0, 1], dtype=torch.int64, device=frame.input_ids.device).expand(*frame.input_ids.shape, 2, 2).clone()


class Backend(NativeTrainingBackend):
    def source_batch(self, inputs):
        model = self.source_forward.__self__.model
        previous, model.phase = model.phase, 'source'
        try:
            return super().source_batch(inputs)
        finally:
            model.phase = previous

    def query_batch(self, inputs):
        model = self.query_forward.__self__.model
        previous, model.phase = model.phase, 'query'
        try:
            return super().query_batch(inputs)
        finally:
            model.phase = previous


class Tokenizer:
    eos_token_id = 0
    def decode(self, ids, *, skip_special_tokens=True):
        words = {0: '<eos>', 1: 'word', 2: 'Answer: yes', 3: 'Recall:', 4: 'detail'}
        return ' '.join(words.get(value, 'token') for value in ids if not skip_special_tokens or value != 0)


class CollectiveRuntime:
    def __init__(self, *, topology=None, collectives=False):
        self.topology = DistributedTopology() if topology is None else topology
        self.device, self.max_length, self.tokenizer, self.eos_token_id = torch.device('cpu'), 4096, Tokenizer(), 0
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(17)
            self.model = NativeModel(expert_parallel_size=self.topology.expert_parallel_size,
                                     collectives=collectives).requires_grad_(False).eval()
            self.module = Addons()
        ple = self.model.decoder.layers[1].ple
        self.adapter = NativePLEAdapter(ple, PLELayout(tuple(4*i for i in range(16)), (4,) * 16))
        self.capture = AttentionCapture(self.model)
        self.policy = OnlinePolicy('c' * 64, (BudgetPopulation('shared', ('native', 'unigram'), .3),),
            state_caps=StateCapPolicy(native=StateCapConfig('native_relative', .1)), readout='mean_slot')
        self.priors = {**{('native', row): .01 for row in range(1, 65)},
                       **{('unigram', row): .01 for row in range(16)}}
        self.binding = None

    def backend_factory(self, bridge=None, *, inference_only=False, expert_fallback=False):
        scope = ReadScope(self.adapter, self.module.fusion)
        binding = Qwen38ModelBinding(self.model, scope)
        self.binding = binding
        expert = ExpertProvider(binding, self.adapter) if expert_fallback else None
        return Backend(adapter=self.adapter, output_layer=self.model.output_layer, writer=self.module.writer,
            feature_producer=self.module.features, policy=self.policy, prior_probabilities=self.priors,
            prior_contract_sha256='c' * 64, framing=SourceFraming((7,), (), 0, False),
            source_forward=binding.source_forward, query_forward=binding.query_forward,
            fusion_identity='native_collective_fixture',
            execution_topology='expert_parallel' if self.topology.expert_parallel_size == 4 else 'single_process',
            bridge=bridge, caps_provider=lambda source: dict(native_caps=None, unigram_caps=None),
            source_observer=SourceObserver(self.capture, FrozenInputSuccessorLookup(self.model.embedding.word_embeddings, vocab_size=16)),
            read_scope=scope, expert_provider=expert, inference_only=inference_only, topology=self.topology)

    def inference_backend(self, *, expert_fallback=False):
        return self.backend_factory(inference_only=True, expert_fallback=expert_fallback)

    def close(self):
        self.adapter.close()

    def session(self):
        rank = dist.get_rank() if self.topology.expert_parallel_size == 4 else 0
        qa = tuple(TokenizedQA(f'train-{rank}-{index}', f'world-{rank}-{index}', ((1, 2, 1),),
            (8, 4), (2, 0), question_kind='memory') for index in range(4))
        raw = (TokenizedRaw(f'raw-{rank}', tuple((1, 2, 3, 4) * 512)),)
        data = FrozenTokenizedData(qa, raw)
        recipe = StreamRecipe(seed=17, order='fixed', exhaustion='cycle', raw_prefix_tokens=128,
                              qa_trajectories_per_update=1)
        stream = TokenizedUpdateStream(data, recipe)
        optimizer = torch.optim.AdamW(self.module.parameters(), lr=3e-4, weight_decay=.01)
        return TrainingSession(self.module, optimizer, stream, backend_factory=self.backend_factory,
            manifest=dict(fixture='native_ple_collective', online_policy=asdict(self.policy)),
            backward_mode='direct', query_batch_size=1, clip_norm=1., include_cuda_rng=False,
            policy=self.policy, topology=self.topology)


def qa_record(index, *, blocks=1, marker=8, family='babi_qa1', kind='memory', split='val'):
    return dict(id=f'question-{index}', world_id=f'world-{index}', question_id=f'q-{index}',
        family=family, kind=kind, stratum=family+'/'+kind, group_id=f'group-{index}', split=split,
        source_blocks=[[1, 2, 1] for _ in range(blocks)], prompt_ids=[marker, 4], target_ids=[2, 0], eos_token_id=0,
        reference=dict(answer='yes', kind=kind, needs_recall=kind == 'memory'))


def validation_records():
    records = []
    for family, counts in (('babi_qa1', (24, 8, 8)), ('babi_qa2', (24, 8, 8)),
                           ('controlled_relation_time', (120, 40, 40)), ('hotpotqa', (40, 0, 0))):
        for kind, count in zip(('memory', 'absent', 'common'), counts):
            for _ in range(count):
                records.append(qa_record(len(records), family=family, kind=kind))
    return records


def raw_records(count=24):
    return [dict(id=f'raw-val-{index}', group_id=f'raw-group-{index}', split='val',
                 token_ids=[1, 2, 3, 4] * 512) for index in range(count)]


def drift_records():
    lengths = [1] + [2] * 2 + [3] * 3 + [4] * 10
    return [dict(id=f'drift-{index}', world_id=f'drift-{index}', group_id=f'drift-group-{index}',
        split='val', kind='drift', family='first' if index % 2 else 'second',
        source_blocks=[[1, 2, 1] for _ in range(length)],
        segments=[dict(segment_index=16*index+offset, token_ids=[1, 2, 3, 4] * 32) for offset in range(16)])
        for index, length in enumerate(lengths)]
