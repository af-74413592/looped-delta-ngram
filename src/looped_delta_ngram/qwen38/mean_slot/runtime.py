"""Lazy, scoped native EP4 loading and calibrated Mean-Slot bindings."""
from __future__ import annotations

from contextlib import contextmanager, ExitStack
from dataclasses import asdict, dataclass
from datetime import datetime
import hashlib
import importlib
import importlib.metadata
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys
from urllib.parse import unquote, urlparse

import torch
from torch import nn

MODEL_REPO = 'Qwen/Qwen3.8-Flash-Next'
MODEL_REVISION = 'de4b8e4d43b917e7706784d8bb445c9af86a3540'
SWIFT_COMMIT = '21ada46205e0abfc6ab33ef8b6dd260cc4eccf8d'
BRIDGE_COMMIT = '3a5ab71264ca0c98db9eab7cc4de58aa57e065e3'
MOE_SOURCE_SHA256 = '629c48538f2d69a2e110ec5f5b5925d20ccf541a7e960adff43ebb61d4528713'
HC_SOURCE_SHA256 = '2d28e50c1570cbf6a20cbe361910f6507b348e82b9c41e05ed15b188679f7b48'


def digest(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            result.update(block)
    return result.hexdigest()


def identity_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=True, allow_nan=False).encode('ascii')).hexdigest()


def checked_max_length(value):
    if type(value) is not int or value < 2 or value % 2:
        raise ValueError('max_length must be an even integer of at least two')
    return value


def load_tokenizer(config):
    """CPU-only local tokenizer; never load weights or download model files."""
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(str(config['model_path']), local_files_only=True, trust_remote_code=False)


def verify_prepared_tokenizer(prepared, model_identity, tokenizer):
    manifest = json.loads((Path(prepared) / 'prepared.json').read_bytes())
    token = manifest['tokenizer']
    for filename, field in (('tokenizer.json', 'tokenizer_sha256'), ('tokenizer_config.json', 'tokenizer_config_sha256')):
        if token['files'].get(filename) != model_identity[field]:
            raise ValueError('prepared tokenizer files differ from the verified native checkpoint')
    if token['eos_token_id'] != tokenizer.eos_token_id or manifest['eos_token_id'] != tokenizer.eos_token_id:
        raise ValueError('prepared chat EOS differs from the native runtime tokenizer')
    return digest(Path(prepared) / 'prepared.json')


def verified_model(model_path, verification):
    """Check the completed full hash receipt and current shard signatures."""
    root = Path(model_path).resolve()
    report = json.loads(Path(verification).read_bytes())
    index = json.loads((root / 'model.safetensors.index.json').read_bytes())
    shards = set(index['weight_map'].values())
    if report.get('repo') != MODEL_REPO or report.get('revision') != MODEL_REVISION or len(shards) != 131:
        raise ValueError('requires the pinned model revision and 131 weight shards')
    if report.get('all_file_hashes_verified') is True and isinstance(report.get('files'), list):
        files = {item['path']: item for item in report['files']}
        if len(files) != len(report['files']) or {name for name in files if name.endswith('.safetensors')} != shards:
            raise ValueError('download receipt and weight index differ')
        finished = datetime.fromisoformat(report['finished_at'])
        if finished.tzinfo is None:
            raise ValueError('verification completion must have a timezone')
        ceiling = int(finished.timestamp() * 1_000_000_000)
        for name, item in files.items():
            path = (root / name).resolve()
            if not path.is_relative_to(root) or not path.is_file():
                raise ValueError('verified file is missing or escapes the model directory')
            stat = path.stat()
            if item.get('verified') is not True or stat.st_size != item['size'] or stat.st_mtime_ns > ceiling or len(item.get('sha256', '')) != 64 or (item.get('lfs_sha256') and item['sha256'] != item['lfs_sha256']):
                raise ValueError(f'verified file signature changed: {name}')
        for name in ('config.json', 'model.safetensors.index.json', 'tokenizer.json', 'tokenizer_config.json'):
            if name not in files or digest(root / name) != files[name]['sha256']:
                raise ValueError(f'verified runtime input changed: {name}')
        continuity = 'prior full hash audit; current sizes and mtime before completion; small inputs rehashed'
    else:
        if report.get('state') != 'complete' or report.get('counts') != {'passed': 131} or Path(report.get('root', '')).resolve() != root:
            raise ValueError('unsupported or incomplete verification receipt')
        if set(report['files']) != shards:
            raise ValueError('verification receipt and weight index differ')
        for name, item in report['files'].items():
            path = (root / name).resolve()
            if not path.is_relative_to(root):
                raise ValueError('weight shard escapes model directory')
            stat = path.stat()
            if item.get('status') != 'passed' or item.get('sha256') != item['expected'].get('sha256') or len(item['sha256']) != 64 or stat.st_size != item['expected']['bytes'] or stat.st_mtime_ns != item['signature']['mtime_ns']:
                raise ValueError(f'verified weight signature changed: {name}')
        continuity = 'prior full hash audit and exact current size and mtime signatures'
    config = json.loads((root / 'config.json').read_bytes())
    expected = dict(vocab_size=248320, hidden_size=2560, hc_count=4, eos_token_id=248044, ple_layer_ids=[2], num_hidden_layers=48, heads_per_ngram=8, ngram_size=3)
    if config.get('model_type') != 'qwen4_exp' or any(config['text_config'].get(key) != value for key, value in expected.items()):
        raise ValueError('checkpoint architecture differs from the pinned native model')
    return dict(repo=MODEL_REPO, revision=MODEL_REVISION, verification_sha256=digest(verification), config_sha256=digest(root / 'config.json'), index_sha256=digest(root / 'model.safetensors.index.json'), tokenizer_sha256=digest(root / 'tokenizer.json'), tokenizer_config_sha256=digest(root / 'tokenizer_config.json'), continuity=continuity)


def distribution_commit(name, expected):
    distribution = importlib.metadata.distribution(name)
    provenance = json.loads(distribution.read_text('direct_url.json') or '{}')
    commit = provenance.get('vcs_info', {}).get('commit_id')
    if commit is None and provenance.get('dir_info', {}).get('editable'):
        url = urlparse(provenance['url'])
        if url.scheme != 'file':
            raise ValueError('editable native packages must be local')
        source = Path(unquote(url.path))
        commit = subprocess.check_output(['git', '-C', str(source), 'rev-parse', 'HEAD'], text=True).strip()
        if subprocess.check_output(['git', '-C', str(source), 'status', '--porcelain', '--untracked-files=no'], text=True).strip():
            raise ValueError(f'{name} contains tracked modifications')
    if commit != expected:
        raise ValueError(f'{name} does not match the pinned commit')
    return {'version': distribution.version, 'commit': commit}


def native_arguments(config, marker, output):
    values = {
        'model': str(config['model_path']), 'model_type': 'qwen4_exp', 'bridge_backend': 'mcore-bridge', 'check_model': 'false',
        'dataset': str(marker), 'train_iters': '1', 'eval_iters': '0', 'output_dir': str(Path(output) / 'framework'), 'add_version': 'false',
        'language_model_only': 'true', 'freeze_vit': 'true', 'freeze_aligner': 'true', 'tuner_type': 'full', 'linear_decoupled_in_proj': 'false',
        'mtp_num_layers': '0', 'gradient_accumulation_fusion': 'false', 'recompute_granularity': 'none',
        'tensor_model_parallel_size': '1', 'pipeline_model_parallel_size': '1', 'expert_model_parallel_size': '4',
        'expert_tensor_parallel_size': '1', 'context_parallel_size': '1', 'sequence_parallel': 'false',
        'moe_grouped_gemm': 'true', 'moe_permute_fusion': 'true', 'use_cpu_initialization': 'true',
        'padding_free': 'false', 'packing': 'false', 'padding_side': 'right', 'attention_backend': 'flash',
        'torch_dtype': 'bfloat16', 'max_length': str(checked_max_length(config.get('max_length', 4096))),
        'micro_batch_size': '1', 'global_batch_size': '4', 'cross_entropy_loss_fusion': 'false',
        'use_distributed_optimizer': 'false', 'enable_thinking': 'false', 'strict': 'true', 'lazy_tokenize': 'false',
        'seed': str(config.get('seed', 17)), 'dataset_num_proc': '1', 'dataloader_num_workers': '0',
    }
    return [part for key, value in values.items() for part in ('--' + key, value)]


class SortedTopK:
    def get_replay_topk(self, scores, topk, num_groups, group_topk, compute_topk):
        if group_topk:
            raise ValueError('group-limited routing is unsupported')
        return torch.topk(scores, k=topk, dim=1, sorted=True)


@contextmanager
def native_dispatch_scope(ple_module, routers, hc_module):
    """Restore every patched attribute even if entry or execution fails."""
    original_gather = getattr(ple_module, 'gather_ple_rows', None)
    originals = {name: getattr(hc_module, name, None) for name in ('_mix_elementwise', '_mix_and_reduce')}
    raw = {name: getattr(value, '_torchdynamo_orig_callable', None) for name, value in originals.items()}
    routers = tuple(routers)
    if not callable(original_gather) or not routers or any(not callable(value) for value in raw.values()):
        raise ValueError('native gather, routers and both compiled HC helpers are required')
    for router in routers:
        if router.training or router.router_replay is not None or router.config.moe_router_fusion or router.config.moe_router_group_topk:
            raise ValueError('native routers require eval mode, no replay and unfused ordinary top-k')
    replay = [(router, router.router_replay) for router in routers]
    try:
        # Native gather returns None to delegate to the embedding _host_lookup.
        ple_module.gather_ple_rows = lambda *args, **kwargs: None
        for router, _ in replay:
            router.router_replay = SortedTopK()
        for name, value in raw.items():
            setattr(hc_module, name, value)
        yield
    finally:
        for name, value in originals.items():
            setattr(hc_module, name, value)
        for router, value in replay:
            router.router_replay = value
        ple_module.gather_ple_rows = original_gather


def frozen_guard(model, embedding):
    parameters = {name: (value, value.data_ptr(), value._version) for name, value in model.named_parameters()}
    host = embedding.host_table
    host_identity = (host, host.data_ptr(), host._version)

    def check():
        current = dict(model.named_parameters())
        if current.keys() != parameters.keys() or any(current[name] is not value or value.data_ptr() != pointer or value._version != version or value.requires_grad or value.grad is not None for name, (value, pointer, version) in parameters.items()):
            raise ValueError('frozen native backbone parameters changed')
        if any(module.training for module in model.modules()):
            raise ValueError('frozen native backbone left eval mode')
        if embedding.host_table is not host_identity[0] or embedding.host_table.data_ptr() != host_identity[1] or embedding.host_table._version != host_identity[2]:
            raise ValueError('frozen native host table changed')
    check()
    return check


def attention_contract(model, model_identity):
    """Resolve actual softmax sites and explicitly exclude native GDN layers."""
    from .source_features import NativeAttentionContract, NativeAttentionSite, NativeAttentionSumCapture
    sites, excluded = [], []
    for path, module in model.named_modules():
        if not path.endswith('.self_attention'):
            continue
        if not hasattr(module, 'core_attention'):
            if 'gated' not in type(module).__name__.lower() and 'gdn' not in type(module).__name__.lower():
                raise ValueError(f'unknown non-softmax native attention: {path}')
            excluded.append(path)
            continue
        cfg = module.config
        heads = int(getattr(module, 'num_attention_heads_per_partition', cfg.num_attention_heads))
        groups = int(getattr(module, 'num_query_groups_per_partition', cfg.num_query_groups))
        dim = int(getattr(module, 'hidden_size_per_attention_head', cfg.kv_channels))
        scale = getattr(module.core_attention, 'softmax_scale', None)
        if scale is None:
            scale = dim ** -0.5
        sites.append(NativeAttentionSite(path, heads, groups, dim, float(scale)))
    payload = {'model': model_identity, 'sites': [asdict(site) for site in sites], 'excluded': excluded,
               'capture_implementation_sha256': digest(inspect.getfile(NativeAttentionSumCapture))}
    return NativeAttentionContract(tuple(sites), tuple(excluded), identity_sha(payload))


@dataclass
class RuntimeContext:
    model: nn.Module
    adapter: object
    tokenizer: object
    topology: object
    device: object
    max_length: int
    identity: dict
    capture: object
    binding: object
    assert_frozen: object
    module: object = None
    policy: object = None
    priors: object = None
    caps_provider: object = None
    expert_spec: object = None
    clean_binding: object = None

    def __post_init__(self):
        if self.clean_binding is None:
            self.clean_binding = self.binding

    def backend_factory(self, bridge=None):
        return self._backend(bridge=bridge)

    def inference_backend(self, *, expert_fallback=False):
        return self._backend(inference_only=True, expert_fallback=expert_fallback)

    def assert_online_policy(self):
        """The bound training identity includes the actual online operators."""
        from .calibration import online_settings
        expected = online_settings(self.identity.get('online_policy', {}))
        if self.identity.get('online_policy_sha256') != identity_sha(expected):
            raise ValueError('native online policy identity changed')
        populations = self.policy.populations
        if (len(populations) != 1 or populations[0].name != 'shared'
                or populations[0].banks != ('native', 'unigram')
                or populations[0].budget != expected['budget']
                or self.policy.kappa != 1024.0
                or self.policy.frequency_contract_sha256 != self.priors.sha256
                or self.policy.state_caps.native.mode != 'native_relative'
                or self.policy.state_caps.native.limit != expected['native_state_cap']
                or self.policy.state_caps.unigram.mode != 'none'
                or self.module.fusion.config.accumulation != expected['accumulation']):
            raise ValueError('native online operators differ from their bound policy identity')

    def _backend(self, *, bridge=None, inference_only=False, expert_fallback=False):
        from .model import make_backend
        if self.module is None:
            raise ValueError('training and inference require a completed native calibration')
        self.assert_online_policy()
        provider = None
        if expert_fallback:
            if self.expert_spec is None:
                raise ValueError('expert inference requires native DEV threshold evidence')
            from .expert_code import ExpertCodeConfig, FrozenRouterCodeProvider, RouterLogitSite
            from .expert_calibration import ExpertThresholdEvidence
            spec = self.expert_spec
            if (spec.get('online_policy') != self.identity['online_policy']
                    or spec.get('online_policy_sha256') != self.identity['online_policy_sha256']):
                raise ValueError('native expert evidence differs from the bound online policy')
            cached = getattr(self, '_bound_expert_cache', None)
            if cached is not None and cached[0] is spec and cached[1] is spec.get('threshold'):
                evidence = cached[2]
            else:
                evidence = ExpertThresholdEvidence.from_state_dict(spec['threshold'])
            provider = FrozenRouterCodeProvider(ExpertCodeConfig(**spec['config']), [RouterLogitSite(**item) for item in spec['sites']], spec['means'].to(self.device), threshold_evidence=evidence)
        backend = make_backend(self.module, self.model, self.adapter, attention_capture=self.capture, tokenizer=self.tokenizer, policy=self.policy, prior_probabilities=self.priors.priors, prior_contract_sha256=self.priors.sha256, caps_provider=self.caps_provider, bridge=bridge, inference_only=inference_only, topology=self.topology, expert_provider=provider)
        return backend

    @torch.no_grad()
    def capture_addresses(self, tokens):
        """Use the actual native PLE to observe token-only corpus addresses."""
        from .framing import source_framing
        from .native_capture import NativeBaseCollector
        framing = source_framing(self.tokenizer)
        if not 1 <= len(tokens) <= 128:
            raise ValueError('address calibration requires nonempty TRAIN write blocks')
        ids = torch.tensor([framing.prefix_ids + tuple(tokens)], dtype=torch.long, device=self.device)
        mask = torch.ones_like(ids, dtype=torch.bool)
        mask[:, :len(framing.prefix_ids)] = False
        hidden = torch.zeros((ids.shape[1], 1, 10240), dtype=self.clean_binding.ple_module.key_proj.weight.dtype, device=self.device)
        owners = torch.zeros(1, dtype=torch.long, device=self.device)
        with NativeBaseCollector(self.adapter) as collector:
            _, observation = collector.run_native(lambda: self.adapter.run_native(lambda: self.clean_binding.ple_module(hidden, ids), input_ids=ids, valid_mask=mask, owner_ids=owners, mode='evidence', state=None), write_mask=mask)
        return ids, observation

    @torch.no_grad()
    def capture_prefix(self, tokens):
        """Clean full-prefix address capture without an LM-head allocation."""
        from .backend import NativeForwardFrame
        from .native_bridge import NativeSourceEncoder
        from .state import ActiveRowBank
        if not tokens or len(tokens) > self.max_length:
            raise ValueError('native prefix is empty or exceeds max_length')
        ids = torch.tensor([tuple(tokens)], dtype=torch.long, device=self.device)
        mask = torch.ones_like(ids, dtype=torch.bool)
        frame = NativeForwardFrame(ids, mask, mask, None, torch.zeros_like(mask), torch.zeros_like(mask), 0, inference_only=True)
        encoder = NativeSourceEncoder(self.adapter, self.clean_binding.output_layer)
        zeros = torch.zeros((*ids.shape, 2560), dtype=torch.float32, device=self.device)
        observed = encoder.encode(lambda: self.clean_binding.source_forward(frame, zeros), input_ids=ids, valid_mask=mask, write_mask=frame.write_mask, owner_ids=torch.zeros(1, dtype=torch.long, device=self.device), bank=ActiveRowBank.empty(160, device=self.device), masks=torch.empty(0, device=self.device))
        return frame, observed

    @torch.no_grad()
    def capture_source(self, tokens, *, attention=True):
        """Capture a clean TRAIN block through the real native source encoder."""
        from .backend import NativeForwardFrame
        from .framing import source_framing
        from .native_bridge import NativeSourceEncoder
        from .state import ActiveRowBank
        framing = source_framing(self.tokenizer)
        if not 1 <= len(tokens) <= 128:
            raise ValueError('native calibration requires nonempty TRAIN write blocks')
        ids = torch.tensor([framing.prefix_ids + tuple(tokens)], dtype=torch.long, device=self.device)
        mask = torch.ones_like(ids, dtype=torch.bool)
        mask[:, :len(framing.prefix_ids)] = False
        frame = NativeForwardFrame(ids, torch.ones_like(mask), mask, None, mask, mask, 0)
        unigram = torch.zeros((*ids.shape, 2560), dtype=torch.float32, device=self.device)
        encoder = NativeSourceEncoder(self.adapter, self.clean_binding.output_layer)
        if attention:
            self.capture.begin()
        try:
            observed = encoder.encode(lambda: self.clean_binding.source_forward(frame, unigram), input_ids=ids, valid_mask=mask, write_mask=mask, owner_ids=torch.zeros(1, dtype=torch.long, device=self.device), bank=ActiveRowBank.empty(160, device=self.device), masks=torch.empty(0, device=self.device))
            summed = self.capture.end() if attention else None
            if attention and summed is None:
                summed = self.capture.sum
            return frame, observed, summed
        except BaseException:
            if attention:
                self.capture.abort()
            raise


@contextmanager
def build_runtime(config, prepared=None, calibration=None):
    """Load the pinned Linux torchrun runtime; no native imports occur earlier."""
    if sys.platform != 'linux' or int(os.environ.get('WORLD_SIZE', '0')) != 4:
        raise ValueError('native runtime requires Linux torchrun with four ranks')
    max_length = checked_max_length(config.get('max_length', 4096))
    for name in ('PLE_CPU_OFFLOAD', 'PLE_FUSED_KERNEL'):
        expected = '1' if name == 'PLE_CPU_OFFLOAD' else '0'
        if name in os.environ and os.environ[name] != expected:
            raise ValueError(f'{name} must equal {expected}')
        os.environ[name] = expected
    for name in ('HF_HUB_OFFLINE', 'TRANSFORMERS_OFFLINE', 'HF_DATASETS_OFFLINE', 'MODELSCOPE_OFFLINE', 'USE_HF'):
        os.environ[name] = '1'
    model_identity = verified_model(config['model_path'], config['verification'])
    versions = {'ms-swift': distribution_commit('ms-swift', SWIFT_COMMIT), 'mcore-bridge': distribution_commit('mcore-bridge', BRIDGE_COMMIT)}
    for name in ('torch', 'megatron-core', 'transformers', 'transformer-engine', 'flash-attn', 'flash-linear-attention', 'tokenizers'):
        versions[name] = importlib.metadata.version(name)
    if versions['megatron-core'] != '0.18.0' or versions['transformers'] != '5.16.0':
        raise ValueError('native runtime requires the pinned Megatron and Transformers versions')
    import torch.distributed as dist
    from megatron.core import parallel_state as ps
    from swift.megatron.model import get_mcore_model
    from swift.megatron.pipelines.train.sft import MegatronSft
    from swift.megatron.utils import wrap_model
    output = Path(config.get('runtime_output', str(Path(prepared or '.').resolve().parent / 'native_runtime')))
    output.mkdir(parents=True, exist_ok=True)
    marker = output / 'unused_dataset.jsonl'
    try:
        marker.open('xb').close()
    except FileExistsError:
        if marker.read_bytes():
            raise ValueError('native loader marker must be empty')
    loaded = []

    class NativeLoader(MegatronSft):
        def run(self):
            shape = (ps.get_tensor_model_parallel_world_size(), ps.get_pipeline_model_parallel_world_size(), ps.get_expert_model_parallel_world_size(), ps.get_expert_tensor_parallel_world_size(), ps.get_data_parallel_world_size(), ps.get_context_parallel_world_size())
            if shape != (1, 1, 4, 1, 4, 1):
                raise ValueError('native runtime requires TP1 PP1 EP4 ETP1 DP4 CP1')
            peers = [None] * 4
            dist.all_gather_object(peers, (model_identity, versions, max_length))
            if any(peer != peers[0] for peer in peers):
                raise ValueError('ranks disagree on native model or runtime identity')
            raw = get_mcore_model(self.args, self.template.config)
            if len(raw) != 1:
                raise ValueError('native runtime requires one complete model chunk')
            cfg = raw[0].config
            if cfg.padded_vocab_size != 248320 or cfg.sequence_parallel or cfg.cross_entropy_loss_fusion:
                raise ValueError('native model vocabulary, sequence parallelism or loss fusion differs')
            cfg.recompute_granularity = cfg.recompute_method = None
            cfg.recompute_modules = []
            cfg.deallocate_pipeline_outputs = cfg.overlap_p2p_comm = False
            cfg.variable_seq_lengths = True
            cfg.calculate_per_token_loss = False
            for name in ('grad_scale_func', 'no_sync_func', 'grad_sync_func', 'param_sync_func', 'finalize_model_grads_func'):
                setattr(cfg, name, None)
            cfg.bridge.load_weights(raw, self.args.model_dir)
            raw[0].requires_grad_(False).eval()
            models = wrap_model(self.args, raw, wrap_with_ddp=False)
            if len(models) != 1:
                raise ValueError('native runtime requires one wrapped model chunk')
            models[0].requires_grad_(False).eval()
            loaded.append((models[0], self.template.tokenizer))

    try:
        NativeLoader(native_arguments(config, marker, output)).main()
        if len(loaded) != 1:
            raise RuntimeError('native loader did not return one model')
        model, tokenizer = loaded[0]
        from .adapter import NativePLEAdapter
        from .layout import PLELayout
        from .model_binding import Qwen38ModelBinding, discover_qwen38_modules
        from .fusion import UnigramFusionConfig, UnigramResidualFusion, ScopedUnigramFusion
        from .distributed import DistributedTopology
        from .source_features import NativeAttentionSumCapture
        language, ple, _ = discover_qwen38_modules(model)
        embedding = ple.ple_embedding
        if not embedding.cpu_offload or embedding.host_table.device.type != 'cpu' or embedding.host_table.dtype != torch.bfloat16:
            raise ValueError('native runtime requires frozen BF16 host PLE lookup')
        check = frozen_guard(model, embedding)
        ple_module = importlib.import_module(type(ple).__module__)
        hc_module = importlib.import_module('mcore_bridge.model.modules.hyper_connection_gated')
        moe = importlib.import_module('megatron.core.transformer.moe.moe_utils')
        from mcore_bridge.model.modules.topk_router import TopKRouter
        if digest(inspect.getfile(hc_module)) != HC_SOURCE_SHA256 or digest(inspect.getfile(moe)) != MOE_SOURCE_SHA256:
            raise ValueError('native HC or router source differs from the audited stack')
        routers = [module for module in model.modules() if isinstance(module, TopKRouter)]
        topology = DistributedTopology(4, ps.get_data_parallel_group(), ps.get_expert_model_parallel_group()).validate()
        layout = PLELayout.from_native(json.loads((Path(config['model_path']) / 'config.json').read_bytes()), embedding.ngram_heads_offsets, embedding.ngram_heads_vocab_sizes)
        identity = {'model': model_identity, 'versions': versions, 'max_length': max_length, 'dispatch': {'sorted_topk': True, 'host_lookup': True, 'hc_unwrapped': True, 'moe_sha256': MOE_SOURCE_SHA256, 'hc_sha256': HC_SOURCE_SHA256}, 'topology': {'tp': 1, 'pp': 1, 'ep': 4, 'etp': 1, 'dp': 4, 'cp': 1},
                    'sources': {'runtime': digest(__file__), 'adapter': digest(inspect.getfile(NativePLEAdapter)),
                                'binding': digest(inspect.getfile(Qwen38ModelBinding)),
                                'capture': digest(inspect.getfile(NativeAttentionSumCapture))}}
        if prepared is not None:
            identity['prepared_sha256'] = verify_prepared_tokenizer(prepared, model_identity, tokenizer)
        device = language.embedding.word_embeddings.weight.device
        failure = None
        try:
            with ExitStack() as stack:
                stack.enter_context(native_dispatch_scope(ple_module, routers, hc_module))
                adapter = stack.enter_context(NativePLEAdapter(ple, layout))
                capture = NativeAttentionSumCapture(model, attention_contract(model, identity_sha(model_identity)))
                stack.callback(capture.close)
                fusion = UnigramResidualFusion(UnigramFusionConfig('broadcast', 'fixed', (1., 1., 1., 1.), None, 'float32')).to(device)
                binding = Qwen38ModelBinding(model, ScopedUnigramFusion(ple, fusion))
                runtime = RuntimeContext(model, adapter, tokenizer, topology, device, max_length, identity, capture, binding, check)
                if calibration is not None:
                    from .calibration import bind_calibration
                    binding_error = None
                    try:
                        bind_calibration(runtime, config, calibration)
                    except Exception as error:
                        binding_error = f'{type(error).__name__}: {error}'
                    agreements = [None] * 4
                    dist.all_gather_object(agreements, {'error': binding_error, 'identity': runtime.identity})
                    if any(value['error'] is not None for value in agreements):
                        raise ValueError('native calibration binding rejected across ranks: ' + repr([value['error'] for value in agreements]))
                    if any(value['identity'] != runtime.identity for value in agreements):
                        raise ValueError('native calibrated runtime identities differ across ranks')
                check()
                yield runtime
                check()
        except BaseException as error:
            failure = error
            raise
        finally:
            try:
                check()
            except BaseException as error:
                if failure is not None:
                    failure.add_note(f'frozen backbone exit check also failed: {error}')
                else:
                    raise
            finally:
                if 'runtime' in locals() and runtime.priors is not None:
                    runtime.priors.close()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
