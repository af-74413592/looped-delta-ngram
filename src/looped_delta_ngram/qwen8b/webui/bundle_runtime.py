"""Load only inference tensors, calibrated priors and one shared Qwen3."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re

import torch
from safetensors.torch import load_file

from ...common.addressing import DictKeyFrequency, MMapKeyFrequency, TokenNormalizer
from ...common.text import ENCODING_PREFIX
from ...compat.bucket_checkpoint import is_dictionary_frequency
from ..bucket_delta.artifacts import canonical_hash, file_hash
from ..bucket_delta.backbone import FrozenQwen
from ..bucket_delta.config import MemoryConfig
from ..bucket_delta.features import SourceFeatures
from ..bucket_delta.memory import BucketMemory
from ..bucket_delta.runner import MemoryRunner
from ..evaluation.chain import BucketDeltaChain, MeanSlotChain
from ..mean_slot.attention import AttentionSumCapture
from ..mean_slot.backbone import FrozenQwenPilot
from ..mean_slot.memory import MeanSlotConfig, MeanSlotMemory
from ..mean_slot.pooling import BidirectionalExcessAttentionPool
from ..mean_slot.runner import MeanSlotRunner

METHODS = ("mean_slot", "bucket_delta")
MANIFEST = "bundle_manifest.json"


def methods_for(method):
    if method == "both":
        return METHODS
    if method not in METHODS:
        raise ValueError("method must be mean_slot, bucket_delta or both")
    return (method,)


def _local_or_repo(source, kind):
    """Resolve an existing directory, or accept a valid Hub ID string."""
    if isinstance(source, str) and not source.strip():
        raise ValueError(f"Expected a local {kind} directory or Hub repo ID")
    try:
        local = Path(source).expanduser()
    except RuntimeError as exc:
        raise ValueError(f"Cannot expand local {kind} directory: {source}") from exc
    if local.is_dir():
        return local.resolve()
    # Path-like arguments always indicate local intent. Check the original
    # string because Path normalizes away leading ./ and trailing separators.
    if not isinstance(source, str) or local.exists() or local.is_symlink():
        raise ValueError(f"Expected a local {kind} directory: {source}")
    from huggingface_hub.utils import HFValidationError, validate_repo_id
    try:
        validate_repo_id(source)
    except HFValidationError as exc:
        raise ValueError(f"Expected a local {kind} directory or Hub repo ID: {source}") from exc
    return source


def _root(bundle, methods):
    bundle = _local_or_repo(bundle, "bundle")
    if isinstance(bundle, Path):
        return bundle
    from huggingface_hub import snapshot_download
    from huggingface_hub.constants import HF_HUB_CACHE
    # MMapKeyFrequency resolves the manifest before locating sibling arrays.
    # Materialize this layout explicitly instead of using Hub blob symlinks.
    folder = Path(HF_HUB_CACHE) / "qwen8b-demo" / hashlib.sha256(str(bundle).encode()).hexdigest()
    return Path(snapshot_download(
        repo_id=str(bundle), local_dir=folder,
        allow_patterns=[MANIFEST, "frequencies/*", *(f"{m}.safetensors" for m in methods)],
    )).resolve()


def _verified(root, record):
    name = record["path"]
    if not isinstance(name, str) or not re.fullmatch(r"[a-zA-Z0-9_.-]+(?:/[a-zA-Z0-9_.-]+)*", name):
        raise ValueError("Expected a relative bundle path")
    path = (root / name).resolve()
    if ".." in name.split("/") or not path.is_relative_to(root) or not path.is_file():
        raise ValueError(f"Invalid bundle path: {name}")
    if file_hash(path) != record["sha256"]:
        raise ValueError(f"SHA-256 mismatch: {name}")
    return path


def load_frequencies(path, normalizer=None):
    data = json.loads(path.read_bytes())
    if is_dictionary_frequency(data["schema"]):
        if normalizer and data["vocabulary_sha256"] != normalizer.vocabulary_fingerprint():
            raise ValueError("Frequency vocabulary differs from tokenizer")
        return DictKeyFrequency(data["documents"], {tuple(e["key"]): e["df"] for e in data["entries"]},
                                vocabulary_sha256=data["vocabulary_sha256"])
    return MMapKeyFrequency.load(path, normalizer)


def make_memory(method, spec, normalizer, frequencies, baseline):
    if len(baseline) < len(spec["prefix_ids"]) + 128:
        raise ValueError("Pool calibration does not cover a full source block")
    kappa = spec["kappa_forward_init"], spec["kappa_backward_init"]
    if method == "mean_slot":
        pool = BidirectionalExcessAttentionPool(baseline, *kappa)
        return MeanSlotMemory(MeanSlotConfig(**spec["memory"]), normalizer, frequencies, pool=pool)
    config = MemoryConfig.from_dict(spec["memory"])
    features = SourceFeatures(baseline, *kappa, right_window=config.right_window)
    return BucketMemory(config, normalizer, frequencies, source_features=features)


def _load_memory(method, spec, path, normalizer, frequencies):
    weights = load_file(str(path), device="cpu")
    baseline = weights["excess_pool.baseline" if method == "mean_slot" else "source_features.baseline"]
    memory = make_memory(method, spec, normalizer, frequencies, baseline)
    target = memory.W1 if method == "mean_slot" else memory
    for name, expected in target.state_dict().items():
        tensor = weights[name]
        if (tensor.shape != expected.shape or tensor.dtype != expected.dtype
                or not torch.isfinite(tensor).all()):
            raise ValueError(f"Invalid tensor in {method}: {name}")
    target.load_state_dict(weights, strict=True)
    return memory.requires_grad_(False).eval()


def _load_base(model, width, device, *, zero_gpu=False):
    from transformers import AutoConfig, AutoModelForCausalLM
    config = AutoConfig.from_pretrained(model, trust_remote_code=False)
    geometry = config.num_hidden_layers, config.num_attention_heads, config.num_key_value_heads
    if (config.model_type != "qwen3" or getattr(config, "quantization_config", None)
            or config.hidden_size != width or (width == 4096 and geometry != (36, 32, 8))):
        raise ValueError("Expected an unquantized Qwen3 matching the writer geometry")
    # Dedicated GPUs load shards directly. ZeroGPU needs the startup CUDA
    # emulation to see a single explicit transfer after CPU construction.
    direct = torch.device(device).type == "cuda" and not zero_gpu
    kwargs = {"device_map": {"": str(device)}} if direct else {}
    base = AutoModelForCausalLM.from_pretrained(
        model, config=config, use_safetensors=True, trust_remote_code=False,
        dtype=torch.bfloat16 if width == 4096 else torch.float32,
        attn_implementation="sdpa", low_cpu_mem_usage=True, **kwargs,
    )
    if not direct:
        base = base.to(device)
    return base.requires_grad_(False).eval()


def load_bundle(model, bundle, method="both", device="cuda", *, zero_gpu=False):
    """Return frozen R-arm chains. Serialize calls across the shared backbone.

    The native observers are inactive outside their own source forwards.
    Bucket's boundary hook also checks _inside_forward, and Mean's injection
    hook only lives for one forward, including exceptions.
    """
    from transformers import AutoTokenizer
    methods = methods_for(method)
    model = _local_or_repo(model, "model")
    root = _root(bundle, methods)
    manifest = json.loads((root / MANIFEST).read_bytes())
    digest = manifest.pop("content_sha256", None)
    if manifest.get("format_version") != 1 or canonical_hash(manifest) != digest:
        raise ValueError("Invalid bundle manifest version or SHA-256")
    specs = manifest["methods"]
    assets = {}
    for name in methods:
        if name not in specs:
            raise ValueError(f"Bundle has no {name} adapter")
        spec = specs[name]
        if spec["arm"] != "R" or not re.fullmatch(r"[0-9a-f]{64}", spec["checkpoint_sha256"]):
            raise ValueError(f"Invalid {name} checkpoint identity")
        assets[name] = _verified(root, spec["weights"]), _verified(root, spec["frequencies"])
    tokenizer = AutoTokenizer.from_pretrained(model, trust_remote_code=False)
    normalizer = TokenNormalizer(tokenizer)
    tables, memories = {}, {}
    for name, (weights, freq) in assets.items():
        spec = specs[name]
        if list(tokenizer.encode(spec["source_prefix"], add_special_tokens=False)) != spec["prefix_ids"]:
            raise ValueError("Source prefix tokens differ from calibration")
        if freq not in tables:
            tables[freq] = load_frequencies(freq, normalizer)
        memories[name] = _load_memory(name, spec, weights, normalizer, tables[freq])
    widths = {m.config.hidden_size for m in memories.values()}
    if len(widths) != 1:
        raise ValueError("Adapters require different backbone widths")
    base = _load_base(model, widths.pop(), device, zero_gpu=zero_gpu)
    chains = {}
    for name, memory in memories.items():
        memory.to(device)
        if name == "mean_slot":
            if specs[name]["source_prefix"] != ENCODING_PREFIX:
                raise ValueError("Unexpected Mean-Slot source prefix")
            pilot = FrozenQwenPilot(base, tokenizer, device)
            capture = AttentionSumCapture(
                base.model, expected_layers=base.config.num_hidden_layers,
                expected_query_heads=base.config.num_attention_heads,
                expected_kv_heads=base.config.num_key_value_heads,
            )
            runner = MeanSlotRunner(pilot, memory, arm="R", attention_capture=capture, cache_sources=0)
            chain = MeanSlotChain(runner)
        else:
            backbone = FrozenQwen(base, tokenizer)
            runner = MemoryRunner(backbone, memory, source_prefix=specs[name]["source_prefix"],
                                  write_block_tokens=128, readout_arm="R")
            chain = BucketDeltaChain(runner)
        chain.checkpoint_sha256 = specs[name]["checkpoint_sha256"]
        chains[name] = chain
    return chains
