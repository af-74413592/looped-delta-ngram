"""Explicit local training over an immutable, preselected JSONL curriculum.

This module does not sample datasets, download models, allocate remote machines,
or select hyperparameters using validation. Each line is exactly one update.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import random
import time

import torch

from ...common.addressing import DictKeyFrequency, MMapKeyFrequency, TokenNormalizer
from .backbone import FrozenQwen
from .checkpoint import load_checkpoint, save_checkpoint
from .config import MemoryConfig
from .diagnostics import TrainingWindowMetrics
from .features import SourceFeatures
from .key_diagnostics import merge_training_key_cosines
from .memory import BucketMemory
from .runner import MemoryRunner, plan_raw_episode
from ...common.text import ENCODING_PREFIX, validate_arm


def canonical_hash(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
        ensure_ascii=False, allow_nan=False).encode("utf-8")).hexdigest()


def file_hash(path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


class JsonlSchedule:
    """Indexed without retaining all worlds or raw documents in memory."""
    def __init__(self, path, *, split="train", worlds=None, episodes=None):
        if split not in ("train", "val"):
            raise ValueError("this implementation accepts only train or val schedules")
        self.path, self.split = Path(path).resolve(), split
        self.worlds, self.episodes = worlds, episodes
        self.offsets, self.line_hashes, self.counts = [], [], {"qa": 0, "raw": 0}
        digest = hashlib.sha256()
        with self.path.open("rb") as stream:
            while True:
                offset, line = stream.tell(), stream.readline()
                if not line:
                    break
                digest.update(line)
                if not line.strip():
                    raise ValueError("blank schedule lines are not allowed")
                record = json.loads(line)
                validate_record(record, split=split)
                self.offsets.append(offset)
                self.line_hashes.append(hashlib.sha256(line).digest())
                self.counts[record["kind"]] += 1
        if not self.offsets:
            raise ValueError("schedule must contain at least one update")
        self.sha256 = digest.hexdigest()
        stat = self.path.stat()
        self._signature = (stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)

    def __len__(self):
        return len(self.offsets)

    def __getitem__(self, index):
        if type(index) is not int or not 0 <= index < len(self):
            raise IndexError(index)
        stat = self.path.stat()
        if (stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns) != self._signature:
            raise ValueError("schedule changed after preparation")
        with self.path.open("rb") as stream:
            stream.seek(self.offsets[index])
            line = stream.readline()
        if hashlib.sha256(line).digest() != self.line_hashes[index]:
            raise ValueError("schedule record changed after preparation")
        record = json.loads(line)
        validate_record(record, split=self.split)
        return record


def validate_record(record: dict, *, split="train"):
    if not isinstance(record, dict) or record.get("split") != split:
        raise ValueError(f"every record must explicitly have split={split!r}")
    if not isinstance(record.get("id"), str) or not record["id"].strip():
        raise ValueError("every update requires a nonempty id")
    weight = record.get("loss_weight", 1.0)
    if isinstance(weight, bool) or not isinstance(weight, (int, float)) or not math.isfinite(weight) or weight <= 0:
        raise ValueError("loss_weight must be finite and positive")
    if record.get("kind") == "qa":
        from .data import validate_qa_record
        validate_qa_record(record)
    elif record.get("kind") == "raw":
        if split != "train":
            raise ValueError("validation schedule contains QA records only")
        if "episode_ids" in record:
            refs = record["episode_ids"]
            if not isinstance(refs, list) or not refs or any(not isinstance(ref, str) or not ref for ref in refs):
                raise ValueError("raw episode_ids must be nonempty string references")
        else:
            episodes = record.get("episodes", [record.get("episode")])
            if not isinstance(episodes, list) or not episodes:
                raise ValueError("raw update requires episodes")
            for episode in episodes:
                if not isinstance(episode, dict):
                    raise ValueError("raw update requires episode objects")
                plan_raw_episode(episode, prediction_block_tokens=record.get("prediction_block_tokens", 512),
                                 prefix_tokens=record.get("prefix_tokens", 128))
    else:
        raise ValueError("update kind must be qa or raw")


def load_run_config(path) -> dict:
    path = Path(path).resolve()
    from ...compat.bucket_checkpoint import adapt_run_config
    config = adapt_run_config(json.loads(path.read_text(encoding="utf-8")))
    if config.get("schema") != "bucket_delta_run":
        raise ValueError("expected bucket_delta_run configuration")
    config["readout_arm"] = validate_arm(config.get("readout_arm", "R"))
    required = ("model_path", "pool_calibration", "frequencies", "schedule")
    for name in required:
        if not isinstance(config.get(name), str) or not config[name]:
            raise ValueError(f"run configuration requires {name}")
    for name in (*required, "cap_calibration", "model_manifest", "tokenizer_verification",
                 "worlds", "worlds_index", "episodes", "episodes_index", "scoring_plan"):
        if name in config:
            value = Path(config[name])
            config[name] = str(value.resolve() if value.is_absolute() else (path.parent / value).resolve())
    memory_values = dict(config.get("memory", {}))
    if config.get("require_8b", True) and not config.get("cap_calibration"):
        raise ValueError("formal 8B configuration requires cap_calibration; implicit cap defaults are forbidden")
    if config.get("cap_calibration"):
        cap = json.loads(Path(config["cap_calibration"]).read_text(encoding="utf-8"))
        for setting, field in (("cap_max", "c_max"), ("cap_frequency_scale", "epsilon")):
            value = cap.get(field)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError("cap calibration requires finite positive " + field)
            if setting in memory_values:
                explicit = memory_values[setting]
                if (isinstance(explicit, bool) or not isinstance(explicit, (int, float))
                        or not math.isfinite(explicit) or explicit != value):
                    raise ValueError("explicit memory cap differs from bound calibration: " + setting)
            memory_values[setting] = value
    memory = MemoryConfig.from_dict(memory_values)
    config["memory"] = memory.to_dict()
    settings = config.setdefault("training", {})
    defaults = {"steps": 12288, "learning_rate": 3e-4, "weight_decay": 0.01,
                "gradient_clip": 1.0, "checkpoint_every": 1024}
    for key, value in defaults.items():
        settings.setdefault(key, value)
    _validate_training_settings(settings)
    return config


def _validate_training_settings(settings):
    for name in ("steps", "checkpoint_every"):
        if type(settings.get(name)) is not int or settings[name] < 1:
            raise ValueError(f"training {name} must be a positive integer")
    for name in ("learning_rate", "weight_decay", "gradient_clip"):
        value = settings.get(name)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"training {name} must be finite")
        if value < 0 or (name != "weight_decay" and value == 0):
            raise ValueError(f"training {name} is outside its valid range")


def source_identity(package_root=None) -> dict:
    """Bind new preparations to every Python module in the unified package."""
    root = Path(package_root).resolve() if package_root is not None else Path(__file__).resolve().parents[2]
    return {path.relative_to(root).as_posix(): file_hash(path)
            for path in sorted(root.rglob('*.py'))
            if path.is_file() and '__pycache__' not in path.relative_to(root).parts}


def input_contract(config: dict, schedule: JsonlSchedule) -> dict:
    """Hash exact code, config and input artifacts before any optimizer step."""
    files = {}
    for name in ("pool_calibration", "frequencies", "cap_calibration", "model_manifest", "tokenizer_verification",
                 "worlds", "worlds_index", "episodes", "episodes_index", "scoring_plan"):
        if config.get(name):
            files[name] = {"path": config[name], "sha256": file_hash(config[name])}
    for table in ("worlds", "episodes"):
        if config.get(table) and not config.get(table + "_index"):
            index = Path(str(config[table]) + ".index.json")
            if index.is_file():
                files[table + "_index"] = {"path": str(index), "sha256": file_hash(index)}
    model = Path(config["model_path"])
    identity = {}
    for name in ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
                 "special_tokens_map.json", "added_tokens.json", "chat_template.jinja",
                 "vocab.json", "merges.txt", "model.safetensors.index.json"):
        if (model / name).is_file():
            identity[name] = file_hash(model / name)
    if "config.json" not in identity:
        raise ValueError("local model directory requires config.json")
    weights = model_weight_identity(model)
    from .artifacts import validate_artifacts
    validate_artifacts(config, identity, weights)
    source = source_identity()
    return {"schema": "bucket_delta_training_contract", "config": config,
            "readout_arm": validate_arm(config.get("readout_arm", "R")),
            "schedule_sha256": schedule.sha256, "schedule_updates": len(schedule),
            "schedule_counts": schedule.counts, "artifacts": files, "model_metadata": identity,
            "model_weights": weights,
            "source_sha256": source, "torch_version": str(torch.__version__)}


def model_weight_identity(model_path) -> dict:
    """Bind the files HF will load, rather than only an index naming them."""
    root = Path(model_path).resolve()
    index_path = root / "model.safetensors.index.json"
    if index_path.is_file() and (root / "model.safetensors").is_file():
        raise ValueError("ambiguous model directory contains both single-file and sharded weights")
    if index_path.is_file():
        index = json.loads(index_path.read_text(encoding="utf-8"))
        mapping = index.get("weight_map")
        if not isinstance(mapping, dict) or not mapping:
            raise ValueError("model index requires a nonempty weight_map")
        names = sorted(set(mapping.values()))
    elif (root / "model.safetensors").is_file():
        names = ["model.safetensors"]
    else:
        # The standalone experiment deliberately requires safetensors. It does
        # not silently fall back to an unbound pickle or alternate weight set.
        raise ValueError("local model requires safetensors weights or a shard index")
    records = {}
    for name in names:
        if not isinstance(name, str) or Path(name).name != name or "/" in name or "\\" in name:
            raise ValueError("model weight shards must be local filenames")
        path = root / name
        if not path.is_file() or not path.stat().st_size:
            raise ValueError("missing or empty model weight shard: " + name)
        records[name] = {"bytes": path.stat().st_size, "sha256": file_hash(path)}
    return records


def open_schedule(config, *, path=None, split="train"):
    from .data import WorldStore, EpisodeStore
    worlds = WorldStore(config["worlds"], index_path=config.get("worlds_index")) if config.get("worlds") else None
    episodes = EpisodeStore(config["episodes"], index_path=config.get("episodes_index")) if config.get("episodes") else None
    return JsonlSchedule(path or config["schedule"], split=split, worlds=worlds, episodes=episodes)


def build_runner(config: dict, *, restore_center: bool = False) -> MemoryRunner:
    """Load local inputs explicitly. The caller decides whether to run training."""
    memory_config = MemoryConfig.from_dict(config["memory"])
    from .artifacts import load_validated_pool
    pool = load_validated_pool(config)
    if config.get("cap_calibration"):
        cap = json.loads(Path(config["cap_calibration"]).read_text(encoding="utf-8"))
        if float(cap["c_max"]) != memory_config.cap_max or float(cap["epsilon"]) != memory_config.cap_frequency_scale:
            raise ValueError("memory cap configuration differs from bound calibration")
    dtype_name = config.get("model_dtype", "bfloat16")
    if dtype_name not in ("float32", "bfloat16"):
        raise ValueError("model_dtype must be float32 or bfloat16")
    backbone = FrozenQwen.from_pretrained(config["model_path"], device=config.get("device", "cuda:0"),
        dtype=getattr(torch, dtype_name), require_8b=config.get("require_8b", True))
    normalizer = TokenNormalizer(backbone.tokenizer)
    frequency_path = Path(config["frequencies"])
    frequency_metadata = json.loads(frequency_path.read_text(encoding="utf-8"))
    from ...compat.bucket_checkpoint import is_dictionary_frequency
    if is_dictionary_frequency(frequency_metadata.get("schema")):
        if frequency_metadata.get("vocabulary_sha256") != normalizer.vocabulary_fingerprint():
            raise ValueError("dictionary frequency vocabulary differs")
        frequencies = DictKeyFrequency(frequency_metadata["documents"],
            {tuple(entry["key"]): entry["df"] for entry in frequency_metadata["entries"]},
            vocabulary_sha256=frequency_metadata["vocabulary_sha256"])
    else:
        frequencies = MMapKeyFrequency.load(frequency_path, normalizer)
    source_features = SourceFeatures(pool["baseline"], pool["kappa_forward_init"],
        pool["kappa_backward_init"], right_window=memory_config.right_window)
    memory = BucketMemory(memory_config, normalizer, frequencies, source_features=source_features).to(backbone.device)
    runner = MemoryRunner(backbone, memory, source_prefix=config.get("source_prefix", ENCODING_PREFIX),
        readout_arm=validate_arm(config.get("readout_arm", "R")),
        write_block_tokens=config.get("write_block_tokens", 128),
        checkpoint_reader=config.get("checkpoint_reader", True),
        lm_head_chunk_tokens=config.get("lm_head_chunk_tokens", 64))
    if pool.get("prefix_ids") is not None and list(runner.prefix_ids) != pool["prefix_ids"]:
        raise ValueError("source prefix tokens differ from pool calibration")
    if len(runner.prefix_ids) + runner.write_block_tokens > len(pool["baseline"]):
        raise ValueError("pool calibration does not cover prefix plus source block")
    if not restore_center:
        center, receipt = backbone.calibrate_h1_center(runner.prefix_ids, epsilon=memory_config.norm_epsilon)
        if config.get("require_8b", True) and receipt["body_sample_count"] != 2048:
            raise ValueError("Qwen3-8B h1 calibration requires 2048 eligible vocabulary ids")
        memory.reader.mu.copy_(center)
        runner.h1_center_calibration = receipt
    return runner


def training_end_step(planned_steps: int, stop_after_step: int | None = None) -> int:
    end = planned_steps if stop_after_step is None else stop_after_step
    if type(end) is not int or not 1 <= end <= planned_steps:
        raise ValueError("stop_after_step must be an absolute step in the prepared training schedule")
    return end


def train_records(runner: MemoryRunner, schedule, output_dir, *, settings: dict,
                  contract: dict, resume=None, stop_after_step: int | None = None,
                  validate_checkpoint=None) -> dict:
    _validate_training_settings(settings)
    arm = validate_arm(getattr(runner, "readout_arm", "R"))
    expected_arm = contract.get("readout_arm", contract.get("config", {}).get("readout_arm", arm))
    if validate_arm(expected_arm) != arm:
        raise ValueError("training contract readout arm differs from runner")
    steps = settings["steps"]
    if steps > len(schedule):
        raise ValueError("requested updates exceed the fixed schedule; no resampling is allowed")
    end = training_end_step(steps, stop_after_step)
    if any(parameter.requires_grad for parameter in runner.backbone.base.parameters()):
        raise ValueError("the complete backbone must remain frozen")
    output = Path(output_dir).resolve()
    if output.exists() and any(output.iterdir()) and resume is None:
        raise FileExistsError("new training requires a fresh output directory")
    output.mkdir(parents=True, exist_ok=True)
    runner.memory.train()
    optimizer = torch.optim.AdamW(runner.memory.parameters(), lr=settings["learning_rate"],
                                 weight_decay=settings["weight_decay"])
    if resume is not None:
        restored = load_checkpoint(resume, runner.memory, optimizer, expected_contract=contract)
        start = restored["step"]
        if validate_checkpoint is not None and start > 0 and start % settings["checkpoint_every"] == 0:
            validate_checkpoint(runner, resume, start)
        if start >= end:
            raise ValueError("checkpoint has already reached the requested update limit")
    else:
        start = 0
        random.seed(runner.memory.config.seed)
        torch.manual_seed(runner.memory.config.seed)
        save_checkpoint(output / "step-000000.pt", runner.memory, optimizer, step=0, contract=contract)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    log_path = output / f"metrics-{start:06d}-{stamp}.jsonl"
    window_path = output / f"window-metrics-{start:06d}-{stamp}.jsonl"
    cosine_path = output / f"key-cosines-{start:06d}-{stamp}.jsonl"
    cosine_window = []
    cosine_first_step = start + 1
    window = TrainingWindowMetrics(next_step=start + 1, segment_id=stamp, resume_step=start)
    started = time.perf_counter()
    with log_path.open("x", encoding="utf-8", newline="\n") as log, \
            window_path.open("x", encoding="utf-8", newline="\n") as window_log, \
            cosine_path.open("x", encoding="utf-8", newline="\n") as cosine_log:
        for index in range(start, end):
            record = schedule[index]
            validate_record(record, split="train")
            step_start = time.perf_counter()
            if runner.memory.device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(runner.memory.device)
            metrics = train_update(runner, optimizer, record, gradient_clip=settings["gradient_clip"],
                worlds=getattr(schedule, "worlds", None), episodes=getattr(schedule, "episodes", None))
            if any(not bool(torch.isfinite(parameter).all()) for parameter in runner.memory.parameters()):
                raise FloatingPointError("optimizer produced nonfinite memory weights")
            row = {"step": index + 1, "sample_id": record["id"],
                "seconds": time.perf_counter() - step_start, **metrics}
            if runner.memory.device.type == "cuda":
                row["cuda_peak_allocated_mib"] = torch.cuda.max_memory_allocated(runner.memory.device) / 2**20
            log.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
            log.flush()
            window.add(index + 1, metrics)
            checkpoint_due = (index + 1) % settings["checkpoint_every"] == 0 or index + 1 == end
            cosine_window.append(metrics.get("same_row_key_cosine"))
            if (index + 1) % 32 == 0 or checkpoint_due:
                summary = {"first_step": cosine_first_step, "last_step": index + 1,
                           "same_row_key_cosine": merge_training_key_cosines(
                               item for item in cosine_window if item is not None)}
                cosine_log.write(json.dumps(summary, allow_nan=False) + "\n")
                cosine_log.flush()
                cosine_window.clear()
                cosine_first_step = index + 2
            if checkpoint_due:
                save_checkpoint(output / f"step-{index + 1:06d}.pt", runner.memory, optimizer,
                                step=index + 1, contract=contract)
            reasons = [name for name, condition in (
                ('interval', (index + 1) % window.interval == 0),
                ('checkpoint', checkpoint_due), ('completed', index + 1 == steps)) if condition]
            if reasons:
                summary = window.flush(reasons=reasons)
                window_log.write(json.dumps(summary, sort_keys=True, allow_nan=False) + "\n")
                window_log.flush()
            if validate_checkpoint is not None and checkpoint_due:
                optimizer.zero_grad(set_to_none=True)
                validate_checkpoint(runner, output / f"step-{index + 1:06d}.pt", index + 1)
            # The next record rebuilds its own episode. No stale graph or
            # online state crosses an optimizer update.
    receipt = {"schema": "bucket_delta_training_receipt", "start_step": start, "readout_arm": arm,
        "completed_steps": end, "planned_steps": steps, "reached_planned_end": end == steps,
        "metrics": str(log_path), "window_metrics": str(window_path),
        "metrics_segment_id": stamp, "window_interval_steps": window.interval,
        "key_cosines": str(cosine_path), "key_cosine_interval_steps": 32,
        "window_resume_policy": "fresh accumulator from checkpoint+1; prior log segments are not replayed",
        "checkpoint": str(output / f"step-{end:06d}.pt"),
        "contract_sha256": canonical_hash(contract), "seconds": time.perf_counter() - started,
        "validation_executed": validate_checkpoint is not None, "test_executed": False}
    (output / f"receipt-{stamp}.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


def train_update(runner, optimizer, record, *, gradient_clip=1., worlds=None, episodes=None):
    """One optimizer update, one common token denominator, one live example graph.

    Counting targets uses only tokenization/plans. Each question/episode is then
    rebuilt, backpropagated immediately and released before its successor.
    Empty/no-hit examples still contribute to CE and the common denominator.
    """
    from .data import resolve_questions, resolve_episodes, target_tokens_for_arm
    kind = record["kind"]
    arm = validate_arm(getattr(runner, "readout_arm", "R"))
    expected_tokens = target_tokens_for_arm(record, arm)
    def examples():
        return resolve_questions(record, worlds) if kind == "qa" else resolve_episodes(record, episodes)
    def token_count(example):
        if kind == "qa":
            return len(runner.qa_layout(example["question"])["target_ids"])
        plan = plan_raw_episode(example["episode"],
            prediction_block_tokens=example.get("prediction_block_tokens", 512),
            prefix_tokens=example.get("prefix_tokens", 128))
        return sum(len(chunk["target_ids"]) for chunk in plan if chunk["scored"])
    total_tokens = sum(token_count(example) for example in examples())
    if total_tokens <= 0:
        raise ValueError("an update requires supervised target tokens")
    if expected_tokens is not None and expected_tokens != total_tokens:
        raise ValueError("runtime target denominator differs from the frozen export")
    optimizer.zero_grad(set_to_none=True)
    runner.reset_write_metrics()
    loss_weight = float(record.get("loss_weight", 1.))
    rows, loss_total, observed_tokens = [], 0., 0
    for example in examples():
        result = runner.loss(example)
        loss_total += float(result.loss_sum.detach())
        observed_tokens += result.target_tokens
        objective = result.loss_sum * (loss_weight / total_tokens)
        connected = objective.requires_grad
        if connected:
            objective.backward()
        rows.append({**{key: example[key] for key in ('world_id', 'question_id', 'id') if key in example},
            **result.metrics, 'target_tokens': result.target_tokens,
            'loss_sum': float(result.loss_sum.detach()), 'loss_has_graph': connected,
            **({'question_kind': example['question'].get('kind', 'unclassified')} if kind == 'qa' else {})})
        # In particular do not put result/state/tensors in rows. CUDA allocator
        # may reuse storage; no saved autograd tensors survive to the next world.
        del objective, result, example
    if observed_tokens != total_tokens:
        raise RuntimeError("the full-target batch denominator changed during the update")
    norm = torch.nn.utils.clip_grad_norm_(runner.memory.parameters(), gradient_clip, error_if_nonfinite=True)
    applied = float(norm) > 0
    if applied:
        optimizer.step()
    if any(parameter.grad is not None for parameter in runner.backbone.base.parameters()):
        raise RuntimeError("frozen backbone received gradients")
    return {'kind': kind, 'readout_arm': arm, 'target_tokens': total_tokens, 'loss_weight': loss_weight,
        'ce_nats_per_token': loss_total / total_tokens, 'objective': loss_total * loss_weight / total_tokens,
        'same_row_key_cosine': merge_training_key_cosines(row['same_row_key_cosine'] for row in rows
                                                         if 'same_row_key_cosine' in row),
        'gradient_norm': float(norm), 'optimizer_step_applied': applied,
        'skipped_no_gradient': not applied, 'question_exposures': len(rows) if kind == 'qa' else 0,
        'episode_exposures': len(rows) if kind == 'raw' else 0,
        'questions' if kind == 'qa' else 'episodes': rows, **runner.write_metrics()}
