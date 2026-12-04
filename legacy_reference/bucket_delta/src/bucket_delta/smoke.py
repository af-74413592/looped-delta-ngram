"""Bounded CUDA checks on explicitly selected frozen schedule updates."""
from __future__ import annotations

import json
import hashlib
import math
from pathlib import Path
import time
from copy import copy

import torch

from .training import build_runner, canonical_hash, train_update
from .data import resolve_questions
from .diagnostics import WriteMetrics
from .binding_probe import BindingProbe
from .key_diagnostics import _training_labels
from .text import tokenize_source_blocks


def parameter_digest(module):
    """Bind the exact initialized trainable state across paired smoke jobs."""
    digest = hashlib.sha256()
    for name, parameter in sorted(module.named_parameters()):
        value = parameter.detach().cpu().contiguous()
        envelope = json.dumps([name, str(value.dtype), list(value.shape)], separators=(",", ":")).encode()
        digest.update(len(envelope).to_bytes(8, "little"))
        digest.update(envelope)
        digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


@torch.no_grad()
def up_projection_audit(reader):
    """Check actual initialized/updated FP32 weights outside the update timer."""
    weight = reader.up.weight
    if weight.dtype != torch.float32:
        raise ValueError("8B up projection audit requires FP32 parameters")
    bias = reader.up.bias
    singular_values = torch.linalg.svdvals(weight)
    minimum, maximum = float(singular_values.min()), float(singular_values.max())
    if not (math.isfinite(minimum) and math.isfinite(maximum) and bool(torch.isfinite(bias).all())):
        raise ValueError("nonfinite affine output projection")
    gradient = weight.grad
    return {"status": "passed", "bias_norm": float(bias.norm()), "weight_std": float(weight.std()),
            "raw_min_singular_value": minimum, "raw_max_singular_value": maximum,
            "up_gradient_finite": all(p.grad is None or bool(torch.isfinite(p.grad).all())
                                      for p in (weight, bias)),
            "up_gradient_norm": None if gradient is None else float(gradient.norm())}


@torch.no_grad()
def initial_geometry(runner, example, *, key_observer=None):
    """Measure an actual fresh QA world, before any gradient or optimizer update."""
    memory = runner.memory
    reader = memory.reader
    heads, dim = memory.config.heads, memory.config.key_dim
    gram = torch.zeros(heads, dim, dim, device=memory.device, dtype=torch.float64)
    counts = torch.zeros(heads, device=memory.device, dtype=torch.int64)

    def observe(write, block, offset, ids):
        if key_observer is not None:
            key_observer(write, block, offset, ids)
        keep = [i for i, event in enumerate(write.events)
                if event.row in write.state.rows and write.state.rows[event.row].key == event.key]
        if keep:
            keys = write.keys[keep].transpose(0, 1).double()
            gram.add_(keys.transpose(1, 2) @ keys)
            counts.add_((keys.norm(dim=-1) > 0).sum(dim=1))

    blocks = example['source_blocks']
    state = runner.write_sources(blocks, key_observer=observe)
    body = tuple(next(ids for ids in tokenize_source_blocks(runner.backbone.tokenizer, blocks,
                          max_block_tokens=runner.write_block_tokens) if ids))
    prefix = runner.prefix_ids
    inputs = prefix + body
    output, read = runner._forward(state, inputs, address_start=len(prefix), capture_attention=True)
    hidden = output.key_hidden[len(prefix):]
    u, v, z, cache = reader.direction_features(hidden)
    g = reader.read_gates(u, v)
    q, _ = reader.queries(hidden)
    norms = z.norm(dim=-1)
    if not bool(torch.isfinite(norms).all() and torch.isfinite(g).all()):
        raise FloatingPointError("nonfinite initial directions/gates")
    if not bool(read.hits.any()) or not bool(torch.isfinite(read.residual).all()) or bool(read.residual[~read.hits].count_nonzero()):
        raise ValueError("step zero requires observed hits, finite residuals and zero residual on misses")
    if not bool((counts > 0).all()):
        raise ValueError("no nonzero initial write keys")
    spread = (gram / counts[:, None, None]).square().sum(dim=(1, 2))
    return {"world_id": example.get("world_id"), "question_id": example.get("question_id"),
            "scope": "whole first QA world, collision-resolved events surviving their write block budget; norms/gates on its first nonempty source chunk",
            "nonzero_write_keys_per_head": counts.tolist(),
            "spread_statistic_only_per_head": spread.tolist(), "spread_statistic_only": float(spread.mean()),
            "pre_normalization_z_norm_first_six": norms[:6].tolist(),
            "pre_normalization_z_norm_min": norms.amin(dim=0).tolist(),
            "pre_normalization_z_norm_mean": norms.mean(dim=0).tolist(),
            "query_norm_mean": q.norm(dim=-1).mean(dim=0).tolist(),
            "query_norm_definition": "post-gate coefficients g*w and g*(1-w) times unit directions",
            "gate_columns": ["g", "w"],
            "gate_mean": g.mean(dim=0).tolist(), "gate_range": [float(g.min()), float(g.max())],
            "source_chunk_tokens": len(body), "cache_shape": list(cache.history.shape),
            "hit_positions": int(read.hits.sum()), "residual_max_abs": float(read.residual.abs().max())}


class FixedWorldProbe:
    """Observe actual committed keys once per world for all its question labels."""

    def __init__(self, runner, examples):
        self.first = examples[0]
        self.blocks = self.first['source_blocks']
        self.world = self.first.get('world_id')
        self.questions = {}
        self.expected_chunks = {}
        self.initial_pairs = None
        for sample in examples:
            if sample.get('world_id') != self.world or sample['source_blocks'] != self.blocks:
                raise ValueError('fixed-world questions must refer to one source world')
            question = sample.get('question_id', sample.get('id'))
            if not question or question in self.questions:
                raise ValueError('fixed-world questions need unique IDs')
            labels, status = _training_labels(runner, sample)
            if status != 'verified_target':
                raise ValueError('fixed-world probe needs verified controlled targets: ' + status)
            roles = {}
            for (block, offset), positions in labels.items():
                for pos, (ids, role) in positions.items():
                    if role in ('target', 'target_vs_other_entity'):
                        absolute = (block, offset + pos)
                        roles[absolute] = role
                        self.expected_chunks.setdefault((block, offset), {})[pos] = ids
            self.questions[question] = roles
        self.sampling = {'world_id': self.world, 'source_blocks_sha256': canonical_hash(self.blocks),
            'question_labels': {q: [{'source_block_index': i, 'body_token_position': j, 'role': role}
                                    for (i,j), role in sorted(roles.items())]
                                for q,roles in self.questions.items()},
            'label_group': 'target_vs_other_entity', 'label_rule': 'unique verified target vs different entity with same relation; same surviving exact row'}

    @torch.no_grad()
    def measure(self, runner, step):
        # Keep auxiliary writes out of the training instrumentation and RNG streams.
        probe = copy(runner)
        device = probe.memory.device
        probe._write_metrics = WriteMetrics(probe.memory.config.heads, device)
        reader = probe.memory.reader
        initial = step == 0
        hidden = None
        if initial:
            def capture(*args, **kwargs):
                nonlocal hidden
                output, read = runner._forward(*args, **kwargs)
                hidden = output.key_hidden
                return output, read
            probe._forward = capture
        live = {}

        def observe(write, block, offset, ids):
            nonlocal hidden
            touched = set(write.touched_rows)
            for row, (key, _) in list(live.items()):
                state = write.state.rows.get(row)
                if state is None or state.key != key or row in touched and state.blocks == 1:
                    del live[row]
            positions = self.expected_chunks.get((block, offset))
            if positions:
                if any(tuple(ids) != expected for expected in positions.values()):
                    raise ValueError('fixed probe write body differs from verified tokenization')
                baseline = None
                if initial:
                    # Same frozen pre-injection h1, V10's single input normalization.
                    _, _, z, _ = reader.direction_features(hidden[len(runner.prefix_ids):], center_inputs=False)
                    baseline = reader._directions(z)
                for i, event in enumerate(write.events):
                    row = write.state.rows.get(event.row)
                    if event.position not in positions or row is None or row.key != event.key:
                        continue
                    slots = live.setdefault(event.row, (event.key, {}))[1]
                    slots[(block, offset + event.position)] = (
                        write.keys[i].detach().float().cpu().clone(),
                        baseline[event.position].float().cpu().clone() if initial else None)
            hidden = None

        cuda_devices = [device] if device.type == 'cuda' else []
        with torch.random.fork_rng(devices=cuda_devices):
            if initial:
                geometry = initial_geometry(probe, self.first, key_observer=observe)
            else:
                probe.write_sources(self.blocks, key_observer=observe)
                geometry = None
        ids, current, control = [], [], []
        for question, roles in sorted(self.questions.items()):
            target, = [p for p,r in roles.items() if r == 'target']
            decoys = sorted(p for p,r in roles.items() if r == 'target_vs_other_entity')
            for row, (exact_key, slots) in sorted(live.items()):
                if target not in slots:
                    continue
                for decoy in decoys:
                    if decoy not in slots:
                        continue
                    ids.append([question, list(target), list(decoy), list(row), list(exact_key)])
                    for column, scores in enumerate((current, control) if initial else (current,)):
                        a, b = slots[target][column], slots[decoy][column]
                        norm = a.norm(dim=-1) * b.norm(dim=-1)
                        if not bool(torch.isfinite(norm).all() and (norm > 0).all()):
                            raise ValueError('fixed probe has a zero or nonfinite direction')
                        scores.append(((a*b).sum(-1) / norm).clamp(-1, 1))
        if not ids:
            raise ValueError('fixed-world probe had no coexisting labeled target and other-entity writes')
        if initial:
            self.initial_pairs = ids
        def metrics(scores):
            matrix = torch.stack(scores).double()
            return {'count_per_head': [len(matrix)] * matrix.shape[1], 'mean_per_head': matrix.mean(0).tolist(),
                    'mean_abs_per_head': matrix.abs().mean(0).tolist()}
        row = {'step': step, 'pair_count': len(ids), 'pair_identities_sha256': canonical_hash(ids),
               'same_pairs_as_step0': ids == self.initial_pairs, **metrics(current)}
        if initial:
            row.update(pair_identities=ids, v10_single_normalization_control=metrics(control))
        elif not row['same_pairs_as_step0']:
            row['pair_identities'] = ids
        return geometry, row


def run_smoke(config, schedule, contract, output_dir, *, indices):
    if (not isinstance(indices, list) or not indices or len(indices) > 8
            or any(type(i) is not int or not 0 <= i < len(schedule) for i in indices)):
        raise ValueError("smoke requires 1..8 explicit in-range schedule indices")
    output = Path(output_dir).resolve()
    if output.exists():
        raise FileExistsError("smoke requires a fresh output directory")
    device = torch.device(config.get("device", "cuda:0"))
    if device.type != "cuda" or not torch.cuda.is_available():
        raise ValueError("GPU smoke requires an available CUDA device")
    output.mkdir(parents=True)
    started = time.perf_counter()
    runner = build_runner(config)
    runner.memory.train()
    initialization_sha256 = parameter_digest(runner.memory)
    initial_up_audit = up_projection_audit(runner.memory.reader)
    optimizer = torch.optim.AdamW(runner.memory.parameters(), lr=config["training"]["learning_rate"],
                                 weight_decay=config["training"]["weight_decay"])
    torch.cuda.synchronize(device)
    load_seconds = time.perf_counter() - started
    geometry_start = time.perf_counter()
    qa = next((schedule[i] for i in indices if schedule[i]["kind"] == "qa"), None)
    qa_examples = list(resolve_questions(qa, schedule.worlds)) if qa else []
    qa_example = qa_examples[0] if qa_examples else None
    fixed = None
    trajectory = []
    if (len(qa_examples) == 4 and len({q.get('world_id') for q in qa_examples}) == 1
            and all(q.get('family') == 'controlled_relation_time' and q['question'].get('kind') == 'memory'
                    for q in qa_examples)):
        fixed = FixedWorldProbe(runner, qa_examples)
    if fixed is not None:
        geometry, initial_pairs = fixed.measure(runner, 0)
        trajectory.append(initial_pairs)
    else:
        geometry = initial_geometry(runner, qa_example) if qa_example else None
    torch.cuda.synchronize(device)
    geometry_seconds = time.perf_counter() - geometry_start
    binding = BindingProbe(runner, qa_example) if fixed else None
    binding_history = []
    def measure_binding(step, factorial):
        begin = time.perf_counter()
        with torch.random.fork_rng(devices=[device]):
            entry = binding.measure(runner, step, factorial=factorial)
        torch.cuda.synchronize(device)
        entry['seconds_excluded_from_update'] = time.perf_counter() - begin
        binding_history.append(entry)
        return entry
    if binding:
        measure_binding(0, True)
    if fixed is not None:
        initial_pairs['seconds_including_initial_geometry'] = geometry_seconds
    torch.cuda.empty_cache()
    rows = []
    try:
        with (output / "updates.jsonl").open("x", encoding="utf-8") as log:
            for index in indices:
                record = schedule[index]
                torch.cuda.reset_peak_memory_stats(device)
                torch.cuda.synchronize(device)
                start = time.perf_counter()
                measured = train_update(runner, optimizer, record,
                    gradient_clip=config["training"]["gradient_clip"],
                    worlds=schedule.worlds, episodes=schedule.episodes)
                if any(not bool(torch.isfinite(parameter).all()) for parameter in runner.memory.parameters()):
                    raise FloatingPointError("smoke optimizer produced nonfinite memory weights")
                torch.cuda.synchronize(device)
                seconds = time.perf_counter() - start
                row = {"schedule_index": index, "sample_id": record["id"],
                    "schedule_record_sha256": canonical_hash(record),
                    "seconds": seconds, "target_tokens_per_second": measured["target_tokens"] / seconds,
                    "peak_allocated_mib": torch.cuda.max_memory_allocated(device) / 2**20,
                    "peak_reserved_mib": torch.cuda.max_memory_reserved(device) / 2**20, **measured}
                audit_start = time.perf_counter()
                row["up_projection_audit"] = up_projection_audit(runner.memory.reader)
                torch.cuda.synchronize(device)
                row["up_projection_audit_seconds_excluded_from_update"] = time.perf_counter() - audit_start
                if not row["up_projection_audit"]["up_gradient_finite"]:
                    raise FloatingPointError("smoke affine projection produced nonfinite gradients")
                if fixed is not None:
                    probe_start = time.perf_counter()
                    _, probe_metrics = fixed.measure(runner, len(rows) + 1)
                    torch.cuda.synchronize(device)
                    probe_metrics['seconds_excluded_from_update'] = time.perf_counter() - probe_start
                    row['fixed_world_probe'] = probe_metrics
                    trajectory.append(probe_metrics)
                    if binding:
                        row['binding_probe'] = measure_binding(len(rows)+1, len(rows)+1==len(indices))
                rows.append(row)
                log.write(json.dumps(row, allow_nan=False) + "\n")
                log.flush()
        generation_replay = None
        if qa_example:
            with torch.no_grad():
                state = runner.write_sources(qa_example["source_blocks"])
                question = qa_example["question"]
                cached = runner.generate(state, question, max_new_tokens=8, use_cache=True)["token_ids"]
                full = runner.generate(state, question, max_new_tokens=8, use_cache=False)["token_ids"]
                if cached != full:
                    raise ValueError(f"8B cached/full greedy generations differ: {cached} vs {full}")
                generation_replay = {"max_new_tokens": 8, "cached_token_ids": cached,
                                     "full_token_ids": full, "world_id": qa_example.get("world_id")}
        summary = {"schema": "bucket_delta_cuda_smoke_v1", "status": "passed",
            "device": str(device), "gpu": torch.cuda.get_device_name(device),
            "gpu_total_mib": torch.cuda.get_device_properties(device).total_memory / 2**20,
            "torch": str(torch.__version__), "model_load_seconds": load_seconds,
            "readout_arm": runner.readout_arm,
            "trainable_parameters": sum(p.numel() for p in runner.memory.parameters() if p.requires_grad),
            "initialization_sha256": initialization_sha256,
            "final_trainable_parameters_sha256": parameter_digest(runner.memory),
            "h1_center_calibration": getattr(runner, "h1_center_calibration", None),
            "binding_probe_trajectory": binding_history,
            "fixed_world_probe": None if fixed is None else {
                **fixed.sampling, 'sampling_sha256': canonical_hash(fixed.sampling),
                'normalization_control': 'same initialized trainable weights and pre-injection h1; V10 single normalization',
                'timing_scope': 'training peaks and timers sampled before fixed-world replay; subsequent reserved memory may include reusable blocks allocated by earlier probe passes',
                'trajectory': trajectory},
            "initial_up_projection_audit": initial_up_audit,
            "initial_geometry": geometry, "initial_geometry_seconds": geometry_seconds,
            "generation_replay": generation_replay,
            "model_path": config["model_path"], "require_8b": config.get("require_8b", True),
            "contract_sha256": canonical_hash(contract), "updates": rows,
            "frozen_backbone_has_gradients": any(p.grad is not None for p in runner.backbone.base.parameters()),
            "validation_executed": False, "test_executed": False,
            "paired_experiment_started": False}
    except Exception as error:
        summary = {"schema": "bucket_delta_cuda_smoke_v1", "status": "failed",
            "completed_updates": len(rows), "error": type(error).__name__ + ": " + str(error)}
        (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        raise
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return summary
