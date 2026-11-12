"""Read-only natural-validation drift for a completed E0/E1 training run.

Reconstruct the saved method instead of accepting method overrides. Four held-out
worlds use disjoint, evenly spaced validation segments. Logits at each of the
128 observed positions describe the next-token distribution; no target labels,
generation, optimization, or natural-text writes are used.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import torch
from torch.nn import functional as F

from looped_delta_ngram.memory.v4 import KeyFrequency, NORMALIZATION, TokenNormalizer, V4Memory
from looped_delta_ngram.model import Pilot
from tiny_native_binding_probe import tensor_hash
from train_v4_e01 import (ENCODING_PREFIX, Runner, SCHEMA, validate_method_contract,
                          validate_selected_checkpoint, validation_from_config,
                          configure_pooling, core_writer_hash, pool_state_receipt)
from v4_e01_data import load_families, make_schedule


EVAL_SCHEMA = "v4_natural_validation_drift_v1"
SEPARATOR = "\n\n"


def sha(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def dump(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def canonical(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def validate_pool(path, manifest_path):
    """Accept only the previously held-out validation artifact and its exact bytes."""
    path, manifest_path = Path(path), Path(manifest_path)
    manifest = read_json(manifest_path)
    expected = manifest.get("outputs", {}).get("validation.npy")
    if not expected:
        raise ValueError("pool manifest does not identify validation.npy")
    digest = sha(path)
    if path.stat().st_size != expected["bytes"] or digest != expected["sha256"]:
        raise ValueError("validation pool bytes/SHA differ from the recorded manifest")
    pool = np.load(path, mmap_mode="r", allow_pickle=False)
    if pool.ndim != 2 or pool.shape[1] != 128 or pool.dtype != np.int32:
        raise ValueError("expected an int32 validation pool with 128-token rows")
    if (len(pool) != manifest["validation"]["segments"]
            or pool.size != manifest["validation"]["tokens"]):
        raise ValueError("validation pool shape differs from manifest validation counts")
    return pool, {
        "path": str(path.resolve()), "sha256": digest, "bytes": path.stat().st_size,
        "manifest_path": str(manifest_path.resolve()), "manifest_sha256": sha(manifest_path),
        "segments": len(pool), "tokens": int(pool.size), "segment_tokens": 128,
        "manifest_tokenizer_identity": manifest.get("tokenizer_identity"),
        "role": manifest["validation"].get("role"),
        "training_overlap_after_filter": manifest["validation"].get("train_overlap_after_filter"),
    }


def segment_indices(pool_size, worlds, segments_per_world):
    """Cover the whole ordered pool, interleaving assignments across worlds."""
    total = worlds * segments_per_world
    if worlds < 1 or segments_per_world < 1 or pool_size < total:
        raise ValueError("positive counts and at least one unique segment per requested sample are required")
    # Integer arithmetic fixes the exact sample across NumPy/platform versions.
    chosen = [0] if total == 1 else [i * (pool_size - 1) // (total - 1) for i in range(total)]
    if len(set(chosen)) != total:
        raise RuntimeError("segment selection unexpectedly repeated an index")
    return [chosen[world::worlds] for world in range(worlds)]


def normalize_saved_contract(contract):
    result = dict(contract)
    if result.get("schema") == SCHEMA:
        result.setdefault("qa_batch_size", 1)
    return result


def validate_validation_steps(history, executed, every):
    """Retain legitimate extra time-limit evaluations across a resumed run."""
    steps = [row['step'] for row in history]
    required = {0, executed, *range(every, executed+1, every)}
    if (not steps or any(type(step) is not int or not 0 <= step <= executed for step in steps)
            or steps != sorted(set(steps)) or steps[0] != 0 or steps[-1] != executed
            or not required.issubset(steps)):
        raise ValueError('validation history must include step zero, scheduled intervals, and the last step in order')


def reconstruct(run_dir, device_override=None):
    """Bind every recorded method/data/DF field before loading the final W1."""
    run_dir = Path(run_dir).resolve()
    config = read_json(run_dir / "config.json")
    saved_contract = read_json(run_dir / "method_contract.json")
    data_manifest = read_json(run_dir / "data_manifest.json")
    initialization = read_json(run_dir / "initialization.json")
    summary = read_json(run_dir / "summary.json")
    last_checkpoint = torch.load(run_dir / "final.pt", map_location="cpu", weights_only=False)
    selection_enabled = bool(config.get("validation_every", 0))
    checkpoint_path = run_dir / ("best.pt" if selection_enabled else "final.pt")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False) if selection_enabled else last_checkpoint
    if summary.get("status") != "complete":
        raise ValueError("natural drift requires a completed training run")
    if not (config["arm"] == saved_contract["arm"] == checkpoint["arm"] == last_checkpoint["arm"] == summary["arm"]):
        raise ValueError("run artifacts disagree about the experiment arm")
    if selection_enabled:
        if not (last_checkpoint["step"] == summary["updates"] == summary.get("executed_updates") <= config["updates"]):
            raise ValueError("last training checkpoint differs from the declared executed update budget")
        if summary.get("evaluation_checkpoint") != "best.pt" or summary.get("last_training_checkpoint") != "final.pt":
            raise ValueError("validation-selected run does not identify best and last checkpoints")
        state = validate_selected_checkpoint(last_checkpoint, checkpoint, normalize_saved_contract(saved_contract))
        if summary.get("validation_selection") != state or last_checkpoint["loss_tokens"] != summary["loss_tokens"]:
            raise ValueError("training summary differs from the saved selection or executed token budget")
        if not (checkpoint["step"] == summary.get("selected_step") and checkpoint["loss_tokens"] == summary.get("selected_loss_tokens")):
            raise ValueError("selected checkpoint step or token budget differs from the summary")
        if tensor_hash(last_checkpoint["writer"].items()) != summary["final_W1_sha256"]:
            raise ValueError("last training writer differs from the summary")
        history = [json.loads(line) for line in (run_dir/"validation_history.jsonl").read_text(encoding="utf-8").splitlines()]
        if history != state["history"] or read_json(run_dir/"validation_contract.json") != saved_contract.get("selection"):
            raise ValueError("validation selection history or contract changed")
        every = saved_contract["selection"]["every"]
        validate_validation_steps(history, summary["executed_updates"], every)
        for row in history:
            if sha(run_dir/row["raw_file"]) != row["raw_sha256"]:
                raise ValueError("raw validation loss evidence changed")
        if sha(run_dir/"validation_empty_initial.json") != last_checkpoint.get("validation_empty_initial_sha256"):
            raise ValueError("initial empty-memory sentinel changed")
        if summary.get("termination_reason") == "validation_patience":
            if not history[-1]["patience_stop"] or history[-1]["step"] != summary["executed_updates"]:
                raise ValueError("early-stop summary is not supported by validation history")
        elif summary.get("termination_reason") != "max_updates" or summary["executed_updates"] != config["updates"]:
            raise ValueError("completed validation-selected run has an invalid termination reason")
    elif not (checkpoint["step"] == summary["updates"] == config["updates"]):
        raise ValueError("final checkpoint did not complete the declared update budget")
    if config["schema"] != SCHEMA or checkpoint.get("schema") != SCHEMA or last_checkpoint.get("schema") != SCHEMA:
        raise ValueError("unsupported E0/E1 training schema")
    validate_method_contract(checkpoint, normalize_saved_contract(saved_contract))
    validate_method_contract(last_checkpoint, normalize_saved_contract(saved_contract))
    dataset = Path(config["dataset"])
    if sha(dataset) != saved_contract["dataset_sha256"]:
        raise ValueError("source dataset changed after training")
    train, evaluation, actual_manifest = load_families(dataset,
        train_worlds=config["train_worlds"], eval_worlds=config["eval_worlds"],
        holdout_worlds=config["holdout_worlds"])
    if actual_manifest != data_manifest:
        raise ValueError("training or held-out world partition differs from the saved run")
    _, selection_contract = validation_from_config(config, dataset)
    schedule = make_schedule(train, config["updates"], config["seed"], paired=config["arm"] != "e0")
    schedule_sha = hashlib.sha256(json.dumps(schedule, sort_keys=True).encode()).hexdigest()
    if not (schedule_sha == config["schedule_sha256"] == checkpoint["schedule_sha256"] == last_checkpoint["schedule_sha256"]):
        raise ValueError("training schedule contract differs")
    if schedule != read_json(run_dir / "schedule.json"):
        raise ValueError("saved schedule differs from its declared data and seed")
    device = config["device"] if device_override is None else device_override
    pilot = Pilot(config["model"], device, "recompose", config["seed"], config["writer_bundle"],
                  score_mode="cosine", temperature=.2, gate_policy="question_only")
    pilot.requires_grad_(False).eval()
    pilot.no_recall = pilot.no_d2 = pilot.no_d3 = True
    normalizer = TokenNormalizer(pilot.tokenizer)
    frequency_path = Path(config["frequencies"]) if config.get("frequencies") else None
    frequency_sha = sha(frequency_path) if frequency_path else None
    if frequency_sha != saved_contract.get("frequency_file_sha256"):
        raise ValueError("frequency file changed after training")
    memory = None
    if config["arm"] != "e0":
        frequencies = KeyFrequency.load(frequency_path, normalizer) if frequency_path else None
        memory = V4Memory.from_m1(pilot.mem.W1, normalizer, c_max=config["c_max"],
            epsilon=config["epsilon"], frequencies=frequencies,
            idf_enabled=config["arm"] == "e1-idf").to(pilot.device)
        memory.requires_grad_(False).eval()
    initial_core_hash = core_writer_hash(memory.W1 if memory is not None else pilot.mem.W1)
    pool_contract = configure_pooling(pilot, memory, kind=config.get('pooling', 'block'),
        calibration=config.get('pool_calibration'), model_path=config['model'])
    runner = Runner(pilot, memory, cache_sources=config["cache_sources"], pooling=config.get('pooling', 'block'))
    initial_hash = tensor_hash(runner.writer.state_dict().items())
    expected_supervision = (
        "mean of two question-level mean continuation CEs; supplied Recall excluded, Answer and EOS included"
        if not runner.e1 else
        "all tokens of eight paired continuations weighted equally; supervised Recall, Answer and EOS included")
    current_contract = {
        "schema": SCHEMA, "arm": config["arm"], "dataset_sha256": actual_manifest["dataset_sha256"],
        "training_world_ids_sha256": hashlib.sha256(json.dumps(actual_manifest["train_world_ids"]).encode()).hexdigest(),
        "model": pilot.writer_receipt["model"],
        "M1_writer_tensor_sha256": pilot.writer_receipt["writer_tensor_sha256"],
        "initial_migrated_writer_sha256": initial_core_hash,
        "source_blocks": "whole world" if runner.e1 else "per fact",
        "source_prefix": ENCODING_PREFIX if runner.e1 else "",
        "prefix_address_policy": "encoding only; zero prefix reads, no cross-prefix key, no prefix writes",
        "encoder_policy": "empty-memory cache; nonempty state online; frozen features detached" if runner.e1 else
            "unpatched per-fact encoder; state-independent frozen cache",
        "reader": "verified normalized longest suffix 3/2/1, direct single row" if runner.e1 else
            "historical raw 2/3 summed divided by sqrt(2)",
        "target_cap": {"c_max": config["c_max"], "epsilon": config["epsilon"],
                       "idf": config["arm"] == "e1-idf",
                       "operator": "smooth target cap before gate; mean update"} if runner.e1 else None,
        "normalization": NORMALIZATION if runner.e1 else None,
        "normalizer_vocabulary_sha256": normalizer.vocabulary_fingerprint() if runner.e1 else None,
        "frequency_file_sha256": frequency_sha, "supervision": expected_supervision,
        "paired_all_queries": runner.e1, "qa_batch_size": config.get("qa_batch_size", 1),
    }
    if selection_contract is not None:
        current_contract["selection"] = selection_contract
    if pool_contract is not None:
        current_contract['pooling'] = pool_contract
    validate_method_contract(checkpoint, current_contract)
    if current_contract != normalize_saved_contract(saved_contract):
        raise ValueError("on-disk method contract differs from the reconstructed runtime")
    if config["loss"] != expected_supervision:
        raise ValueError("saved config loss differs from the saved method")
    for key in ("source_blocks", "source_prefix"):
        if config[key] != current_contract[key]:
            raise ValueError(f"saved config {key} differs from the saved method")
    if not (initial_hash == initialization["initial_W1_sha256"] == checkpoint["initial_writer_sha256"] == last_checkpoint["initial_writer_sha256"]):
        raise ValueError("M1 initialization or three-head migration changed")
    if pool_contract is not None:
        if (initialization.get('initial_core_W1_sha256') != initial_core_hash
                or initialization.get('initial_pool_state_sha256') != pool_contract['initial_pool_state_sha256']
                or checkpoint.get('initial_core_writer_sha256') != initial_core_hash
                or last_checkpoint.get('initial_core_writer_sha256') != initial_core_hash
                or checkpoint.get('initial_pool_state_sha256') != pool_contract['initial_pool_state_sha256']
                or last_checkpoint.get('initial_pool_state_sha256') != pool_contract['initial_pool_state_sha256']):
            raise ValueError('core writer or pool initialization receipt changed')
    active_ids = {id(p) for p in runner.writer.parameters()}
    addons = [(name, value) for name, value in pilot.named_parameters()
              if not name.startswith("base.") and id(value) not in active_ids]
    if tensor_hash(addons) != initialization["frozen_addons_sha256"]:
        raise ValueError("frozen memory/readout parameters differ from the training initialization")
    if pool_contract is not None:
        runner.writer.load_state_dict(last_checkpoint['writer'], strict=True)
        last_pool_state = pool_state_receipt(runner.writer, pool_contract)
        if (last_checkpoint.get('pool_state') != last_pool_state
                or last_pool_state['pool_state_sha256'] != summary.get('final_pool_state_sha256')
                or last_pool_state['core_writer_sha256'] != summary.get('final_core_W1_sha256')
                or last_pool_state['kappa'] != summary.get('final_kappa')):
            raise ValueError('last pool state differs from its checkpoint or training summary')
    runner.writer.load_state_dict(checkpoint["writer"], strict=True)
    loaded_pool_state = pool_state_receipt(runner.writer, pool_contract)
    if pool_contract is not None:
        if checkpoint.get('pool_state') != loaded_pool_state:
            raise ValueError('evaluated pool state differs from its checkpoint receipt')
        label = 'selected' if selection_enabled else 'final'
        if (loaded_pool_state['pool_state_sha256'] != summary.get(label+'_pool_state_sha256')
                or loaded_pool_state['core_writer_sha256'] != summary.get(label+'_core_W1_sha256')
                or loaded_pool_state['kappa'] != summary.get(label+'_kappa')):
            raise ValueError('evaluated pool state differs from the training summary')
    runner.writer.requires_grad_(False).eval()
    final_hash = tensor_hash(runner.writer.state_dict().items())
    expected_writer_hash = summary["selected_W1_sha256"] if selection_enabled else summary["final_W1_sha256"]
    if final_hash != expected_writer_hash:
        raise ValueError("evaluated writer differs from the completed training summary")
    runtime_receipt = {
        "run_dir": str(run_dir), "arm": config["arm"], "checkpoint_step": checkpoint["step"],
        "checkpoint_sha256": sha(checkpoint_path), "writer_sha256": final_hash,
        "method_contract_sha256": canonical(current_contract),
        "config_sha256": sha(run_dir / "config.json"),
        "data_manifest_sha256": sha(run_dir / "data_manifest.json"),
        "dataset_sha256": actual_manifest["dataset_sha256"],
        "training_schedule_sha256": schedule_sha, "frequency_file_sha256": frequency_sha,
        "M1_writer_tensor_sha256": pilot.writer_receipt["writer_tensor_sha256"],
        "initial_writer_sha256": initial_hash,
        "normalizer_vocabulary_sha256": normalizer.vocabulary_fingerprint(),
        "tokenizer_json_sha256": sha(Path(config["model"]) / "tokenizer.json"),
        "model_config_sha256": sha(Path(config["model"]) / "config.json"),
        "declared_model": pilot.writer_receipt["model"],
        "device": str(pilot.device), "training_device": config["device"],
        "training_runner_sha256": config["source_sha256"],
        "evaluation_runner_sha256": sha(Path(__file__).with_name("train_v4_e01.py")),
        "runtime_compatibility": "all saved method/data/frequency/initial and final writer contracts verified",
    }
    if selection_enabled:
        runtime_receipt.update(checkpoint_file="best.pt", selected_step=checkpoint["step"],
            selected_loss_tokens=checkpoint["loss_tokens"], executed_updates=summary["executed_updates"],
            last_training_checkpoint_sha256=sha(run_dir/"final.pt"),
            validation_selection_contract_sha256=canonical(selection_contract),
            validation_best_ce=summary["validation_selection"]["best_ce"],
            runtime_compatibility="saved method, data, validation selection, last and selected checkpoint contracts verified")
    if pool_contract is not None:
        runtime_receipt.update(pooling=config['pooling'], **loaded_pool_state,
            pool_calibration_file_sha256=pool_contract['calibration_file_sha256'],
            pool_calibration_contract_sha256=pool_contract['calibration_contract_sha256'])
    return runner, evaluation, actual_manifest, runtime_receipt, addons


def distribution_metrics(reference_logits, candidate_logits):
    """KL(reference || candidate), with FP32 log-softmax and FP64 reduction."""
    if reference_logits.ndim != 2 or reference_logits.shape != candidate_logits.shape:
        raise ValueError("distribution logits must have the same [positions,vocabulary] shape")
    reference_log = F.log_softmax(reference_logits.float(), dim=-1)
    candidate_log = F.log_softmax(candidate_logits.float(), dim=-1)
    per_token = (reference_log.exp() * (reference_log - candidate_log)).sum(-1, dtype=torch.float64)
    if not bool(torch.isfinite(per_token).all()):
        raise RuntimeError("nonfinite natural-text drift")
    return {"tokens": len(per_token), "kl_sum": float(per_token.sum()),
            "kl_max": float(per_token.max()),
            "top1_flips": int((reference_logits.argmax(-1) != candidate_logits.argmax(-1)).sum())}


def read_counts(runner, state, ids):
    counts = {str(order): 0 for order in (1, 2, 3)}
    any_hits, rejections = 0, 0
    if runner.e1:
        for item in runner.trace(state, ids):
            if item["order"]:
                counts[str(item["order"])] += 1
                any_hits += 1
            rejections += item["collision_rejections"]
        policy = "exclusive longest verified suffix; order rates sum to any-hit rate"
    else:
        mem = runner.pilot.mem
        for pos in range(len(ids)):
            hit = False
            for head in range(mem.config.num_heads):
                order = mem.order(head)
                if pos + 1 >= order:
                    row = (head, mem.hash_row(ids[:pos + 1], head))
                    if row in state.delta:
                        counts[str(order)] += 1
                        hit = True
            any_hits += int(hit)
        policy = "historical raw bucket occupancy without key verification; 2/3 hits can overlap"
    return {"counts_by_order": counts, "any_hit_tokens": any_hits,
            "collision_rejections": rejections, "policy": policy}


def aggregate(rows):
    tokens = sum(row["tokens"] for row in rows)
    if not tokens:
        raise ValueError("cannot aggregate an empty drift sample")
    result = {"segments": len(rows), "tokens": tokens,
              "empty_hidden_exact": all(row["empty_hidden_exact"] for row in rows)}
    for reference in ("base", "fullcontext"):
        kl_sum = sum(row[f"{reference}_to_memory"]["kl_sum"] for row in rows)
        flips = sum(row[f"{reference}_to_memory"]["top1_flips"] for row in rows)
        result[f"{reference}_to_memory"] = {
            "kl_sum": kl_sum, "mean_kl_per_token": kl_sum / tokens,
            "max_token_kl": max(row[f"{reference}_to_memory"]["kl_max"] for row in rows),
            "top1_flips": flips, "top1_flip_rate": flips / tokens,
        }
    counts = {str(order): sum(row["reads"]["counts_by_order"][str(order)] for row in rows)
              for order in (1, 2, 3)}
    any_hits = sum(row["reads"]["any_hit_tokens"] for row in rows)
    result["reads"] = {
        "counts_by_order": counts, "rates_by_order": {key: value / tokens for key, value in counts.items()},
        "any_hit_tokens": any_hits, "any_hit_rate": any_hits / tokens,
        "collision_rejections": sum(row["reads"]["collision_rejections"] for row in rows),
        "policy": rows[0]["reads"]["policy"],
    }
    return result


@torch.no_grad()
def evaluate_segment(runner, state, record, segment, index):
    ids = [int(token) for token in segment]
    embeddings = runner.pilot.embeddings(ids)
    base_hidden, _ = runner.pilot.run_base(embeddings)
    empty_hidden, _ = runner.pilot.run_base(embeddings, residual=runner.native(runner.empty(), ids))
    if not torch.equal(base_hidden, empty_hidden):
        raise RuntimeError(f"empty memory changed hidden states at natural segment {index}")
    memory_hidden, _ = runner.pilot.run_base(embeddings, residual=runner.native(state, ids))
    # Preserve the exact source and segment token arrays; do not retokenize a
    # text concatenation whose boundary merges could change the evidence.
    prefix = list(record["ids"]) + runner.pilot.ids(SEPARATOR)
    full_hidden, _ = runner.pilot.run_base(runner.pilot.embeddings(prefix + ids))
    full_hidden = full_hidden[len(prefix):]
    metrics = {name: {"kl_sum": 0.0, "kl_max": float("-inf"), "top1_flips": 0}
               for name in ("base", "fullcontext")}
    for start in range(0, len(ids), 32):
        stop = min(start + 32, len(ids))
        memory_logits = runner.pilot.logit(memory_hidden[start:stop])
        for reference, hidden in (("base", base_hidden), ("fullcontext", full_hidden)):
            part = distribution_metrics(runner.pilot.logit(hidden[start:stop]), memory_logits)
            metrics[reference]["kl_sum"] += part["kl_sum"]
            metrics[reference]["kl_max"] = max(metrics[reference]["kl_max"], part["kl_max"])
            metrics[reference]["top1_flips"] += part["top1_flips"]
    return {"world_id": record["world_id"], "segment_index": int(index), "tokens": len(ids),
            "segment_ids_sha256": hashlib.sha256(np.asarray(ids, dtype="<i4").tobytes()).hexdigest(),
            "fullcontext_prefix_tokens": len(prefix), "empty_hidden_exact": True,
            "base_to_memory": metrics["base"], "fullcontext_to_memory": metrics["fullcontext"],
            "reads": read_counts(runner, state, ids)}


def self_test():
    reference = torch.log(torch.tensor([[0.8, 0.2], [0.2, 0.8]]))
    candidate = torch.log(torch.tensor([[0.5, 0.5], [0.9, 0.1]]))
    zero = distribution_metrics(reference, reference)
    assert zero["kl_sum"] == 0 and zero["top1_flips"] == 0
    result = distribution_metrics(reference, candidate)
    expected = sum(p * np.log(p / q) for p, q in ((.8, .5), (.2, .5), (.2, .9), (.8, .1)))
    assert abs(result["kl_sum"] - expected) < 1e-6 and result["top1_flips"] == 1
    chosen = segment_indices(45032, 4, 16)
    assert all(len(items) == 16 for items in chosen)
    assert len({index for items in chosen for index in items}) == 64
    fake_rows = [{"tokens": n, "empty_hidden_exact": True,
        "base_to_memory": {"kl_sum": v * n, "kl_max": v, "top1_flips": n // 2},
        "fullcontext_to_memory": {"kl_sum": v * n, "kl_max": v, "top1_flips": n // 2},
        "reads": {"counts_by_order": {"1": n, "2": 0, "3": 0}, "any_hit_tokens": n,
                  "collision_rejections": 0, "policy": "test"}}
        for n, v in ((2, 1.0), (6, 3.0))]
    assert aggregate(fake_rows)["base_to_memory"]["mean_kl_per_token"] == 2.5
    print(json.dumps({"status": "passed", "checks": ["KL direction and magnitude", "exact-zero identity",
          "top1 flips", "nonoverlapping deterministic sampling", "token-weighted aggregation"]}))


def main():
    if sys.argv[1:] == ["--self-test"]:
        self_test()
        return
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--pool", type=Path, required=True)
    p.add_argument("--pool-manifest", type=Path, required=True)
    p.add_argument("--worlds", type=int, default=4)
    p.add_argument("--segments-per-world", type=int, default=16)
    p.add_argument("--device", help="execution device only; recorded training method cannot be overridden")
    p.add_argument("--out", type=Path, required=True, help="new output directory")
    args = p.parse_args()
    if args.worlds < 1 or args.segments_per_world < 1:
        p.error("world and segment counts must be positive")
    if args.out.exists():
        raise FileExistsError(args.out)
    started = time.monotonic()
    pool, pool_receipt = validate_pool(args.pool, args.pool_manifest)
    chosen = segment_indices(len(pool), args.worlds, args.segments_per_world)
    runner, evaluation, data_manifest, runtime, addons = reconstruct(args.run_dir, args.device)
    families = evaluation.get("new_world", [])[:args.worlds]
    if len(families) != args.worlds:
        raise ValueError("saved new_world evaluation partition contains too few held-out worlds")
    world_ids = [family["base"]["world_id"] for family in families]
    if set(world_ids) & set(data_manifest["train_world_ids"]):
        raise RuntimeError("natural drift source world leaked into writer training")
    if len(set(world_ids)) != len(world_ids):
        raise RuntimeError("repeated source world")
    for family in families:
        record = family["base"]
        if runner.pilot.ids(record["text"]) != record["ids"]:
            raise ValueError("held-out source IDs differ from the loaded model tokenizer")
    args.out.mkdir(parents=True)
    receipt = {"schema": EVAL_SCHEMA, "status": "running", "runtime": runtime, "pool": pool_receipt,
        "selection": {"world_ids": world_ids, "segments_by_world": dict(zip(world_ids, chosen)),
            "rule": "first saved new_world families; globally evenly spaced unique validation indices, round-robin assigned to worlds",
            "worlds": args.worlds, "segments_per_world": args.segments_per_world},
        "fullcontext": {"source": "original whole-world token IDs", "separator": SEPARATOR,
            "separator_ids": runner.pilot.ids(SEPARATOR), "segment_ids_preserved": True,
            "sparse_memory_enabled": False},
        "prediction_positions": "next-token distribution after each observed segment token, including position 127",
        "metric_precision": "FP32 log-softmax and probability products, FP64 reduction; tiny signed rounding errors retained",
        "source_script_sha256": sha(__file__), "optimizer_steps": 0,
        "selection_uses_results": False, "pass_threshold": None,
        "limits": ["64 segments at default settings; descriptive drift sample, not a global drift guarantee",
                   "full-context reference changes context length and token positions",
                   "historical backbone weight-file digests are not present in the training method contract; declared model and current config/tokenizer identities are recorded"]}
    dump(args.out / "manifest.json", receipt)
    versions = {name: value._version for name, value in runner.pilot.base.named_parameters()}
    addons_hash = tensor_hash(addons)
    rows, by_world = [], {}
    with torch.no_grad(), (args.out / "segments.jsonl").open("x", encoding="utf-8") as output:
        for family, indices in zip(families, chosen):
            record = family["base"]
            state = runner.write(record).detach()
            world_rows = []
            for index in indices:
                row = evaluate_segment(runner, state, record, pool[index], index)
                output.write(json.dumps(row, ensure_ascii=False) + "\n")
                output.flush()
                rows.append(row)
                world_rows.append(row)
            by_world[record["world_id"]] = {**aggregate(world_rows), "memory": state.metadata(),
                "row_cap_policy": "saved v4 target caps" if runner.e1 else "historical E0 has no v4 target cap"}
            dump(args.out / "progress.json", {"completed_worlds": len(by_world), "total_worlds": len(families),
                "segments": len(rows), "seconds": time.monotonic() - started})
            print(json.dumps({"event": "natural_drift_world_complete", "world_id": record["world_id"],
                "segments": len(indices), "seconds": time.monotonic() - started}), flush=True)
    if versions != {name: value._version for name, value in runner.pilot.base.named_parameters()}:
        raise RuntimeError("frozen backbone changed during read-only drift evaluation")
    if tensor_hash(addons) != addons_hash or tensor_hash(runner.writer.state_dict().items()) != runtime["writer_sha256"]:
        raise RuntimeError("writer or frozen addon parameters changed during drift evaluation")
    total = aggregate(rows)
    world_mean = {reference: {
        "mean_kl_per_token": sum(value[reference]["mean_kl_per_token"] for value in by_world.values()) / len(by_world),
        "top1_flip_rate": sum(value[reference]["top1_flip_rate"] for value in by_world.values()) / len(by_world),
        } for reference in ("base_to_memory", "fullcontext_to_memory")}
    result = {"schema": EVAL_SCHEMA, "status": "complete", "arm": runtime["arm"],
        "global_token_weighted": total, "world_means": world_mean, "by_world": by_world,
        "runtime": runtime, "pool": pool_receipt, "selection": receipt["selection"],
        "empty_hidden_exact": total["empty_hidden_exact"], "parameter_versions_and_writer_hash_unchanged": True,
        "optimizer_steps": 0, "pass_threshold": None, "elapsed_seconds": time.monotonic() - started,
        "max_cuda_memory_bytes": torch.cuda.max_memory_allocated(runner.pilot.device) if runner.pilot.device.type == "cuda" else None,
        "limits": receipt["limits"]}
    dump(args.out / "summary.json", result)
    receipt.update(status="complete", completed_segments=len(rows), elapsed_seconds=result["elapsed_seconds"])
    dump(args.out / "manifest.json", receipt)
    print(json.dumps({"status": "complete", "global_token_weighted": total,
                      "elapsed_seconds": result["elapsed_seconds"]}), flush=True)
    runner.close()


if __name__ == "__main__":
    main()
