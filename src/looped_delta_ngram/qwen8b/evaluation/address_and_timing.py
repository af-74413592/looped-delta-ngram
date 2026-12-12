"""Model-free address simulation of the chain, plus CPU write-cost timing at its row counts.

Part A replays the exact n-gram addressing (3 orders x 16,384 buckets, full-key
check, last distinct key wins inside a block, a different key replaces a row)
over the 35,000 sources. It distinguishes uninterrupted row lifetimes from a
key returning after replacement. No budget pruning or decoding is simulated.

Part B fills tiny-model states to the simulated end-of-SME and end-of-chain row
sets (values copied from real written rows) and times one write, native versus
fast path, plus the Mean-Slot decode guard at the real 4,096-d row width.
These CPU measurements do not estimate real-model peak memory.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import platform
import time

import torch

from . import chain as chain_module, fast_paths
from .prepare_inputs import load_inputs


def _lifetimes(written, live_at_end, ended_at, row_key, started_at):
    """Partition current matches by their history since this task ended.

    A→B→A in a later task resets the row's start, even if both replacements
    happen between snapshots. Rewriting A directly keeps its lifetime.
    """
    present = {(row, key) for row, key in written if row_key.get(row) == key}
    still_present = present & live_at_end
    continuous = sum(started_at[row] <= ended_at for row, _ in still_present)
    return {"written_pairs": len(written), "alive_at_task_end": len(live_at_end),
            "present_now": len(present), "continuous_since_task_end": continuous,
            "continuous_rate": round(continuous / len(live_at_end), 4) if live_at_end else None,
            "reappeared_after_replacement": len(still_present) - continuous,
            "absent_at_task_end_now_present": len(present) - len(still_present)}


def simulate(inputs, tokenizer):
    from ...common.addressing import ExactAddressing, TokenNormalizer
    from ...common.text import question_prompt, tokenize_source_blocks
    normalizer = TokenNormalizer(tokenizer)
    addressing = ExactAddressing(normalizer, buckets=16384, orders=(1, 2, 3))
    row_key, snapshots, stages = {}, {}, []
    cohorts, started_at = {}, {}
    tasks = inputs["content"]["tasks"]
    for stage, task in enumerate(tasks, 1):
        new = replaced = rewritten = events = dropped = 0
        pairs = set()
        keys = Counter()
        for source in task["sources"]:
            ids, = tokenize_source_blocks(tokenizer, [source["text"]])
            resolution = addressing.resolve_writes(ids)
            events += len(resolution.events)
            dropped += resolution.dropped_events
            for row, key in resolution.winners.items():
                keys[key] += 1
                old = row_key.get(row)
                if old is None:
                    new += 1
                elif old != key:
                    replaced += 1
                else:
                    rewritten += 1
                if old != key:
                    started_at[row] = stage
                row_key[row] = key
                pairs.add((row, key))
        live_at_end = {(row, key) for row, key in pairs if row_key[row] == key}
        cohorts[task["task"]] = (pairs, live_at_end, stage)
        lifetimes = {name: _lifetimes(*cohort, row_key, started_at) for name, cohort in cohorts.items()}
        # Historical field retains the original all-written denominator.
        survival = {name: round(stats["present_now"] / stats["written_pairs"], 4)
                    for name, stats in lifetimes.items()}

        def hit_rate(probes):
            hits = total = 0
            for probe in probes:
                ids = tokenizer.encode(question_prompt(tokenizer, probe["question"], arm="R"), add_special_tokens=False)
                rows = addressing.read_rows(ids, row_key)
                hits += sum(row is not None for row in rows)
                total += len(rows)
            return round(hits / total, 4)
        stages.append({"stage": stage, "task": task["task"], "events": events, "dropped_in_block": dropped,
                       "distinct_keys_written": len(keys), "new_rows": new, "replaced_rows": replaced,
                       "same_key_rewrites": rewritten, "rows": len(row_key),
                       "rows_by_order": dict(sorted(Counter(r[0] + 1 for r in row_key).items())),
                       "survival_of_task_pairs": survival,
                       "task_pair_lifetimes": lifetimes,
                       "prompt_position_hit_rate": {"test": hit_rate([p for t in tasks for p in t["test"]]),
                                                    "seen_written": hit_rate([p for t in tasks[:stage] for p in t["seen"]])}})
        snapshots[stage] = dict(row_key)
        print(json.dumps(stages[-1], ensure_ascii=False), flush=True)
    return stages, snapshots


def texts(inputs, task, count, start=0):
    return [s["text"] for s in inputs["content"]["tasks"][task]["sources"][start:start + count]]


def frequencies(tokenizer, documents):
    """Template n-grams get df ~ N, so the write budget binds and prunes rows."""
    from ...common.addressing import DictKeyFrequency, TokenNormalizer
    from ...common.text import tokenize_source_blocks
    normalizer = TokenNormalizer(tokenizer)
    ids = [chunk for text in documents for chunk in tokenize_source_blocks(tokenizer, [text])]
    return normalizer, DictKeyFrequency.from_documents(normalizer, ids)


def tiny_qwen(tokenizer, seed):
    from transformers import Qwen3Config, Qwen3ForCausalLM
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        config = Qwen3Config(vocab_size=151936, hidden_size=16, intermediate_size=24, num_hidden_layers=2,
                             num_attention_heads=4, num_key_value_heads=2, head_dim=4,
                             max_position_embeddings=2048, attention_dropout=0.0,
                             eos_token_id=tokenizer.eos_token_id)
        config._attn_implementation = "sdpa"
        return Qwen3ForCausalLM(config)


def tiny_mean_slot(tokenizer, documents, arm="R"):
    from ..mean_slot.attention import AttentionSumCapture
    from ..mean_slot.backbone import FrozenQwenPilot
    from ..mean_slot.memory import MeanSlotConfig, MeanSlotMemory
    from ..mean_slot.pooling import BidirectionalExcessAttentionPool
    from ..mean_slot.runner import MeanSlotRunner
    pilot = FrozenQwenPilot(tiny_qwen(tokenizer, 148), tokenizer, "cpu")
    normalizer, table = frequencies(tokenizer, documents)
    memory = MeanSlotMemory(MeanSlotConfig(hidden_size=16, row_dim=16, writer_width=12, head_dim=4, buckets=16384,
                                           c_max=3.0, epsilon=.03), normalizer, table)
    projection = memory.W1.next_token_projection
    del memory.W1.next_token_projection
    memory.W1.add_module("excess_pool", BidirectionalExcessAttentionPool(torch.zeros(512, 512), .2, .2))
    memory.W1.add_module("next_token_projection", projection)
    with torch.no_grad():
        projection.weight.normal_(0, .05, generator=torch.Generator().manual_seed(5))
    capture = AttentionSumCapture(pilot.base.model, expected_layers=2, expected_query_heads=4, expected_kv_heads=2)
    runner = MeanSlotRunner(pilot, memory, arm=arm, attention_capture=capture, cache_sources=2)
    runner.writer.eval()
    return runner


def tiny_bucket(tokenizer, documents, arm="R"):
    from ...common.text import ENCODING_PREFIX
    from ..bucket_delta.backbone import FrozenQwen
    from ..bucket_delta.config import MemoryConfig
    from ..bucket_delta.features import SourceFeatures
    from ..bucket_delta.memory import BucketMemory
    from ..bucket_delta.runner import MemoryRunner
    backbone = FrozenQwen(tiny_qwen(tokenizer, 17), tokenizer)
    normalizer, table = frequencies(tokenizer, documents)
    config = MemoryConfig(hidden_size=16, writer_width=12, head_dim=4, heads=2, value_dim=12, key_dim=4,
                          buckets=16384, cap_max=4.0, cap_frequency_scale=0.1, budget=10.0,
                          fixed_write_beta=(0.8, 0.02))
    features = SourceFeatures(torch.zeros(160, 160), 0.1, 0.1, right_window=4)
    memory = BucketMemory(config, normalizer, table, source_features=features)
    runner = MemoryRunner(backbone, memory, source_prefix=ENCODING_PREFIX, write_block_tokens=128,
                          checkpoint_reader=False, lm_head_chunk_tokens=32, readout_arm=arm)
    memory.eval()
    return runner


def fill_mean(chain, template_state, row_key):
    from ..mean_slot.memory import MeanSlotState
    rows = list(template_state.delta)
    state = MeanSlotState()
    for i, (row, key) in enumerate(row_key.items()):
        source = rows[i % len(rows)]
        state.delta[row] = template_state.delta[source].clone()
        state.scores[row] = template_state.scores[source].clone()
        state.masks[row] = template_state.masks[source].clone()
        state.counts[row] = template_state.counts[source]
        state.row_caps[row] = chain.runner.memory.cap_for_key(key)
        state.row_keys[row] = key
    state.commits, state.events = dict(template_state.commits), dict(template_state.events)
    return state


def fill_bucket(chain, template_state, row_key):
    from dataclasses import replace
    from ..bucket_delta.memory import MemoryState
    memory = chain.runner.memory
    templates = list(template_state.rows.values())
    rows = {}
    for i, (row, key) in enumerate(row_key.items()):
        source = templates[i % len(templates)]
        frequency = memory._frequency(key)
        rows[row] = replace(source, key=key, frequency=frequency,
                            cap=min(memory.config.cap_max, memory.config.cap_frequency_scale / frequency),
                            score=source.score.clone(), mask=source.mask.clone())
    prefill = MemoryState(rows=rows, write_blocks=template_state.write_blocks, events=template_state.events)
    return fast_paths.compact_bucket_write(None, prefill)


def time_writes(chain, state, texts):
    """Time independent writes so a budget eviction cannot shrink later trials."""
    if not texts:
        raise ValueError("at least one timing sample is required")
    started = time.perf_counter()
    for text in texts:
        chain.write(state, text)
    return (time.perf_counter() - started) / len(texts)


def timing(inputs, tokenizer, snapshots, repeats):
    tasks = inputs["content"]["tasks"]
    docs = texts(inputs, 0, 200)
    probe_texts = texts(inputs, 6, repeats, start=4000)
    question = tasks[6]["test"][0]["question"]
    result = {}
    for method in ("mean_slot", "bucket_delta"):
        for stage in (1, 7):
            row_key = snapshots[stage]
            entry = {"rows": len(row_key), "independent_writes": len(probe_texts),
                     "write_start": "same synthetic compact prefill for each sample"}
            for mode in ("native", "fast"):
                if method == "mean_slot":
                    runner = tiny_mean_slot(tokenizer, docs)
                    chain = chain_module.MeanSlotChain(runner, max_new_tokens=8)
                else:
                    runner = tiny_bucket(tokenizer, docs)
                    chain = chain_module.BucketDeltaChain(runner, max_new_tokens=8)
                template = chain.empty()
                for text in texts(inputs, 0, 20):
                    template = chain.write(template, text)
                state = (fill_mean if method == "mean_slot" else fill_bucket)(chain, template, row_key)
                if method == "bucket_delta":
                    entry["prefill_payload_storage"] = fast_paths.bucket_storage_stats(state)
                if mode == "fast":
                    if method == "mean_slot":
                        fast_paths.install_mean_slot(runner)
                    else:
                        fast_paths.install_bucket_delta()
                try:
                    entry[f"{mode}_seconds_per_write"] = round(time_writes(chain, state, probe_texts), 4)
                    tick = time.perf_counter()
                    chain.generate(state, question)
                    entry[f"{mode}_seconds_per_question_8_tokens"] = round(time.perf_counter() - tick, 4)
                finally:
                    if method == "mean_slot":
                        if mode == "fast":
                            fast_paths.uninstall_mean_slot(runner)
                        runner.close()
                    elif mode == "fast":
                        fast_paths.uninstall_bucket_delta()
            result[f"{method}_stage{stage}"] = entry
            print(method, stage, json.dumps(entry), flush=True)
    # Mean-Slot decode guard at the real row width.
    from ..mean_slot.memory import MeanSlotState
    state = MeanSlotState()
    for row, key in snapshots[7].items():
        state.delta[row] = torch.zeros(4096)
        state.scores[row] = torch.zeros(())
        state.masks[row] = torch.ones(())
        state.counts[row], state.row_keys[row], state.row_caps[row] = 1, key, 1.0
    native_guard = fast_paths.NATIVE_MEAN_SLOT_FINGERPRINT
    tick = time.perf_counter()
    native_guard(state)
    native_seconds = time.perf_counter() - tick
    runner = tiny_mean_slot(tokenizer, docs)
    fast_paths.install_mean_slot(runner)
    from ..mean_slot import runner as runner_module
    try:
        tick = time.perf_counter()
        runner_module.state_fingerprint(state)
        structural_seconds = time.perf_counter() - tick
    finally:
        fast_paths.uninstall_mean_slot(runner)
        runner.close()
    result["mean_slot_decode_guard_4096d"] = {"rows": len(snapshots[7]), "native_seconds_per_call": round(native_seconds, 3),
                                              "structural_seconds_per_call": round(structural_seconds, 4),
                                              "calls_per_question": 2}
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--inputs", required=True, help="prepared chain input JSON")
    parser.add_argument("--tokenizer", required=True, help="local Qwen tokenizer directory")
    parser.add_argument("--output", required=True)
    parser.add_argument("--repeats", type=int, default=10)
    args = parser.parse_args(argv)
    if not 1 <= args.repeats <= 1000:
        parser.error("--repeats must be between 1 and 1000")
    from transformers import AutoTokenizer
    torch.set_num_threads(1)
    inputs = load_inputs(args.inputs)
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    stages, snapshots = simulate(inputs, tokenizer)
    result = {"inputs_content_sha256": inputs["content_sha256"], "tokenizer": args.tokenizer,
              "note": ("Addresses omit budget pruning. survival_of_task_pairs measures present keys among "
                       "all written pairs. continuous_rate tracks uninterrupted lifetimes among pairs alive "
                       "at the original task end. Neither measures answer retention. Single-thread timings "
                       "use synthetic compact prefills and a 16-d CPU model. Prefill storage is payload "
                       "only, excluding masks/scores, and does not measure a real run's peak memory."),
              "address_simulation": stages, "timing": timing(inputs, tokenizer, snapshots, args.repeats),
              "machine": platform.platform(), "torch": torch.__version__}
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
