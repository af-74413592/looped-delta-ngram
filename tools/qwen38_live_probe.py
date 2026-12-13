"""Tier-B verification. Run in a fresh process with one request in flight."""
from itertools import count
import json
from pathlib import Path
import time

import torch

from looped_delta_ngram.common.scoring import score_row
from looped_delta_ngram.qwen38.evaluation import engine
from looped_delta_ngram.qwen38.mean_slot.layout import PLELayout
from looped_delta_ngram.qwen38.mean_slot.vllm_live import LIVE_PROTOCOL, frame_support_block, require
from looped_delta_ngram.qwen38.mean_slot.vllm_ple import write_vllm_binding
from looped_delta_ngram.qwen38.mean_slot.vllm_snapshot import _file_sha256

_SLOTS = ("empty", "world_a", "world_b")
_CASES = (("babi_qa1/memory", "world_a"), ("hotpotqa/memory", "world_b"), ("babi_qa1/absent", "world_a"))
_FIELDS = ("slot", "epoch", "content_sha256", "native_rows", "unigram_rows")


def _rpc(llm, tp, method, *args):
    """All workers must agree, except for the rank-zero support hidden-state digest."""
    deadline = time.monotonic() + 30
    while True:
        rows = llm.collective_rpc("mean_slot_live_" + method, args=args, timeout=30 if method == "status" else 300)
        rows = sorted(rows, key=lambda row: row["rank"])
        require([r["rank"] for r in rows] == list(range(tp)), f"{method}: missing or duplicate TP rank")
        if method != "status" or all(r["quiescent"] for r in rows):
            break
        if time.monotonic() >= deadline:
            raise TimeoutError("live workers failed to release the previous request")
        time.sleep(.05)
    first = dict(rows[0])
    if method == "finish":
        first.pop("hidden_sha256", None)
    require(all(row == dict(first, rank=i) for i, row in enumerate(rows[1:], 1)),
            f"{method}: TP ranks disagree")
    return rows[0]


def _probe(llm, sampling, tp, binding_sha256, writer, cases, output):
    def rpc(method, *args):
        return _rpc(llm, tp, method, *args)

    init = rpc("initialize", writer)
    require(init["tp_size"] == tp and init["binding_sha256"] == binding_sha256
            and init["protocol"] == LIVE_PROTOCOL and init["slots"] == list(_SLOTS)
            and init["cache_dtype"] == "torch.float32" and init["quiescent"]
            and (init["qsa_layer_count"], init["qsa_total_heads"]) == (12, 24),
            "unexpected live worker binding, QSA geometry or precision")
    sequence = count()
    greedy = dict(n=1, temperature=0., top_p=1., top_k=-1, seed=17)
    support = sampling(**greedy, max_tokens=1, ignore_eos=True, stop_token_ids=[], detokenize=False)
    query = sampling(**greedy, max_tokens=256, stop_token_ids=[248044], skip_special_tokens=True)

    def request(slot, kind, epoch, ids):
        name = f"{slot}:{kind}:{next(sequence)}"
        started = rpc("begin", slot, kind, name, epoch, ids)
        params = support if kind == "support" else query
        start = time.perf_counter()
        result, = llm.generate([{"prompt_token_ids": ids}], params, use_tqdm=False)
        elapsed = time.perf_counter() - start
        require(result.finished and list(result.prompt_token_ids) == ids, "incomplete or wrong live request")
        rpc("status")
        finished = rpc("finish")
        require((finished["request_id"], finished["kind"], finished["slot"], finished["epoch"])
                == (name, kind, slot, epoch) and finished["previous_identity"] == started["identity_sha256"],
                "unexpected live request or slot identity")
        if kind == "support":
            require(finished["forward_calls"] == 1, "source block requires exactly one prefill")
            state = rpc("commit")
            require(state["slot"] == slot and state["epoch"] == epoch + 1, "wrong support commit")
            return state
        completion, = result.outputs
        tokens = list(completion.token_ids)
        require(tokens and ((completion.finish_reason == "stop" and tokens[-1] in (248044, 248046))
                            or (completion.finish_reason == "length" and len(tokens) == 256)),
                "unexpected live query termination")
        # The archived verification retained chat EOS but removed end-of-text.
        if tokens[-1] == 248044:
            tokens.pop()
        return dict(text=completion.text, tokens=tokens, completed=completion.finish_reason == "stop",
                    finish_reason=completion.finish_reason, generated_tokens=len(tokens),
                    elapsed_seconds=round(elapsed, 4), forward_calls=finished["forward_calls"])

    initial = rpc("status")["slots"]
    prompt = cases["babi_qa1/memory"]["record"]["prompt_ids"]
    report = dict(init=init, cases={}, exports={}, empty_babi_qa1=request("empty", "query", 0, prompt))
    for stratum, slot in _CASES:
        item = cases[stratum]
        record, native = item["record"], item["native"]
        blocks = record["source_blocks"]
        require(blocks and record["id"] == native["id"], "empty sources or mismatched case")
        reset = stratum == "babi_qa1/absent"
        if reset:
            cleared = rpc("reset_slot", slot)
            require(cleared["slot"] == slot and cleared["epoch"] == 0
                    and not cleared["native_rows"] and not cleared["unigram_rows"]
                    and rpc("status")["slots"][slot] == initial[slot], "slot did not reset to its initial state")
        start = time.perf_counter()
        for epoch, body in enumerate(blocks):
            frame = frame_support_block(body, prefix_ids=init["prefix_ids"])
            state = request(slot, "support", epoch, list(frame.input_ids))
        elapsed = time.perf_counter() - start
        generation = request(slot, "query", len(blocks), record["prompt_ids"])
        score = score_row(dict(id=record["id"], stratum=stratum, reference=record["reference"],
                               generation=generation), arm="R")
        text = native["generation"]["text"]
        report["cases"][stratum] = dict(
            id=record["id"], stratum=stratum, blocks=len(blocks), write_seconds=round(elapsed, 3),
            blocks_per_second=round(len(blocks) / elapsed, 3), final_epoch=state["epoch"],
            native_rows=state["native_rows"], unigram_rows=state["unigram_rows"],
            content_sha256=state["content_sha256"], vllm_gen=generation,
            vllm_score={k: score[k] for k in ("strict_answer_correct", "lenient_answer_correct", "normalized_em")},
            native_text=text, native_score=native["score"], exact_text_match_native=generation["text"] == text)
        if not reset:
            path = output / (slot + ".pt")
            receipt = rpc("export_snapshot", slot, str(path))
            require(all(receipt[k] == state[k] for k in _FIELDS) and receipt["path"] == str(path)
                    and receipt["sha256"] == _file_sha256(path), "export differs from live slot")
            report["exports"][path.name] = receipt
        print(f"{stratum}: {len(blocks)} writes in {elapsed:.2f}s, native text match={generation['text'] == text}",
              flush=True)

    saved = report["exports"]["world_a.pt"]
    loaded = rpc("load_snapshot", "world_a", saved["path"], saved["sha256"], 0)
    current = rpc("status")["slots"]["world_a"]
    require(loaded["readonly_until_reset"] and not current["writable"] and loaded["slot"] == "world_a"
            and current["epoch"] == loaded["epoch"] == 0
            and current["content_sha256"] == loaded["content_sha256"] == saved["content_sha256"],
            "reloaded snapshot must match the export and remain read-only")
    again = request("world_a", "query", 0, prompt)
    original = report["cases"]["babi_qa1/memory"]["vllm_gen"]
    require(all(again[k] == original[k] for k in ("tokens", "text", "completed")), "live reload mismatch")
    report["live_load_snapshot_roundtrip"] = dict(match_live_world_a=True, writable_after_load=current["writable"],
                                                  text=again["text"], tokens=again["tokens"])
    return report


def run_live(*, model: Path, calibration: Path, checkpoint: Path, fork: Path, output: Path,
             tp: int, max_length: int, gpu_memory_utilization: float) -> dict:
    """Write only the selected source blocks, then verify two exported worlds and a read-only reload."""
    output, fork = output.resolve(), fork.resolve()
    cases = json.loads((output / "selected_cases.json").read_bytes())
    prior = json.loads((calibration / "calibration.json").read_bytes())["prior"]["contract"]
    pool = torch.load(calibration / "pool.pt", map_location="cpu", weights_only=True)
    layout = PLELayout(tuple(prior["head_offsets"]), tuple(prior["head_vocab_sizes"]))
    binding = write_vllm_binding(output / "live_binding.json", layout=layout, mode="live", slots=_SLOTS,
                                 prefix_ids=pool["contract"]["prefix_ids"], vocab_size=prior["vocab_size"])
    writer = dict(calibration_dir=str(calibration.resolve()), checkpoint_path=str(checkpoint.resolve()),
                  checkpoint_sha256=_file_sha256(checkpoint))
    checked = engine._verify_fork(fork)
    with engine._environment(fork, binding):
        loader, sampling = engine._load_vllm(fork, checked)
        llm = loader(**engine._engine_options(model.resolve(), tp, max_length, 1, gpu_memory_utilization, live=True))
        try:
            engine._check_config(llm.llm_engine.vllm_config, tp, max_length, 1, live=True)
            return _probe(llm, sampling, tp, binding["binding_sha256"], writer, cases, output)
        finally:
            llm.llm_engine.engine_core.shutdown()
