"""The archived Tier A/B comparison must work without model dependencies."""
from copy import deepcopy
import json
from pathlib import Path
import runpy
import subprocess
import sys
from tempfile import TemporaryDirectory

import pytest


TOOL = Path(__file__).resolve().parents[2] / "tools" / "compare_qwen38_vllm.py"
compare = runpy.run_path(str(TOOL))["compare"]


def _archive():
    a, b, reset = "babi_qa1/memory", "hotpotqa/memory", "babi_qa1/absent"
    selected, cases, exports = {}, {}, {}
    empty = dict(tokens=[1, 248046], text="empty", elapsed_seconds=.2)
    frozen = dict(empty_1=empty, empty_2=deepcopy(empty), match_empty_after_swap=True)
    for i, name in enumerate((a, b, reset), 2):
        gen = dict(tokens=[i, 248046], text=name, elapsed_seconds=.1)
        selected[name] = dict(record=dict(id=name, source_blocks=[[i]], prompt_ids=[9]),
                              native=dict(id=name, generation=dict(text=name, tokens_including_eos=gen["tokens"])))
        state = dict(native_rows=32, unigram_rows=4, content_sha256=str(i)*64)
        cases[name] = dict(id=name, stratum=name, blocks=1, write_seconds=1., blocks_per_second=1.,
                           vllm_gen=gen, vllm_score={"normalized_em": True}, final_epoch=1, **state)
        if name != reset:
            slot = "world_a" if name == a else "world_b"
            exports[slot + ".pt"] = dict(slot=slot, epoch=1, **state)
            frozen[slot] = deepcopy(gen)
    reload = dict(writable_after_load=False, match_live_world_a=True, **deepcopy(frozen["world_a"]))
    live = dict(init={"tp_size": 4}, cases=cases, exports=exports,
                empty_babi_qa1=empty, live_load_snapshot_roundtrip=reload)
    return dict(selected_cases=selected, tier_b_report=live, tier_a_report=frozen)


def _save(root, data):
    root.mkdir()
    for key, obj in data.items():
        (root / (key + ".json")).write_text(json.dumps(obj), encoding="utf8")
    return root


@pytest.fixture
def runs():
    with TemporaryDirectory() as directory:
        root = Path(directory)
        candidate = _archive()
        candidate["tier_b_report"]["init"]["tp_size"] = 8
        yield _save(root / "reference", _archive()), root / "candidate", candidate


def test_cli_reports_cross_device_differences_separately(runs):
    ref, dest, data = runs
    live = data["tier_b_report"]
    live["cases"]["babi_qa1/absent"]["vllm_gen"]["tokens"] = [4]
    live["cases"]["hotpotqa/memory"]["content_sha256"] = live["exports"]["world_b.pt"]["content_sha256"] = "a"*64
    for gen in (live["cases"]["hotpotqa/memory"]["vllm_gen"], data["tier_a_report"]["world_b"]):
        gen.update(tokens=[8, 248046], text="changed")
    out = dest.parent / "out.json"
    subprocess.run([sys.executable, "-I", "-S", str(TOOL), "--reference", str(ref),
                    "--candidate", str(_save(dest, data)), "--out", str(out)], check=True)
    report = json.loads(out.read_bytes())
    assert report["snapshot_checks_passed"] and report["content_exact_count"] == 2
    assert report["live_exact_count"] == 2 and report["frozen_exact_count"] == 3
    delta = report["live"]["babi_qa1/absent"]
    assert delta["response_tokens_exact"] and delta["recorded_eos"] == [248046, None]
    assert delta["first_token_difference"] == dict(index=1, reference=248046, candidate=None)
    assert report["frozen"]["world_b"]["first_token_difference"] == dict(index=0, reference=3, candidate=8)


@pytest.mark.parametrize("change", ["empty_2", "world_a", "reload", "writable"])
def test_recompute_checks_even_if_report_claims_success(runs, change):
    ref, dest, data = runs
    reload = data["tier_b_report"]["live_load_snapshot_roundtrip"]
    if change == "reload":
        reload["tokens"] = [9]
    elif change == "writable":
        reload["writable_after_load"] = True
    else:
        data["tier_a_report"][change]["text"] = "changed"
    assert not compare(ref, _save(dest, data))["snapshot_checks_passed"]


@pytest.mark.parametrize("change", ["input", "epoch", "export"])
def test_mismatched_evidence_is_rejected(runs, change):
    ref, dest, data = runs
    if change == "input":
        data["selected_cases"]["babi_qa1/memory"]["record"]["prompt_ids"] = [5]
    elif change == "epoch":
        data["tier_b_report"]["cases"]["babi_qa1/absent"]["final_epoch"] += 1
    else:
        data["tier_b_report"]["exports"]["world_b.pt"]["unigram_rows"] += 1
    with pytest.raises(ValueError, match="selected_cases|write count|snapshot differs"):
        compare(ref, _save(dest, data))
