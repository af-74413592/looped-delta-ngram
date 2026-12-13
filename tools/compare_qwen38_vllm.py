"""Compare two run_ab_verify.py archives without importing torch or vLLM."""
import argparse
from itertools import zip_longest
import json
from pathlib import Path


WORLDS = {"world_a": "babi_qa1/memory", "world_b": "hotpotqa/memory"}
CASES = {*WORLDS.values(), "babi_qa1/absent"}


def _diff(left, right):
    a, b = left["tokens"], right["tokens"]
    # The archived driver strips end-of-text but retains the chat EOS.
    def response(ids):
        return ids[:-1] if ids and ids[-1] in (248046, 248044) else ids

    first = next((dict(index=i, reference=x, candidate=y)
                  for i, (x, y) in enumerate(zip_longest(a, b)) if x != y), None)
    return dict(tokens_exact=a == b, text_exact=left["text"] == right["text"],
                response_tokens_exact=response(a) == response(b),
                response_lengths=[len(response(a)), len(response(b))],
                recorded_eos=[ids[-1] if ids != response(ids) else None for ids in (a, b)],
                first_token_difference=first)


def _exact(diff):
    return diff["tokens_exact"] and diff["text_exact"]


def _read(root):
    selected, live, frozen = (json.loads((root / name).read_bytes())
                              for name in ("selected_cases.json", "tier_b_report.json", "tier_a_report.json"))
    if selected.keys() != CASES or live["cases"].keys() != CASES:
        raise ValueError(f"unexpected selection in {root}")
    queries = {"empty": live["empty_babi_qa1"]}
    cases = {}
    for name, row in live["cases"].items():
        record = selected[name]["record"]
        native = selected[name]["native"]
        if not (row["id"] == record["id"] == native["id"] and row["stratum"] == name
                and row["blocks"] == row["final_epoch"] == len(record["source_blocks"])):
            raise ValueError(f"case or write count mismatch in {root}: {name}")
        queries[name] = row["vllm_gen"]
        gen = native["generation"]
        cases[name] = {k: row[k] for k in ("id", "blocks", "write_seconds", "blocks_per_second",
                                           "native_rows", "unigram_rows", "content_sha256", "vllm_score")}
        cases[name]["vs_native"] = _diff(dict(tokens=gen["tokens_including_eos"], text=gen["text"]), queries[name])

    reload = live["live_load_snapshot_roundtrip"]
    checks = {"reload_world_a": _diff(queries[WORLDS["world_a"]], reload),
              "empty_1": _diff(queries["empty"], frozen["empty_1"]),
              "empty_2": _diff(frozen["empty_1"], frozen["empty_2"])}
    for world, name in WORLDS.items():
        row, export = cases[name], live["exports"][world + ".pt"]
        if not (export["slot"] == world and export["epoch"] == row["blocks"]
                and all(export[k] == row[k] for k in ("content_sha256", "native_rows", "unigram_rows"))):
            raise ValueError(f"snapshot differs from live state in {root}: {world}")
        checks[world] = _diff(queries[name], frozen[world])
    readonly = reload["writable_after_load"] is False
    ok = readonly and all(_exact(diff) for diff in checks.values())
    report = dict(tp=live["init"]["tp_size"], cases=cases, reload_readonly=readonly,
                  query_seconds={k: q["elapsed_seconds"] for k, q in queries.items()},
                  snapshot_checks=checks, snapshot_checks_passed=ok)
    return selected, queries, frozen, report


def compare(reference, candidate):
    inputs, left, frozen_left, ref = _read(reference)
    other, right, frozen_right, cand = _read(candidate)
    if inputs != other:
        raise ValueError("selected_cases.json differs between runs")
    live = {key: _diff(row, right[key]) for key, row in left.items()}
    frozen = {key: _diff(frozen_left[key], frozen_right[key]) for key in ("empty_1", *WORLDS, "empty_2")}
    states = {name: {k: row[k] == cand["cases"][name][k]
                     for k in ("content_sha256", "native_rows", "unigram_rows", "vllm_score")}
              for name, row in ref["cases"].items()}
    return dict(reference=ref, candidate=cand, live=live, frozen=frozen, state_matches=states,
                snapshot_checks_passed=ref["snapshot_checks_passed"] and cand["snapshot_checks_passed"],
                live_exact_count=sum(map(_exact, live.values())),
                frozen_exact_count=sum(map(_exact, frozen.values())),
                content_exact_count=sum(x["content_sha256"] for x in states.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("reference", "candidate", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    result = compare(args.reference, args.candidate)
    with args.out.open("x", encoding="utf-8") as out:
        json.dump(result, out, ensure_ascii=False, allow_nan=False, indent=2)
        out.write("\n")
    print(json.dumps({k: v for k, v in result.items() if not isinstance(v, dict)}))
    # Cross-device differences are observations. Within one device the
    # same snapshot must reproduce its live query, including the final EOS.
    return 0 if result["snapshot_checks_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
