"""Validate all route bins against the archived VAL cohort, plus a real greedy decode."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

from v8_backend import load, EXPERIMENT, torch


@torch.no_grad()
def main():
    reference = json.loads((EXPERIMENT/"analysis/cohort.json").read_bytes())["rows"]
    assert len(reference) == 120
    groups = defaultdict(list)
    for case in reference:
        groups[case["world_id"]].append(case)
    index = json.loads((EXPERIMENT/"inputs/worlds.jsonl.index.json").read_bytes())["entries"]
    b = load("R")
    differences, bins, single = [], Counter(), 0
    generated = False
    try:
        with (EXPERIMENT/"inputs/worlds.jsonl").open("rb") as f:
            for wid, cases in groups.items():
                ref = index[wid]
                assert ref["split"] == "val"
                f.seek(ref["offset"])
                blob = f.read(ref["bytes"])
                assert hashlib.sha256(blob).hexdigest() == ref["sha256"]
                world = json.loads(blob)
                b.write_world(world)
                for case in cases:
                    q, = [q for q in world["questions"] if q["id"] == case["question_id"]]
                    rec = b.route(world,q)
                    cols = ["source_block_indices","support_block_index","write_count","writes_after","probe_row_key","single_write"]
                    if rec["status"]!="measured" or any(rec.get(k)!=case[k] for k in cols):
                        differences.append({"id":case["id"],"actual":rec,"expected":{k:case[k] for k in cols}})
                    if rec["status"] == "measured":
                        bins[min(rec["writes_after"],2)]+=1
                        single+=rec["single_write"]
                    if not generated:
                        out=b.generate(world,q)
                        assert out["route"]==rec
                        generated=True
        print(json.dumps({"split":"val","questions":len(reference),"worlds":len(groups),"differences":differences,
            "writes_after_buckets":bins,"single_write":single,"one_greedy_decode_verified":generated,**b.receipt}),flush=True)
    finally:
        b.close()


if __name__=="__main__":
    main()
