"""Recompute the approved six-condition TEST score tables from atomically committed rows."""
from collections import Counter
import argparse
import hashlib
import json
from pathlib import Path
import sys
import warnings

import numpy as np

CL = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CL / "tmp/8b_closeout_20261126"))
from bootstrap import paired_intervals
sys.path.insert(0, str(CL.parent / "looped-delta-ngram-master/src"))
from looped_delta_ngram.memory_qa_scoring import policy_sha256, score_row, V75_VALIDATION_STRATA

ROOT = CL / "reports/v8_clean_8b_20261126/unseen_test"
SAMPLE = "8e76455f7de88367da008185dc7034ce6096b3e0b98022264a1ae68bef25cb4d"
SCORER = "e15b8449e8c2c043d02a33f718bc42d80f2881ab9f34615726ed82d7c190b499"
GROUPS = {"closed_R":"闭卷 R", "closed_X":"闭卷 X", "v8_R":"V8 clean R", "v8_X":"V8 clean X",
          "v103_R":"V10.3 R", "v103_X":"V10.3 X"}
PAIRS = [("v8_R", "v103_R"), ("v8_X", "v103_X"),
         ("v8_R", "closed_R"), ("v8_X", "closed_X"), ("v103_R", "closed_R"), ("v103_X", "closed_X"),
         ("v8_R", "v8_X"), ("v103_R", "v103_X")]
FIELDS = ("strict_answer_correct", "lenient_answer_correct", "normalized_em")
STRATA = list(V75_VALIDATION_STRATA)
CONTROLLED = "controlled_relation_time"


def read(p):
    return json.loads(p.read_bytes())


def check(condition, message):
    if not condition:
        raise ValueError(message)


def inputs(root):
    sample = read(root/"sample.json")
    items = sample["items"]
    canonical = json.dumps(items, separators=(",",":"), ensure_ascii=False, sort_keys=True).encode()
    check(hashlib.sha256(canonical).hexdigest() == SAMPLE == sample["membership_sha256"], "sample identity")
    check(len(items)==3095 and len({r["group_id"] for r in items})==437
          and len({r["world_id"] for r in items})==1291, "sample denominator")
    check(policy_sha256()==SCORER, "current scorer differs from the approved parser")
    checkpoints = read(root/"checkpoints.json")
    ordinals = [x["ordinal"] for x in items]
    filenames = {f"{i:06d}.json" for i in ordinals}
    check(len(filenames)==len(items), "duplicate ordinal")
    flags = np.empty((len(items),len(GROUPS),len(FIELDS)), dtype=bool)
    routes, references, receipts = {}, {}, {}
    for gi,(condition,title) in enumerate(GROUPS.items()):
        folder = root/"groups"/condition/"rows"
        check({p.name for p in folder.glob("*.json")} == filenames, f"incomplete or unexpected rows: {condition}")
        ckpt = checkpoints[title]["sha256"] if condition.startswith("v") else None
        protocol = read(folder.parent/"protocol.json")
        complete = read(folder.parent/"complete.json")
        check(complete["group"] == protocol["group"] == condition and complete["n"] == len(items)
              and complete["sample_sha256"] == protocol["sample_sha256"] == SAMPLE
              and complete["policy"] == protocol["policy_sha256"] == SCORER
              and complete["backend_sha256"] == protocol["backend_sha256"]
              and protocol["checkpoint_sha256"] == ckpt, f"incompatible completion receipt: {condition}")
        backend = protocol["backend"]
        check(backend.get("generation_mode",backend.get("mode")) == "greedy_search"
              and backend["max_new_tokens"] == 256, f"decoding contract: {condition}")
        digest = hashlib.sha256()
        for i,item in enumerate(items):
            number = ordinals[i]
            path = folder/f"{number:06d}.json"
            raw = path.read_bytes()
            digest.update(f"{number}\t{hashlib.sha256(raw).hexdigest()}\n".encode())
            row = json.loads(raw)
            row_id = item["world_id"] + "::" + item["question_id"]
            check(all(item[k]==row[k] for k in item) and row["id"] == row_id and row["group"]==condition
                  and row["stratum"]==item["family"]+"/"+item["kind"], f"identity {path}")
            ref = row["reference"]
            signature = (ref["answer"],ref["kind"],ref["needs_recall"])
            check(references.setdefault(number,signature)==signature and ref["kind"]==item["kind"], f"gold {path}")
            check(row["checkpoint_sha256"]==ckpt and row["scorer_sha256"]==SCORER
                  and row["sample_sha256"] == SAMPLE, f"model, sample or scorer {path}")
            check(type(row["n_generated"]) is int and 0<=row["n_generated"]<=256, f"decode length {path}")
            result = score_row(row,arm=condition[-1])
            check(result["completed"] or row["n_generated"] == 256, f"early termination {path}")
            fields = [result[k] for k in FIELDS]
            check(all(row["score"][k] is v for k,v in zip(FIELDS,fields)), f"stored scores {path}")
            flags[i,gi] = fields
            if condition=="v8_R" and item["family"]==CONTROLLED and item["kind"]=="memory":
                r = row["route"]
                check(isinstance(r,dict) and bool(r["status"]), f"route missing {path}")
                if r["status"]=="measured":
                    count, after = r["write_count"], r["writes_after"]
                    check(type(count) is int and type(after) is int and 0<=after<count, f"route counts {path}")
                else:
                    check(r.get("write_count") is None and r.get("writes_after") is None, f"unresolved route {path}")
                routes[number] = r
        receipts[condition] = {"checkpoint_sha256":ckpt, "questions":len(items), "row_digest_sha256":digest.hexdigest(),
                               "backend_sha256":protocol["backend_sha256"],"generation_mode":"greedy_search",
                               "max_new_tokens":256}
    check(len(routes)==610, "controlled-memory route coverage")
    return items, flags, routes, receipts


def analyze(items, flags, routes, *, draws=10000):
    source_groups = np.array([r["group_id"] for r in items])
    family = np.array([r["family"] for r in items])
    kinds = np.array([r["kind"] for r in items])
    strata = np.array([r["family"]+"/"+r["kind"] for r in items])
    subsets = {name:strata==name for name in STRATA}
    subsets["all_questions"] = np.ones(len(items),dtype=bool)
    for k in ("memory","absent","common"):
        subsets["kind/"+k] = kinds==k
    for f in sorted(set(family)):
        subsets["family/"+f] = family==f
    after = np.full(len(items),-1)
    writes = np.full(len(items),-1)
    for i,q in enumerate(items):
        route = routes.get(q["ordinal"])
        if route and route["status"]=="measured":
            after[i], writes[i] = route["writes_after"], route["write_count"]
    masks = {"after0":after==0, "after1":after==1, "after2plus":after>=2, "single":writes==1,
             "unresolved":(family==CONTROLLED)&(kinds=="memory")&(writes<0)}
    for label,mask in masks.items():
        subsets["route/"+label] = mask
    check(np.all((masks["after0"] | masks["after1"] | masks["after2plus"] | masks["unresolved"]) ==
                 ((family==CONTROLLED) & (kinds=="memory"))), "route partition")
    check(not (masks["single"] & ~masks["after0"]).any(), "single-write subset")
    condition_ids = list(GROUPS)
    names = [(g,k) for g in condition_ids for k in FIELDS]
    contrasts = [(names.index((a,k)),names.index((b,k))) for a,b in PAIRS for k in FIELDS]
    masks_matrix = np.column_stack(list(subsets.values()))
    scores = flags.reshape(len(items),-1)
    with warnings.catch_warnings():
        # A legitimately empty route subgroup has a zero denominator on every draw.
        warnings.filterwarnings("ignore", message="All-NaN slice encountered",category=RuntimeWarning)
        point, limits, valid = paired_intervals(source_groups,scores,masks_matrix,range(len(STRATA)),
                                               contrasts,seed=17,draws=draws)
    labels = condition_ids+[a+" - "+b for a,b in PAIRS]
    columns={}
    for j,(sub,mask) in enumerate(list(subsets.items())+[("ten_strata_macro",subsets["all_questions"])]):
        n=int(mask.sum())
        group_n=len(set(source_groups[mask]))
        entries={}
        for k,label in enumerate(labels):
            cells={}
            for m,metric in enumerate(FIELDS):
                index=3*k+m
                def number(v):
                    return float(v) if np.isfinite(v) else None
                cell={"rate":number(point[j,index]), "lo":number(limits[0,j,index]), "hi":number(limits[1,j,index]),
                      "valid_replicates":int(valid[j,index])}
                if k<len(GROUPS) and sub!="ten_strata_macro":
                    hit=int(flags[mask,k,m].sum())
                    cell["correct"]=hit
                    if n: np.testing.assert_allclose(cell["rate"],hit/n,rtol=0,atol=1e-14)
                if label not in GROUPS and n:
                    a,b=PAIRS[k-len(GROUPS)]
                    np.testing.assert_allclose(cell["rate"],entries[a][metric]["rate"]-entries[b][metric]["rate"])
                cells[metric]=cell
            entries[label]=cells
        columns[sub]={"n":n, "source_groups":group_n, "estimates":entries}
    return columns


def fmt(cell,denom):
    if cell["rate"] is None:
        return "无样本"
    fraction = f"{cell['correct']}/{denom} · " if "correct" in cell else ""
    return f"{fraction}{100*cell['rate']:.2f} [{100*cell['lo']:.2f}, {100*cell['hi']:.2f}]"


def table(data,keys,paired):
    labels= [a+" - "+b for a,b in PAIRS] if paired else list(GROUPS)
    table=["| 分组（题数 / 源组） | "+("配对差" if paired else "条件")+" | 严格 | 宽松 | 规范化 EM |",
           "|---|---|---:|---:|---:|"]
    for name in keys:
        block=data[name]
        for label in labels:
            rates=block["estimates"][label]
            title=" − ".join(GROUPS[l] for l in label.split(" - "))
            table.append("| "+" | ".join([f"{name}（{block['n']} / {block['source_groups']}）", title,
                                          *[fmt(rates[k],block["n"]) for k in FIELDS]])+" |")
    return table


def write(path,content):
    if path.exists() and path.read_bytes()==content:
        return
    temp=path.with_suffix(path.suffix+".pending")
    temp.write_bytes(content)
    temp.replace(path)


def main(root):
    items,flags,routes,receipts=inputs(root)
    data=analyze(items,flags,routes)
    statuses=dict(sorted(Counter(r["status"] for r in routes.values()).items()))
    unresolved=[]
    for ordinal,route in routes.items():
        if route["status"]=="measured":
            continue
        support=route.get("support_key_block_indices",[])
        writes=route.get("source_block_indices",[])
        earlier=len(support)==1 and bool(writes) and support[0]<min(writes)
        unresolved.append(dict(ordinal=ordinal,status=route["status"],support_blocks=support,
                               lifetime_write_blocks=writes,unique_support_predates_lifetime=earlier))
    document={"schema":"unseen_six_group_bootstrap_v1","membership_sha256":SAMPLE,"scorer_sha256":SCORER,
              "sample":dict(questions=len(items),worlds=1291,source_groups=437),"bootstrap":dict(draws=10000,seed=17,
              unit="source group",interval="2.5% and 97.5% percentile",paired=True),"receipts":receipts,
              "route_status":statuses,"unresolved_routes":unresolved,"subgroups":data}
    write(root/"metrics.json",(json.dumps(document,ensure_ascii=False,indent=2,allow_nan=False)+"\n").encode())
    sections=[("十层（题族 × 题型）",STRATA),("题族与题型合计",[k for k in data if k.startswith(("family/","kind/"))]),
              ("受控记忆写入历史",[k for k in data if k.startswith("route/")])]
    note="每格为答对数/题数、正确率及其 95% 区间，正确率单位为 %。宏分是十层等权平均。"
    history="after0、after1、after2plus 表示答案写入之后同一行再被写入 0、1、至少 2 次。single 表示所在行仅被写入一次。unresolved 为支撑行历史无法确定的受控记忆题。"
    summary=["# 未见 TEST · 六组结果","","冻结题单共 3,095 题、1,291 个世界、437 个源组。每组 3,095 条自由生成均已按题号和参考答案对齐，再用冻结的 CPU 评分器逐题复核。","",
             "## 六组宏分","",note,"",*table(data,["ten_strata_macro"],False),"",
             "## 同一批题上的宏分差","","单位为百分点，差值为左侧条件减右侧条件。","",
             *table(data,["ten_strata_macro"],True),"","## HotpotQA memory","",*table(data,["hotpotqa/memory"],False),
             "","## 统计与核验","","使用种子 17 按源组等概率、有放回重抽 10,000 次。同一源组的全部入样题一起进入每次重抽；所有条件、评分口径和配对差共用同一批抽样。区间取 2.5% 与 97.5% 分位数。每格有效重复次数随机器可读数据保存。","",
             history,"",f"V8 clean R 路由状态覆盖全部 {len(routes)} 道受控记忆题。各状态计数为 "+ "、".join(f"{s} {n}" for s,n in statuses.items())+"。","",
             "[各层、题族与写入历史](subgroups.md) · [八项配对差的完整分层表](paired.md) · [计数、区间和结果文件核验](metrics.json) · [抽样与权重](sampling.md)"]
    if unresolved and all(r["unique_support_predates_lifetime"] for r in unresolved):
        details="、".join(f"{r['ordinal']}（{r['support_blocks'][0]} < {min(r['lifetime_write_blocks'])}）" for r in unresolved)
        summary[-1:-1]=[f"未归入写入历史的 {len(unresolved)} 题都能定位唯一支撑块。该块早于当前目标行本生命周期第一次写入。按题单原序号列出支撑块与首次写块的比较为 {details}。这几题仍计入受控 memory、题族和总分。",""]
    write(root/"report.md",("\n".join(summary)+"\n").encode())
    for paired,filename in [(False,"subgroups.md"),(True,"paired.md")]:
        lines=["# "+("逐层配对差" if paired else "各条件逐层成绩"),"",
               ("每格为百分点差及其 95% 配对区间，方向为左侧条件减右侧条件。" if paired else note),"",history,""]
        for title,keys in [("宏分与全部题目",["ten_strata_macro","all_questions"]),*sections]:
            lines.extend(["## "+title,"",*table(data,keys,paired),""])
        write(root/filename,("\n".join(lines)+"\n").encode())
    print(json.dumps({c: [round(data["ten_strata_macro"]["estimates"][c][f]["rate"]*100,2) for f in FIELDS] for c in GROUPS}))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--root",type=Path,default=ROOT)
    main(parser.parse_args().root)
