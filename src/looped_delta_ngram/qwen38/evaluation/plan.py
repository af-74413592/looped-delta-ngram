"""Compile the benchmark once on CPU. Keep answer keys and source writes out of decoding."""
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from ...common.text import tokenize_source_blocks
from ...evaluation import chain, endpoints, locomo_data
from ...evaluation.drift import task_group
from ...evaluation.journal import hash_value, read, require, sha
from ...evaluation.prepare_inputs import canonical, load_inputs
from ...evaluation.readout import CONDITIONS, render_r, source_world, target
from ...qwen8b.evaluation import probe_data

SUITES = ("chain", "math", "code", "locomo", "drift")
FORMAT = "qwen38_mean_slot_R_fixed_snapshot"
COUNTS = dict(chain=6208, math=256, code=128, locomo=5958, drift=0)


def tokenizer_binding(tok, root):
    tokens = {s: tok.convert_tokens_to_ids(s) for s in ("<|im_end|>", "<|endoftext|>")}
    require(all(tok.encode(s, add_special_tokens=False) == [v] for s, v in tokens.items())
            and tok.eos_token_id == tokens["<|im_end|>"] == 248046 and tokens["<|endoftext|>"] == 248044,
            "expected native Qwen3.8 tokenizer and EOS IDs")
    return dict(tokenizer_sha256=sha(root / "tokenizer.json"),
                tokenizer_config_sha256=sha(root / "tokenizer_config.json"),
                chat_template_sha256=hash_value(tok.chat_template), stop_ids=sorted(tokens.values()))


def assemble(tok, binding, suites, tasks, probes, conversations):
    """Make one work list per immutable memory. F0 also supplies all empty controls."""
    states = {"F0": []}
    labels, drift, nll, jobs = {}, {}, {}, []
    stop = binding["stop_ids"]
    protocols = {}
    if tasks:
        for i, task in enumerate(tasks, 1):
            blocks = []
            for src in task["sources"]:
                chunks = tokenize_source_blocks(tok, [src["text"]])
                require(len(chunks) == 1, "chain requires one block per source")
                blocks.append(chunks[0])
            states[f"F{i}"] = blocks

    def add(state, kind, key, items):
        require(items and len({q["id"] for q in items}) == len(items), "empty or duplicate requests")
        jobs.append(dict(state=state, kind=kind, key=key, questions=items))

    for kind in suites:
        if kind in ("math", "code"):
            protocols[kind] = endpoints.protocol(kind, stop)
            items = endpoints.render(tok, probes, kind, stop)
            for state in ("F0", "F7"):
                add(state, kind, f"answers/{state}/{kind}", items)
        elif kind != "drift":
            protocols[kind] = dict(arm="R", enable_thinking=False, do_sample=False, stop_token_ids=stop,
                                   stop_strings=[], max_new_tokens=256, require_eos=True)
    if "chain" in suites:
        labels["chain"] = [{k: t[k] for k in ("task", "test", "seen")} for t in tasks]
        prompts = {p["id"]: render_r(tok, p["id"], p["question"], stop)
                   for t in tasks for p in t["test"] + t["seen"]}
        for i in range(chain.STAGES):
            add(f"F{i}", "chain", f"chain/F{i}", [prompts[p["id"]] for p in chain.stage_probes(tasks, i)])
    if "locomo" in suites:
        labels["locomo"] = [{k: c[k] for k in ("id", "questions", "donor_id")} for c in conversations]
        for c in conversations:
            states[c["id"]] = tokenize_source_blocks(tok, [c["rendered"]])
        for c in conversations:
            prompts, losses = [], []
            for q in c["questions"]:
                p = render_r(tok, q["id"], q["question"], stop, trim_content=True)
                prompts.append(p)
                if q["category"] != 5:
                    ids, start = target(tok, q["question"], q["refs"][0], p["ids"])
                    losses.append(dict(id=q["id"], ids=p["ids"], targets=ids, start=start))
            for tag in CONDITIONS:
                state = source_world(c, tag) or "F0"
                key = f"locomo/{tag}/{c['id']}"
                add(state, "locomo", key, prompts)
                nll.setdefault(state, {})[key] = losses
    if "drift" in suites:
        groups = [(k, 0, [p for p in probes if p["kind"] == k]) for k in probe_data.COUNTS]
        groups.extend((t["task"], i, task_group(t)) for i, t in enumerate(tasks, 1))
        for name, learned, questions in groups:
            items = []
            for p in questions:
                ids = (render_r(tok, p["id"], p["question"], stop)["ids"] if learned else
                       tok.encode(p["question"], add_special_tokens=True))
                items.append(dict(id=p["id"], ids=ids, targets=tok.encode(p["reference"], add_special_tokens=False)))
            drift[name] = dict(learned=learned, items=items)

    jobs.sort(key=lambda job: list(states).index(job["state"]))
    measures = dict(states=states, drift=drift, nll=nll)
    return jobs, measures, labels, protocols


def create_plan(tokenizer, output, suites=SUITES, *, inputs=None, data=None, locomo=None):
    from ..mean_slot.runtime import load_tokenizer
    if output.exists():
        raise FileExistsError(output)
    require(suites and len(set(suites)) == len(suites) and set(suites) <= set(SUITES), "invalid suites")
    suites = [s for s in SUITES if s in suites]
    tasks, probes, conversations, sources = [], [], [], {}
    if set(suites) - {"locomo"}:
        require(inputs is not None, "chain inputs are required for F0 through F7")
        content = load_inputs(inputs)
        require(content["content_sha256"] == chain.INPUTS_SHA256, "different chain inputs")
        tasks = content["content"]["tasks"]
        sources["chain"] = chain.INPUTS_SHA256
    if set(suites) & {"drift", "math", "code"}:
        require(data is not None, "retention data required")
        probes = probe_data.load_probes(data / probe_data.PROBE_FOLDER)
        sources["probes"] = probe_data.RECORDS_SHA256
    if "locomo" in suites:
        require(locomo is not None, "LoCoMo data required")
        conversations = locomo_data.load_locomo(locomo)
        sources.update(locomo=locomo_data.DATA_SHA256, donor=locomo_data.DONOR_SHA256)

    tok = load_tokenizer({"model_path": str(tokenizer)})
    binding = tokenizer_binding(tok, tokenizer)
    jobs, measures, labels, protocols = assemble(tok, binding, suites, tasks, probes, conversations)
    counts = Counter()
    for j in jobs:
        counts[j["kind"]] += len(j["questions"])
    require(all(counts[k] == COUNTS[k] for k in suites), "wrong generation population")
    native = [p for g in measures["drift"].values() for p in g["items"]]
    require(len(native) == (640 if "drift" in suites else 0), "wrong drift population")
    for values in measures["nll"].values():
        for items in values.values():
            native.extend(items)
    nll_count = len(native) - (640 if "drift" in suites else 0)
    require(nll_count == (4620 if "locomo" in suites else 0), "wrong LoCoMo references")
    require(all(p["ids"] and p["targets"] for p in native), "empty native probe")
    max_native = max((len(p["ids"]) + len(p["targets"]) for p in native), default=0)
    max_generate = max((len(q["ids"]) + protocols[j["kind"]]["max_new_tokens"]
                        for j in jobs for q in j["questions"]), default=0)
    states = [dict(name=k, writes=len(v), reset=k == "F0" or k.startswith("conv-"),
                   source_sha256=hash_value(v)) for k, v in measures["states"].items()]
    meta = dict(format=FORMAT, suites=suites, protocols=protocols, tokenizer=binding, sources=sources,
                states=states, counts=dict(counts), drift_probes=5120 if "drift" in suites else 0,
                locomo_nll=nll_count, max_native=max_native, max_generate=max_generate, files={})
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "plan"
        stage.mkdir()
        for tag, obj in (("requests", jobs), ("native", measures), ("labels", labels)):
            path = stage / f"{tag}.json"
            path.write_bytes(canonical(obj))
            meta["files"][tag] = sha(path)
        (stage / "plan.json").write_bytes(canonical(meta))
        stage.rename(output)
    return meta


class Plan:
    def __init__(self, root):
        self.root = root
        self.meta = read(root / "plan.json")
        self.digest = hash_value(self.meta)
        require(self.meta["format"] == FORMAT and self.digest == sha(root / "plan.json"),
                "unexpected plan format")
        self.states = [s["name"] for s in self.meta["states"]]
        stages = [f"F{i}" for i in range(8 if "chain" in self.meta["sources"] else 1)]
        worlds = ([c for pair in locomo_data.PAIRS for c in pair] if "locomo" in self.meta["suites"] else [])
        require(self.states[:len(stages)] == stages and sorted(self.states[len(stages):]) == sorted(worlds),
                "unexpected memory states")

    def load(self, name):
        require(name in ("native", "requests", "labels"), "invalid plan file")
        path = self.root / f"{name}.json"
        require(sha(path) == self.meta["files"][name], "changed plan file " + name)
        return read(path)

    def requests(self):
        jobs = self.load("requests")
        keys = set()
        for j in jobs:
            key, kind = j["key"], j["kind"]
            require(key not in keys and j["state"] in self.states and kind in self.meta["protocols"],
                    "unexpected request group")
            if kind == "chain":
                expected = f"chain/{j['state']}"
            elif kind == "locomo":
                _, tag, cid = key.split("/")
                donors = {a: b for pair in locomo_data.PAIRS for a, b in (pair, pair[::-1])}
                require(cid in donors and tag in CONDITIONS and j["state"] ==
                        {"self": cid, "empty": "F0", "donor": donors[cid]}[tag], "wrong LoCoMo routing")
                expected = f"locomo/{tag}/{cid}"
            else:
                require(j["state"] in ("F0", "F7") and kind in ("math", "code"), "wrong endpoint")
                expected = f"answers/{j['state']}/{kind}"
            require(key == expected, "unexpected group path")
            keys.add(key)
        return jobs
