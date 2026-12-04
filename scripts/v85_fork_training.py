"""V8.5 forks: original 12288-entry R48322 tail, with scoped E-only writes.

The V8 training loop is reused as a private FunctionType, including optimizer,
RNG, resume and terminal-once checks. No old source/module global is rewritten.
"""
from __future__ import annotations

import builtins
from contextlib import contextmanager
import copy
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import torch
import v8_fork_training as v8
from v85_write import (assert_input_only_active, input_only_writes,
                       writer_identity)

SCHEMA = "v85_final_r_fork_v1"
MODES = {"control_e": "control", "v85": "v8"}
APPROVED_V8 = {
    "scripts/train_v8.py": "6c8aedde40721014842a753ea859d38c03791cb8902f1e050cbaec2caca9b03d",
    "scripts/v8_fork_training.py": "0279e7e9e326fa8980241a391b6f418800350670ea05e62febb6893e705e6df3",
    "scripts/v8_readout.py": "df85e74745f519d6cd695bbb1aa1cd98fef2fed254a8a64a6ffc333ca485288d",
    "scripts/v8_raw_lm.py": "84bdb09353ab7b106aeb3aa7bdde657e8933fdad3535e41f43e59ff8f70607d1",
    "scripts/eval_v8_selector.py": "6105d387fc4c41b176c271183bb0271fcf3fe66647c8ce5217b8af5c99ee4996",
}
# The original V8 source fingerprint omitted these transitive evaluation
# imports. Their bytes were present in the prior run's full frozen source tree
# and independently matched to the local source before adding this closure.
APPROVED_LEGACY_HELPERS = {
    "scripts/eval_hotpot_natural_drift.py": "06ce801d2ccbb75dc8568e4323700002a1285bb47b64a77cf4441e76ff589faf",
    "scripts/eval_v4_natural_drift.py": "ed454747408cb66b64eb56b2087bea079e415da0ab88024abba556dbbd29660e",
    "scripts/eval_v5_natural_drift.py": "abf0042eb8679fa765969fb0f93b0a1c906b688bb263db191250cced219b6e33",
    "scripts/v6_hotpot_statistics.py": "1b1b7ebe707fb5d07b87bf9c9aa3645ebbde539d5fa03d3111236609c1c3a9b5",
}


def reader_mode(mode):
    if mode not in MODES:
        raise ValueError("V8.5 fork mode must be control_e or v85")
    return MODES[mode]


def _legacy_args(args):
    result = copy.copy(args)
    result.fork_mode = reader_mode(args.fork_mode)
    return result


def legacy_helper_identity(*, root=None):
    """Bind required old helpers without weakening or rewriting V8 identity."""
    root = Path(v8.v7.ROOT if root is None else root)
    files = {}
    for name, expected in APPROVED_LEGACY_HELPERS.items():
        path = root / name
        if not path.is_file():
            raise ValueError("required frozen V8 helper is missing: " + name)
        actual = v8.file_sha(path)
        if actual != expected:
            raise ValueError("frozen V8 helper differs from the prior run: " + name)
        files[name] = actual
    return {"files": files, "sha256": v8.v7.canonical(files)}


def source_identity():
    """Retain every existing source hash, plus separately named additions."""
    legacy = v8.source_identity()
    if v8.SCHEMA != "v8_final_r_fork_v3" or v8.TAIL_UPDATES != 12288:
        raise ValueError("V8.5 requires the approved V8 12288-tail implementation")
    if any(legacy["files"].get(name) != digest for name, digest in APPROVED_V8.items()):
        raise ValueError("V8 source differs from the approved vectorized 12288-tail bundle")
    folder = Path(__file__).resolve().parent
    files = dict(legacy["files"])
    helpers = legacy_helper_identity()
    for name, digest in helpers["files"].items():
        if name in files and files[name] != digest:
            raise ValueError("legacy V8 and helper source identities disagree: " + name)
        files[name] = digest
    for name in ("train_v85.py", "v85_fork_training.py", "v85_write.py", "eval_v85_terminal.py"):
        path = folder / name
        if not path.is_file():
            raise ValueError("required V8.5 source is missing: " + name)
        files["scripts/" + name] = v8.file_sha(path)
    spec = importlib.util.find_spec("eval_v85_first_place")
    if spec is None or not spec.origin or not Path(spec.origin).is_file():
        raise ValueError("required V8.5 first-place evaluator is missing from PYTHONPATH")
    files["scripts/eval_v85_first_place.py"] = v8.file_sha(spec.origin)
    return {"files": files, "sha256": v8.v7.canonical(files), "legacy_v8": legacy,
            "additional_legacy_dependencies": helpers}


def extend_contract(base, source, mode):
    if base.get("fork_mode") != reader_mode(mode) or base.get("schema") != v8.SCHEMA:
        raise ValueError("V8 preparation does not match the requested V8.5 reader")
    if base.get("source_sha256") != source["legacy_v8"]["sha256"]:
        raise ValueError("legacy source identity differs from the prepared V8 contract")
    # Keep the byte-canonical V8 contract as an explicit compatibility view.
    return {**copy.deepcopy(base), "schema": SCHEMA, "fork_mode": mode,
        "reader_mode": reader_mode(mode), "source_sha256": source["sha256"],
        "writer_identity": writer_identity(),
        "writer_identity_sha256": v8.v7.canonical(writer_identity()),
        "legacy_v8_contract": copy.deepcopy(base),
        "legacy_v8_contract_sha256": v8.v7.canonical(base),
        "terminal_extra": "oracle_teacher_forced_first_place_token_v1",
        "original_training_loop_reused": True}


def validate_contract(contract, *, check_sources=True):
    if not isinstance(contract, dict) or contract.get("schema") != SCHEMA:
        raise ValueError("a V8.5 fork contract is required; legacy V8 is not an E-only fork")
    mode = contract.get("fork_mode")
    reader_mode(mode)
    base = contract.get("legacy_v8_contract")
    if not isinstance(base, dict) or contract.get("legacy_v8_contract_sha256") != v8.v7.canonical(base):
        raise ValueError("V8.5 legacy compatibility contract identity differs")
    if (contract.get("writer_identity") != writer_identity()
            or contract.get("writer_identity_sha256") != v8.v7.canonical(writer_identity())):
        raise ValueError("V8.5 successor writer identity differs")
    if check_sources:
        source = source_identity()
    else:
        source = {"sha256": contract.get("source_sha256"),
                  "legacy_v8": {"sha256": base.get("source_sha256")}}
    if contract != extend_contract(base, source, mode):
        raise ValueError("V8.5 contract fields differ from the frozen V8 recipe plus E-only writer")
    if (base.get("parent_step") != 48322 or base.get("seed") != 17
            or base.get("requested_updates") != 12288 or base.get("updates") != 12288
            or base.get("shortfall_updates") != 0):
        raise ValueError("V8.5 requires the exact original 12288-entry R48322 tail")
    return contract


def prepare(args):
    # The original parent hashes, method identity, full Adam state, frozen
    # schedule, data and drift inputs are all checked by the unmodified code.
    prepared = v8.prepare(_legacy_args(args))
    source = source_identity()
    if prepared["source"] != source["legacy_v8"]:
        raise ValueError("V8 sources changed during V8.5 preparation")
    prepared = {**prepared, "source": source,
                "contract": extend_contract(prepared["contract"], source, args.fork_mode)}
    validate_contract(prepared["contract"])
    return prepared


def bind_runner(runner, contract):
    if (getattr(runner, "readout_arm", None) != "R"
            or getattr(runner.memory, "next_token_feature", None) != "first_input_then_output"
            or getattr(runner.memory, "write_mode", None) != "fixed_bias_corrected_ema"
            or getattr(runner.memory, "fixed_ema_alpha", None) != .99):
        raise ValueError("V8.5 runner must retain the trained V7.5 R projection and fixed EMA")
    runner.v85_writer_identity = copy.deepcopy(contract["writer_identity"])
    runner.v85_fork_contract_sha256 = v8.v7.canonical(contract)
    return runner


def assert_runner_identity(runner, contract):
    assert_input_only_active()
    if (getattr(runner, "v85_writer_identity", None) != contract["writer_identity"]
            or getattr(runner, "v85_fork_contract_sha256", None) != v8.v7.canonical(contract)):
        raise ValueError("runner was not loaded with this V8.5 writer and fork contract")


def save_checkpoint(*args, **kwargs):
    # Reuse the exact atomic writer/optimizer/RNG checkpoint code; only schema
    # changes so the legacy launcher cannot resume this checkpoint by mistake.
    return v8.v7._local_function(v8.save_checkpoint, {"SCHEMA": SCHEMA})(*args, **kwargs)


def execution_function(contract, terminal_evaluator=None):
    """Reuse the original loop with private dependency bindings only.

    The terminal import is inside execute's bytecode. Its private builtins
    import dispatcher redirects only that exact from-import, not sys.modules.
    """
    if terminal_evaluator is None:
        from eval_v85_terminal import evaluate_fork_terminal as terminal_evaluator
    inherited = v8.execute.__globals__.get("__builtins__", builtins)
    private_builtins = dict(inherited if isinstance(inherited, dict) else vars(inherited))
    original_import = private_builtins["__import__"]

    def scoped_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "eval_v8_selector" and level == 0 and tuple(fromlist or ()) == ("evaluate_fork_terminal",):
            return SimpleNamespace(evaluate_fork_terminal=terminal_evaluator)
        return original_import(name, globals, locals, fromlist, level)

    private_builtins["__import__"] = scoped_import

    def build_runner(config):
        assert_input_only_active()
        runner, metadata = v8.v7.build_runner(config)
        try:
            bind_runner(runner, contract)
        except BaseException:
            runner.close()
            raise
        return runner, metadata

    def publish(path, value):
        if Path(path).name == "attachment.json":
            value = {**value, "v85_fork_mode": contract["fork_mode"],
                     "writer_identity": contract["writer_identity"],
                     "writer_identity_sha256": contract["writer_identity_sha256"]}
        return v8.publish(path, value)

    local_v7 = SimpleNamespace(**{**vars(v8.v7), "build_runner": build_runner})
    return v8.v7._local_function(v8.execute, {"SCHEMA": SCHEMA,
        "save_checkpoint": save_checkpoint, "v7": local_v7,
        "publish": publish, "__builtins__": private_builtins})


def execute(args, prepared):
    contract = validate_contract(prepared["contract"])
    if args.fork_mode != contract["fork_mode"]:
        raise ValueError("execute mode differs from the prepared V8.5 arm")
    if prepared["source"] != source_identity():
        raise ValueError("V8.5 prepared source receipt differs")
    with input_only_writes():
        return execution_function(contract)(_legacy_args(args), prepared)


def validate_checkpoint(saved, contract, *, require_terminal=True):
    digest = v8.v7.canonical(contract)
    if (saved.get("schema") != SCHEMA or saved.get("fork_contract") != contract
            or saved.get("fork_contract_sha256") != digest or saved.get("readout_arm") != "R"):
        raise ValueError("checkpoint is not the hash-bound V8.5 fork")
    cursor = saved.get("fork_cursor")
    if (type(cursor) is not int or not 0 <= cursor <= contract["updates"]
            or saved.get("step") != contract["parent_step"] + cursor
            or saved.get("ledger", {}).get("attempted_updates") != cursor
            or (require_terminal and cursor != contract["updates"])):
        raise ValueError("V8.5 checkpoint progress differs from its required terminal cursor")
    return saved


@contextmanager
def loaded_fork_runner(prepared, checkpoint, *, checkpoint_sha256, require_terminal=True):
    """Evaluation entry point: verified load and E-only scope for its lifetime."""
    contract = validate_contract(prepared["contract"])
    path = Path(checkpoint).resolve()
    if path.parent != Path(contract["out"]).resolve() / "checkpoints":
        raise ValueError("V8.5 evaluation checkpoint must belong to this fork")
    if v8.file_sha(path) != checkpoint_sha256:
        raise ValueError("V8.5 evaluation checkpoint SHA256 differs")
    parent_run = Path(contract["parent_run"])
    for name, key in (("config.json", "parent_config_sha256"),
                      ("method_contract.json", "parent_contract_sha256")):
        if v8.file_sha(parent_run / name) != contract[key]:
            raise ValueError("V8.5 evaluation parent identity differs: " + name)
    if prepared["config"] != v8.read(parent_run / "config.json"):
        raise ValueError("V8.5 evaluation configuration differs from its frozen parent")
    parent = v8.read(parent_run / "method_contract.json")
    if v8.verify_parent_sources(parent) != contract["parent_source_verification"]:
        raise ValueError("V8.5 evaluation parent sources differ")
    saved = validate_checkpoint(torch.load(path, map_location="cpu", weights_only=False),
                                contract, require_terminal=require_terminal)
    config = {**prepared["config"], "device": contract["device"], "out": contract["out"]}
    with input_only_writes():
        runner, _ = v8.v7.build_runner(config)
        try:
            bind_runner(runner, contract)
            if any(p.requires_grad for p in runner.pilot.base.parameters()):
                raise ValueError("V8.5 evaluation backbone must remain frozen")
            runner.writer.load_state_dict(prepared["saved"]["writer"], strict=True)
            if contract["fork_mode"] == "v85":
                from v8_readout import attach_v8
                attach_v8(runner)
            runner.writer.load_state_dict(saved["writer"], strict=True)
            runner.writer.eval()
            assert_runner_identity(runner, contract)
            yield runner
        finally:
            runner.close()


def parser():
    value = v8.parser()
    value.description = __doc__
    for action in value._actions:
        if action.dest == "fork_mode":
            action.choices = tuple(MODES)
    return value


def main(argv=None):
    args = parser().parse_args(argv)
    if args.execute and not args.prepared_contract_sha256:
        raise ValueError("--execute requires --prepared-contract-sha256 from V8.5 preparation")
    if args.resume_fork is not None and not args.execute:
        raise ValueError("--resume-fork requires explicit --execute")
    prepared = prepare(args)
    if args.execute:
        return execute(args, prepared)
    args.out.mkdir(parents=True, exist_ok=True)
    if any(args.out.iterdir()):
        raise FileExistsError("V8.5 preparation output must be empty")
    receipt = {"status": "prepared", "model_loaded": False, "gpu_work_started": False,
        "contract": prepared["contract"], "contract_sha256": v8.v7.canonical(prepared["contract"]),
        "source": prepared["source"]}
    v8.publish(args.out / "preparation.json", receipt)
    print(json.dumps({key: receipt[key] for key in
        ("status", "model_loaded", "gpu_work_started", "contract_sha256")}))
    return receipt
