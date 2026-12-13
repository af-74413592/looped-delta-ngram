"""Qwen3.8 native writes, resumable state and teacher-forced observations.

All EP ranks write the same source trajectory. Each probe wave can use a
different query on each rank. The online state is distinct from the compact
read-only snapshot whose budget masks have already been materialized.
"""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
from pathlib import Path
import json
import os
import tempfile
import time

import torch
import torch.distributed as dist
from torch.nn import functional as F

from ..mean_slot import evaluation as ev
from ..mean_slot.backend import NativeTrajectoryState
from ..mean_slot.checkpoint import _content_sha256
from ..mean_slot.cli import load_config
from ..mean_slot.controller import BudgetController
from ..mean_slot.online import OnlineMemory, ScoredBank
from ..mean_slot.runtime import build_runtime, digest
from ..mean_slot.schedule import SourceInput, WriteBlock
from ..mean_slot.state import ActiveRowBank
from ..mean_slot.training import load_evaluation_checkpoint
from ..mean_slot.vllm_snapshot import save_vllm_snapshot

_OWNER = "evaluation"
_FORMAT = "qwen38_online_evaluation_state"
_BANK_SPECS = (("native", 160), ("unigram", 2560))
_CONTROLLER_ARRAYS = ("native_counts", "native_rows", "unigram_counts", "unigram_rows")


def _broadcast_tensor(tensor, shape, dtype, device, is_root, src, group):
    if any(dim == 0 for dim in shape):
        return torch.empty(shape, dtype=dtype, device=device)
    buf = (tensor.detach().to(device=device, dtype=dtype).contiguous() if is_root
           else torch.empty(shape, dtype=dtype, device=device))
    dist.broadcast(buf, src=src, group=group)
    return buf


def _sync_reader_state(state, history, policy, device, rank, group):
    """Replicate rank 0's active reader banks for the next EP source forward.

    CUDA ``index_add`` in ``ActiveRowBank.upsert_block`` uses non-deterministic
    atomics across duplicate token/n-gram writes, so running the writer on every
    EP rank can diverge by 1 ULP and break cross-rank state digests. Keeping
    rank 0 as the single canonical writer avoids cross-rank drift.
    """
    src = dist.get_global_rank(group, 0) if group is not None else 0
    is_root = rank == 0
    sizes = torch.tensor(
        [len(state.memory.native.rows), len(state.memory.unigram.rows)] if is_root else [0, 0],
        dtype=torch.int64, device=device,
    )
    dist.broadcast(sizes, src=src, group=group)
    counts = (int(sizes[0].item()), int(sizes[1].item()))
    banks = {}
    for (name, width), n in zip(_BANK_SPECS, counts):
        bank = getattr(state.memory, name) if is_root else None
        row_ids = _broadcast_tensor(bank.rows.row_ids if is_root else None, (n,), torch.int64, device, is_root, src, group)
        delta = _broadcast_tensor(bank.rows.delta if is_root else None, (n, width), torch.float32, device, is_root, src, group)
        masks = _broadcast_tensor(bank.masks if is_root else None, (n,), torch.float32, device, is_root, src, group)
        if not is_root:
            if n == 0:
                rows = ActiveRowBank.empty(width, device)
                banks[name] = ScoredBank(rows, rows.delta.new_empty(0), rows.delta.new_empty(0), None)
            else:
                rows = ActiveRowBank(
                    torch.zeros(n, dtype=torch.int64, device=device),
                    row_ids,
                    delta,
                    torch.ones(n, dtype=torch.int64, device=device),
                    torch.zeros((n, width), dtype=torch.float32, device=device),
                )
                banks[name] = ScoredBank(rows, torch.zeros(n, dtype=torch.float32, device=device), masks, None)
    if is_root:
        return state
    controllers = (
        {
            (0, pop.name): BudgetController.empty(
                contract_sha256=policy.frequency_contract_sha256,
                budget=pop.budget,
                kappa=policy.kappa,
            )
            for pop in policy.populations
        }
        if any(counts) else {}
    )
    memory = OnlineMemory(policy, banks["native"], banks["unigram"], controllers)
    return NativeTrajectoryState(_OWNER, 0, memory, history, state._binding, None)


def _sync_full_state(state, policy, device, rank, group):
    """Broadcast rank 0's complete canonical online state and ledgers to all EP peers."""
    src = dist.get_global_rank(group, 0) if group is not None else 0
    is_root = rank == 0
    ctl_arrays = []
    if is_root:
        ctl_meta = []
        for key, ctl in sorted(state.memory.controllers.items()):
            tsd = ctl.tensor_state_dict()
            ledger = tsd["ledger"]
            arrs = ledger["counts"]
            ctl_arrays.append(arrs)
            ctl_meta.append(dict(
                key=key,
                schema=tsd["schema"],
                budget=tsd["budget"],
                last_q=tsd["last_q"],
                ledger_schema=ledger["schema"],
                contract_sha256=ledger["contract_sha256"],
                kappa=ledger["kappa"],
                block_count=ledger["block_count"],
                lengths={k: int(len(arrs[k])) for k in _CONTROLLER_ARRAYS},
            ))
        meta = dict(
            source_history=state.source_history,
            banks={
                name: dict(
                    n=len(getattr(state.memory, name).rows),
                    has_priors=getattr(state.memory, name).priors is not None,
                )
                for name, _ in _BANK_SPECS
            },
            controllers=ctl_meta,
        )
    else:
        meta = None
    packet = [meta]
    dist.broadcast_object_list(packet, src=src, group=group, device=device)
    meta = packet[0]

    banks = {}
    for name, width in _BANK_SPECS:
        info = meta["banks"][name]
        n = info["n"]
        bank = getattr(state.memory, name) if is_root else None
        owner_ids = _broadcast_tensor(bank.rows.owner_ids if is_root else None, (n,), torch.int64, device, is_root, src, group)
        row_ids = _broadcast_tensor(bank.rows.row_ids if is_root else None, (n,), torch.int64, device, is_root, src, group)
        delta = _broadcast_tensor(bank.rows.delta if is_root else None, (n, width), torch.float32, device, is_root, src, group)
        counts = _broadcast_tensor(bank.rows.counts if is_root else None, (n,), torch.int64, device, is_root, src, group)
        base_rows = _broadcast_tensor(bank.rows.base_rows if is_root else None, (n, width), torch.float32, device, is_root, src, group)
        scores = _broadcast_tensor(bank.scores if is_root else None, (n,), torch.float32, device, is_root, src, group)
        masks = _broadcast_tensor(bank.masks if is_root else None, (n,), torch.float32, device, is_root, src, group)
        priors = (
            _broadcast_tensor(bank.priors if is_root else None, (n,), torch.float64, device, is_root, src, group)
            if info["has_priors"] else None
        )
        if not is_root:
            banks[name] = ScoredBank(ActiveRowBank(owner_ids, row_ids, delta, counts, base_rows), scores, masks, priors)

    budgets = {p.name: p.budget for p in policy.populations}
    controllers = {}
    for idx, item in enumerate(meta["controllers"]):
        src_arrs = ctl_arrays[idx] if is_root else None
        recv_arrs = {}
        for arr_name in _CONTROLLER_ARRAYS:
            length = item["lengths"][arr_name]
            vec = _broadcast_tensor(
                src_arrs[arr_name] if is_root else None, (length,), torch.int64, device, is_root, src, group
            )
            if not is_root:
                recv_arrs[arr_name] = vec.cpu()
        if not is_root:
            owner, pop_name = item["key"]
            tsd = dict(
                schema=item["schema"],
                budget=item["budget"],
                last_q=item["last_q"],
                ledger=dict(
                    schema=item["ledger_schema"],
                    contract_sha256=item["contract_sha256"],
                    kappa=item["kappa"],
                    block_count=item["block_count"],
                    counts=recv_arrs,
                ),
            )
            controllers[(owner, pop_name)] = BudgetController.from_tensor_state_dict(
                tsd,
                expected_contract_sha256=policy.frequency_contract_sha256,
                expected_budget=budgets[pop_name],
                expected_kappa=policy.kappa,
            )
    if is_root:
        return state
    memory = OnlineMemory(policy, banks["native"], banks["unigram"], controllers)
    return NativeTrajectoryState(_OWNER, 0, memory, tuple(meta["source_history"]), state._binding, None)


def _state_payload(state):
    # Keep the CPU tensors independent of any larger backing storages.
    def copy(t):
        return None if t is None else t.detach().to("cpu", copy=True).contiguous()

    data = dict(owner_name=state.owner_name, owner_id=state.owner_id, source_history=state.source_history,
                controllers={k: ctl.tensor_state_dict() for k, ctl in state.memory.controllers.items()},
                expert_index=None)
    for name in ("native", "unigram"):
        bank = getattr(state.memory, name)
        data[name] = {key: copy(getattr(bank, key)) for key in ("scores", "masks", "priors")}
        data[name]["rows"] = {key: copy(getattr(bank.rows, key)) for key in
                              ("owner_ids", "row_ids", "delta", "counts", "base_rows")}
    return data


def _rebind(backend, data):
    if data["owner_name"] != _OWNER or data["owner_id"] != 0 or data["expert_index"] is not None:
        raise ValueError("unexpected native evaluation owner or expert mode")
    policy = backend.policy
    budgets = {p.name: p.budget for p in policy.populations}
    controllers = {
        key: BudgetController.from_tensor_state_dict(
            value, expected_contract_sha256=policy.frequency_contract_sha256,
            expected_budget=budgets[key[1]], expected_kappa=policy.kappa)
        for key, value in data["controllers"].items()
    }

    def bank(part):
        rows = ActiveRowBank(**{k: v.to(backend.device) for k, v in part["rows"].items()})
        return ScoredBank(rows, **{k: None if part[k] is None else part[k].to(backend.device)
                                  for k in ("scores", "masks", "priors")})

    memory = OnlineMemory(policy, bank(data["native"]), bank(data["unigram"]), controllers)
    state = NativeTrajectoryState(_OWNER, 0, memory, data["source_history"], None)
    backend.set_initial_states({_OWNER: state})
    return backend.create_state(_OWNER)


def _save_state(path, record):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(dir=path.parent, prefix="." + path.name + "-", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as stream:
            torch.save(record, stream)
            stream.flush()
            os.fsync(stream.fileno())
        sha = digest(temp)
        os.replace(temp, path)
        return sha
    finally:
        Path(temp).unlink(missing_ok=True)


def _last_position(hidden, length):
    # Native Megatron is sequence-major. Also accept an explicitly batch-major
    # singleton lane. Preserve all hyper-connection streams in one feature axis.
    if isinstance(hidden, tuple):
        hidden = hidden[0]
    if not isinstance(hidden, torch.Tensor) or hidden.ndim < 3:
        raise ValueError("missing native hidden states")
    if hidden.shape[:2] == (length, 1):
        hidden = hidden[-1, 0]
    elif hidden.shape[:2] == (1, length):
        hidden = hidden[0, -1]
    else:
        raise ValueError("unexpected native hidden state axes")
    return hidden.detach().float().reshape(-1).clone()


def _observe_prompt(runtime, backend, state, prompt):
    binding = backend.query_forward.__self__
    layers = list(binding.language_model.decoder.layers)
    observed, heads = [], []

    def capture_layer(module, args, output):
        observed.append(_last_position(output, len(prompt)))

    def capture_head(module, args, kwargs):
        head_input = args[0] if args else kwargs.get("input_", kwargs.get("hidden_states"))
        heads.append(_last_position(head_input, len(prompt)))

    # The prompt run never receives target IDs. Requesting different references
    # must not change its length, layer values, head input or logits.
    with ExitStack() as hooks:
        for layer in layers:
            hooks.callback(layer.register_forward_hook(capture_layer).remove)
        hooks.callback(binding.output_layer.register_forward_pre_hook(capture_head, with_kwargs=True).remove)
        logits = ev.inference_logits(runtime, backend, state, prompt, question_kind="raw")
    if not layers or len(observed) != len(layers) or len(heads) != 1:
        raise ValueError("incomplete native decoder or head observations")
    result = dict(layers=torch.stack(observed).unsqueeze(0).cpu(), head=heads[0][None].cpu(),
                  logits=logits[:, -1].to("cpu", dtype=torch.float32, copy=True))
    if any(not torch.isfinite(obs).all() for obs in result.values()):
        raise ValueError("non-finite native observations")
    return result


class NativeSession:
    """One replicated online state per EP group, with one native reader per rank."""

    def __init__(self, runtime, identity):
        self.runtime = runtime
        self.rank, self.size, self.group = ev.collective_info(runtime)
        self.tokenizer = runtime.tokenizer
        self.max_length = runtime.max_length
        self._source = ev.canonical_sha256(identity)
        self.backend = self._backend()
        self.state = self.backend.create_state(_OWNER)

    def _backend(self):
        backend = self.runtime.inference_backend(expert_fallback=False)
        if not backend.inference_only or backend.topology.contract() != self.runtime.topology.contract():
            raise ValueError("native evaluator requires an inference-only backend on the active topology")
        # Training diagnostics accumulate every touched row for a whole update.
        # Disable their optional observer over the 35,000-block inference stream.
        backend._write_diagnostics = None
        return backend

    def memory_sha256(self):
        return ev.memory_sha256(self.state)

    def _ids(self, values, name, *, maximum=None, minimum=1):
        ids = ev.token_ids(values, name=name, maximum=maximum, minimum=minimum)
        if any(t >= self.backend.writer.vocab_size for t in ids):
            raise ValueError(name + " outside native vocabulary")
        return ids

    @torch.no_grad()
    def write(self, blocks, reset=False):
        """Append body blocks. Reset starts a new trajectory even for an empty list."""
        checked = []

        def check_sources():
            if type(reset) is not bool:
                raise ValueError("reset must be boolean")
            for block in blocks:
                checked.append(self._ids(block, "source block", maximum=128))
            return reset, ev.canonical_sha256(checked)

        ev.collective_preflight(self.runtime, check_sources)
        if reset:
            self.backend = self._backend()
            self.state = self.backend.create_state(_OWNER)
        started = time.monotonic()
        history_tokens = self.backend.framing.history_tokens
        for written, tokens in enumerate(checked, 1):
            inputs = (SourceInput(_OWNER, self.state, WriteBlock(tokens)),)
            encoded = self.backend.source_batch(inputs)
            if self.size == 1:
                self.state, = self.backend.write_batch(inputs, encoded)
            else:
                if self.rank == 0:
                    self.state, = self.backend.write_batch(inputs, encoded)
                if written < len(checked):
                    next_history = self.state.source_history + tokens
                    next_history = next_history[-history_tokens:] if history_tokens else ()
                    self.state = _sync_reader_state(
                        self.state, next_history, self.backend.policy,
                        self.backend.device, self.rank, self.group,
                    )
            if self.rank == 0 and written % 500 == 0:
                print(json.dumps(dict(written_blocks=written, total_blocks=len(checked),
                                      elapsed_seconds=time.monotonic() - started)), flush=True)
        if self.size > 1 and checked:
            self.state = _sync_full_state(
                self.state, self.backend.policy, self.backend.device, self.rank, self.group,
            )

    def save(self, path):
        """Publish a full native continuation including exposure ledgers and clocks."""
        bound = ev.collective_preflight(self.runtime, lambda: (self._source, self.memory_sha256()))

        def publish():
            payload = _state_payload(self.state)
            if _content_sha256(payload) != bound[1]:
                raise ValueError("native state changed while saving")
            return _save_state(path, dict(format=_FORMAT, source=bound[0], state_sha256=bound[1], state=payload))

        return ev.root_result(self.runtime, publish)

    def restore(self, path, expected_sha256):
        """Verify, rebind and publish the resumed state only after cross-rank agreement."""
        ready = []

        def restore_local():
            file = Path(path)
            if file.is_symlink() or not file.is_file() or digest(file) != expected_sha256:
                raise ValueError("wrong native continuation file")
            record = torch.load(file, map_location="cpu", weights_only=True)
            if record["format"] != _FORMAT or record["source"] != self._source:
                raise ValueError("native continuation belongs to a different run")
            backend = self._backend()
            state = _rebind(backend, record["state"])
            sha = ev.memory_sha256(state)
            if record["state_sha256"] != sha:
                raise ValueError("native continuation content changed")
            ready.append((backend, state))
            return expected_sha256, self._source, sha

        _, _, sha = ev.collective_preflight(self.runtime, restore_local)
        self.backend, self.state = ready[0]
        return sha

    @torch.no_grad()
    def export(self, path, identity):
        """Save only effective FP32 two-bank residuals for the vLLM workers."""
        ev.collective_preflight(self.runtime, lambda: (
            self._source, self.memory_sha256(), ev.canonical_sha256(identity)))

        def publish():
            return save_vllm_snapshot(
                path, memory=self.state.memory, layout=self.runtime.adapter.layout,
                vocab_size=self.backend.writer.vocab_size, source_owner_id=self.state.owner_id,
                identity=identity)["sha256"]

        return ev.root_result(self.runtime, publish)

    @torch.no_grad()
    def probe(self, prompt_ids, targets=(), layers=False):
        """Observe the prompt end and score the exact continuation, excluding implicit EOS.

        Peers may supply different lengths and tokens. Only the number and kind
        of model forwards in each wave must agree across the expert group.
        """
        def check():
            prompt = self._ids(prompt_ids, "prompt")
            target = self._ids(targets, "targets", minimum=0)
            if type(layers) is not bool or not (layers or target):
                raise ValueError("expected a native observation or scoring request")
            if len(prompt) + max(0, len(target)-1) > self.max_length:
                raise ValueError("probe exceeds native context")
            return layers, bool(target)

        ev.collective_preflight(self.runtime, check)
        prompt, target = tuple(prompt_ids), tuple(targets)
        observed = {}
        if layers:
            def capture():
                observed.update(_observe_prompt(self.runtime, self.backend, self.state, prompt))
            ev.collective_preflight(self.runtime, capture)

        losses = []
        if target:
            logits = ev.inference_logits(self.runtime, self.backend, self.state,
                                         prompt + target[:-1], question_kind="raw")[0]
            targets_t = torch.tensor(target, dtype=torch.long, device=logits.device)
            # The last prompt logit predicts the first reference token. Chunk
            # the FP32 conversion so it never duplicates a whole long vocabulary trace.
            values = torch.cat([
                F.cross_entropy(chunk.float(), labels, reduction="none")
                for chunk, labels in zip(logits[len(prompt)-1:].split(32), targets_t.split(32), strict=True)
            ])
            if not torch.isfinite(values).all():
                raise ValueError("non-finite native teacher-forced losses")
            losses = values.cpu().tolist()
        total = sum(losses, 0.)
        return dict(**observed, prompt_tokens=len(prompt), target_tokens=len(losses), token_nll=losses,
                    nll_sum=total, nll=total / len(losses) if losses else None)


@contextmanager
def open_runtime(config, run, checkpoint):
    """Load the same calibrated EP4 inference runtime and committed endpoint as native QA."""
    if config is None:
        config = Path(run) / "config.json"
    if not isinstance(config, dict):
        config = load_config(config)
    if config.get("expert_fallback"):
        raise ValueError("the fixed two-bank reader cannot apply expert fallback")
    with build_runtime(config, prepared=config["prepared"], calibration=config["calibration"]) as runtime:
        receipt = load_evaluation_checkpoint(runtime, checkpoint, config["prepared"], run=run, split="test")
        identity = dict(checkpoint_sha256=receipt["checkpoint_sha256"], step=receipt["completed_updates"],
                        model=runtime.identity["model"], runtime=runtime.identity, expert_fallback=False)
        # Native method contracts can contain tuples. Bind the JSON form so a
        # manifest read back during resume compares equal to this identity.
        identity = json.loads(json.dumps(identity, allow_nan=False))
        ev.collective_preflight(runtime, lambda: ev.canonical_sha256(identity))
        with ev.preserve_runtime(runtime):
            yield NativeSession(runtime, identity), identity
