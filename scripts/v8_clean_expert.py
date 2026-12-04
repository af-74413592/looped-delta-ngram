"""Inference-only single-row adaptation of the November 15 expert lookup."""
from collections import OrderedDict
from contextlib import contextmanager, ExitStack
from dataclasses import dataclass
from functools import cached_property
import hashlib
import time
from unittest.mock import patch

import numpy as np
import torch

import v8_clean_runtime as runtime
from train_v4_e01 import ENCODING_PREFIX


THRESHOLD = 269
MU_SHA256 = "e8cb55fc332531575a93531cd433f4867cc9bdd66d6ad3c79bd07cf078662092"


class ExpertCodes:
    """Codes from a separate clean forward on the existing frozen backbone."""
    def __init__(self, model, mu, k=32):
        self.model = model
        self.mu = mu.to(device=next(model.parameters()).device, dtype=torch.float32)
        self.layers, self.units = self.mu.shape
        self.k = k
        self.source_cache = OrderedDict()
        self.reset()

    @classmethod
    def load(cls, runner, path):
        with path.open("rb") as handle:
            if hashlib.sha256(handle.read()).hexdigest() != MU_SHA256:
                raise ValueError("expert TRAIN mean digest differs")
            handle.seek(0)
            mu = torch.load(handle, map_location="cpu", weights_only=True)["mu"]
        if mu.shape != (36, 12288) or mu.dtype != torch.float32:
            raise ValueError("invalid TRAIN mean")
        return cls(runner.pilot.base.model, mu)

    def reset(self):
        self.prefix, self.cache = (), None

    def capture(self, ids, positions, *, query=False):
        full = tuple(ids)
        key = full, tuple(positions)
        if not query and key in self.source_cache:
            self.source_cache.move_to_end(key)
            return self.source_cache[key]
        offset = len(self.prefix) if query else 0
        if query and (full[:offset] != self.prefix or min(positions) < offset):
            self.reset()
            offset = 0
        device = self.mu.device
        pos = torch.tensor(positions, device=device) - offset
        codes = []

        def hook(layer):
            def capture_layer(_, args):
                x = args[0][0].index_select(0, pos).float() - self.mu[layer]
                # Same stable descending excess order as np.argsort(kind="stable")
                # in the original expert_top32, including ascending-ID ties.
                best = torch.argsort(x, descending=True, stable=True)[:, :self.k]
                codes.append(best.sort().values.to(torch.int32))
            return capture_layer

        with torch.no_grad(), ExitStack() as stack:
            for i, layer in enumerate(self.model.layers):
                stack.callback(layer.mlp.down_proj.register_forward_pre_hook(hook(i)).remove)
            tokens = torch.tensor([full[offset:]], device=device)
            result = self.model(input_ids=tokens, past_key_values=self.cache if query else None,
                                use_cache=query, return_dict=True)
            if query:
                self.prefix, self.cache = full, result.past_key_values
            compact = torch.stack(codes, dim=1).cpu().numpy().astype(np.uint16)
        if not query:
            self.source_cache[key] = compact
            while len(self.source_cache) > 128:
                self.source_cache.popitem(last=False)
        return compact


@dataclass
class Record:
    key: tuple
    block: int
    position: int
    code: np.ndarray
    contributors: tuple


class RowIndex:
    def __init__(self, records, units):
        self.records, self.units = records, units

    @cached_property
    def search(self):
        order = sorted(self.records, key=lambda row: (-len(self.records[row].key),
            -self.records[row].block, -self.records[row].position, row))
        codes = np.stack([self.records[r].code for r in order])
        layers, width = codes.shape[1:]
        offsets = np.arange(layers, dtype=np.int32)[:, None] * self.units
        ids = (codes + offsets).reshape(-1)
        # Inverted lists of rows containing each layer/neuron pair.
        ends = np.cumsum(np.bincount(ids, minlength=layers*self.units))
        ptr = np.concatenate(([0], ends))
        rows = (np.argsort(ids, kind="stable") // (layers * width)).astype(np.int32)
        return order, offsets, ptr, rows

    def best(self, queries):
        order, offsets, ptr, rows = self.search
        result = []
        for query in queries:
            ids = (query + offsets).ravel()
            start = ptr[ids]
            lengths = ptr[ids + 1] - start
            stops = lengths.cumsum()
            positions = np.arange(stops[-1]) + np.repeat(start - (stops - lengths), lengths)
            counts = np.bincount(rows[positions], minlength=len(order))
            i = counts.argmax()
            result.append((order[i],int(counts[i])))
        return result


class IndexedState(runtime.V8CleanState):
    def fork(self):
        result = super().fork()
        result.__class__ = IndexedState
        result.expert_index = self.expert_index
        return result


@contextmanager
def attach_expert(runner, provider, *, enabled=True, audit=True):
    if not enabled:
        yield
        return
    encode, write, native = runner.encode, runner.write_encoded_block, runner.native
    write_world, generate = runner.write_world, runner.generate_question
    source_prefix = runner.pilot.ids(ENCODING_PREFIX)
    in_source = False
    misses = []
    query_reads = 0
    started = None

    def exact_encode(*args, **kwargs):
        nonlocal in_source
        in_source = True
        try:
            return encode(*args, **kwargs)
        finally:
            in_source = False

    def indexed_write(state, ids, *args, **kwargs):
        block = state.commits["D1"]
        events = runner.memory.events_for(ids)
        winners = {(h,b): key for p,h,b,key in events}
        retained = [(p,(h,b)) for p,h,b,key in events if winners[(h,b)] == key]
        touched = sorted(winners)
        lookup = {row:i for i,row in enumerate(touched)}
        nonzero = {}
        cap = runtime.smooth_target_cap

        def observed_cap(raw, limits):
            target = cap(raw, limits)
            inv = torch.tensor([lookup[row] for _,row in retained], device=target.device)
            sums = target.new_zeros(len(touched), target.shape[1]).index_add_(0, inv, target)
            nonzero.update(zip(touched, sums.ne(0).any(-1).tolist()))
            return target

        with patch.object(runtime, "smooth_target_cap", observed_cap):
            after = write(state, ids, *args, **kwargs)
        latest = {row:p for p,row in retained if row in after.delta}
        positions = sorted(set(latest.values()))
        by_pos = {}
        if positions:
            codes = provider.capture(source_prefix + list(ids), [len(source_prefix)+p for p in positions])
            by_pos = dict(zip(positions,codes))
        old = state.expert_index.records if isinstance(state, IndexedState) else {}
        rows = {row:old[row] for row in after.delta if row not in latest}
        for row, p in latest.items():
            key = tuple(after.row_keys[row])
            history = old[row].contributors if row in old and old[row].key == key else ()
            rows[row] = Record(key, block, p, by_pos[p], history + ((block,) if nonzero[row] else ()))
        after.__class__ = IndexedState
        after.expert_index = RowIndex(rows, provider.units)
        return after

    def query_read(state, ids, start=0, orders=(1,2,3)):
        nonlocal query_reads
        base = native(state, ids, start=start, orders=orders)
        if in_source:
            return base
        if start == 0:
            provider.reset()
        traces = runner.memory.read_trace(state, ids, start=start, allowed_orders=orders)
        query_reads += len(traces)
        positions = [r["position"] for r in traces if r["row"] is None]
        if not positions:
            return base
        if not state.delta:
            if audit:
                misses.extend((p,None,None,None) for p in positions)
            return base
        index = state.expert_index
        queries = provider.capture(ids, positions, query=True)
        for p, (donor, overlap) in zip(positions, index.best(queries)):
            accepted = overlap >= THRESHOLD
            if accepted:
                base[p-start] = state.delta[donor] * state.masks[donor]
            if audit:
                misses.append((p, overlap, donor if accepted else None,
                               index.records[donor].contributors if accepted else None))
        return base

    def timed_world(world):
        nonlocal started, query_reads
        started, query_reads = time.monotonic(), 0
        misses.clear()
        return write_world(world)

    def observed_generation(*args, **kwargs):
        nonlocal query_reads
        misses.clear()
        query_reads = 0
        begin = time.monotonic()
        result = generate(*args, **kwargs)
        result["expert"] = {"reads":query_reads, "misses":list(misses),
            "seconds":time.monotonic() - (started if started is not None else begin)}
        return result

    with ExitStack() as stack:
        for name, fn in (("encode",exact_encode),("write_encoded_block",indexed_write),
                         ("native",query_read),("write_world",timed_world),("generate_question",observed_generation)):
            stack.enter_context(patch.object(runner,name,fn))
        try:
            yield
        finally:
            provider.reset()
