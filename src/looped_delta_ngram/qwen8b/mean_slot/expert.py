"""Query-only neuron-code borrowing from exact active rows."""
from collections import OrderedDict
from contextlib import contextmanager, ExitStack
from dataclasses import dataclass
from functools import cached_property
import hashlib
import numpy as np
import torch
from ...common.text import ENCODING_PREFIX
THRESHOLD=269
MU_SHA256="e8cb55fc332531575a93531cd433f4867cc9bdd66d6ad3c79bd07cf078662092"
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

class ExpertLookup:
    def __init__(self,runner,provider):
        self.runner,self.provider=runner,provider
        self.prefix=runner.pilot.ids(ENCODING_PREFIX)
        self.misses=[]
    def write(self,state,ids,hidden,embeddings,*,feature_quadruples):
        memory=self.runner.memory
        block=state.commits['D1']
        events=memory.events_for(ids)
        winners={(h,b):k for p,h,b,k in events}
        retained=[(p,(h,b)) for p,h,b,k in events if winners[(h,b)]==k]
        nonzero={}
        def observe(rows,inverse,target):
            sums=target.new_zeros(len(rows),target.shape[1]).index_add_(0,inverse,target)
            nonzero.update(zip(rows,sums.ne(0).any(-1).tolist()))
        previous=memory.write_observer
        memory.write_observer=observe
        try:
            after=memory.write_block(state,ids,hidden,embeddings,feature_quadruples=feature_quadruples)
        finally:memory.write_observer=previous
        latest={row:p for p,row in retained if row in after.delta}
        positions=sorted(set(latest.values()))
        codes=self.provider.capture(self.prefix+list(ids),[len(self.prefix)+p for p in positions]) if positions else []
        by_pos=dict(zip(positions,codes))
        old=state.expert_index.records if state.expert_index is not None else {}
        records={row:old[row] for row in after.delta if row not in latest}
        for row,p in latest.items():
            key=tuple(after.row_keys[row])
            history=old[row].contributors if row in old and old[row].key==key else ()
            records[row]=Record(key,block,p,by_pos[p],history+((block,) if nonzero[row] else ()))
        after.expert_index=RowIndex(records,self.provider.units)
        return after
    def read(self,state,ids,residual,*,start,orders):
        if start==0:
            self.provider.reset(); self.misses.clear()
        traces=self.runner.memory.read_trace(state,ids,start=start,allowed_orders=orders)
        positions=[r['position'] for r in traces if r['row'] is None]
        if not positions or not state.delta:return residual
        if state.expert_index is None:
            raise ValueError('expert lookup must be enabled while encoding the source')
        queries=self.provider.capture(ids,positions,query=True)
        for p,(donor,overlap) in zip(positions,state.expert_index.best(queries)):
            accepted=overlap>=THRESHOLD
            if accepted:residual[p-start]=state.delta[donor]*state.masks[donor]
            self.misses.append((p,overlap,donor if accepted else None,
                state.expert_index.records[donor].contributors if accepted else None))
        return residual

@contextmanager
def attach_expert(runner,provider,*,enabled=True):
    if not enabled:
        yield
        return
    previous=runner.expert
    if previous is not None:raise ValueError('expert lookup already active')
    if runner.writer.training:raise ValueError('expert lookup is inference-only; call writer.eval() first')
    runner.expert=ExpertLookup(runner,provider)
    try:yield
    finally:
        runner.expert=previous
        provider.reset()
