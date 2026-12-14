"""Optional ZeroGPU boundary. Only import this module on a ZeroGPU launch."""
from contextlib import closing, contextmanager
from dataclasses import replace
from uuid import uuid4
from weakref import WeakValueDictionary

import spaces
import torch

from ..bucket_delta.memory import RowState
from ..evaluation.chain import BucketDeltaChain

# Workers fork after model placement. Pass a handle, never a model, a lock or
# a browser's session registry. Do not retain services after their UI closes.
_SERVICES = WeakValueDictionary()
_MEAN_FIELDS = ("delta", "masks", "scores")


def _pack(session):
    """Send a few contiguous CPU arrays, not thousands of tensor storage FDs."""
    if not session.rows:
        return session, (), {}
    state = session.memory
    if session.method == "mean_slot":
        keys = tuple(state.delta)
        columns = {name: torch.stack([getattr(state, name)[k] for k in keys]).numpy()
                   for name in _MEAN_FIELDS}
        meta = replace(state, delta={}, masks={}, scores={})
    else:
        keys = [(k, r.key, r.blocks, r.cap, r.frequency) for k, r in state.rows.items()]
        columns = {name: torch.stack([getattr(r, name) for r in state.rows.values()]).numpy()
                   for name in BucketDeltaChain._TENSORS}
        meta = replace(state, rows={})
    return replace(session, memory=meta), keys, columns


def _unpack(packet):
    session, keys, arrays = packet
    if not keys:
        return session
    columns = {k: torch.from_numpy(v).unbind() for k, v in arrays.items()}
    if session.method == "mean_slot":
        state = replace(session.memory, **{k: dict(zip(keys, col)) for k, col in columns.items()})
    else:
        rows = {k: RowState(key=key, blocks=n, cap=cap, frequency=freq,
                            **{name: col[i] for name, col in columns.items()})
                for i, (k, key, n, cap, freq) in enumerate(keys)}
        state = replace(session.memory, rows=rows)
    return replace(session, memory=state)


@spaces.GPU(duration=120)
def write(handle, packet, text):
    return _pack(_SERVICES[handle].feed(_unpack(packet), text))


@spaces.GPU(duration=120)
def decode(handle, packet, text, options):
    with closing(_SERVICES[handle].turn(_unpack(packet), text, **options)) as stream:
        for event, updated in stream:
            yield event, _pack(updated) if updated is not None else None


@contextmanager
def _worker_errors():
    # The SDK wraps exceptions raised by a worker. Keep validation and OOM
    # messages localizable, but leave quota and scheduler errors to Spaces.
    try:
        yield
    except Exception as exc:
        cause = getattr(exc, "exception", None)
        if isinstance(cause, (ValueError, torch.cuda.OutOfMemoryError)):
            raise cause from exc
        raise


class ZeroGPU:
    def __init__(self, service):
        self.service = service
        self.handle = uuid4().hex
        _SERVICES[self.handle] = service

    def feed(self, session, text):
        with _worker_errors():
            return _unpack(write(self.handle, _pack(session), text))

    def turn(self, session, text, **options):
        with _worker_errors(), closing(decode(self.handle, _pack(session), text, options)) as stream:
            for event, packet in stream:
                yield event, _unpack(packet) if packet is not None else None
