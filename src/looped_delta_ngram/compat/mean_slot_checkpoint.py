"""Read archived single-row writer bundles and calibration artifacts."""
from pathlib import Path
import hashlib,json,struct
import torch
from torch import Tensor

_RUNTIME_FIELDS=('seed','budget','c_max','epsilon','hidden_size','row_dim','buckets','writer_width','head_dim',
    'right_window','idf_enabled','max_block_tokens','baseline_tensor_sha256','kappa_forward_init','kappa_backward_init',
    'pool_calibration_sha256','pool_calibration_contract_sha256','cap_calibration_sha256',
    'frequency_manifest_sha256','model_manifest_sha256','tokenizer_verification_sha256',
    'capture','precision_contract','feature_order','injection_boundary')


def checkpoint_runtime_contract(saved):
    """Project old and current bundles onto path-independent runtime values."""
    method=saved.get('method_contract',{})
    if not isinstance(method,dict):raise ValueError('checkpoint method contract must be a mapping')
    pooling=method.get('pooling',{})
    if not isinstance(pooling,dict):raise ValueError('checkpoint pooling contract must be a mapping')
    expected={name:pooling[name] for name in _RUNTIME_FIELDS if name in pooling}
    def bind(name,value):
        if name in expected and expected[name]!=value:
            raise ValueError('checkpoint calibration contract conflicts: '+name)
        expected[name]=value
    legacy=pooling.get('v8_clean',method.get('v8_clean',{}))
    if isinstance(legacy,dict):
        for name in ('seed','budget','row_dim','writer_width'):
            if name in legacy:bind(name,legacy[name])
        if 'buckets_per_order' in legacy:bind('buckets',legacy['buckets_per_order'])
    frequency=pooling.get('v7_frequency',{})
    if isinstance(frequency,dict) and 'manifest_sha256' in frequency:
        bind('frequency_manifest_sha256',frequency['manifest_sha256'])
    inputs=method.get('input_files',{})
    if isinstance(inputs,dict):
        for key,name in (('pool_calibration','pool_calibration_sha256'),('cap_calibration','cap_calibration_sha256'),
                         ('frequencies','frequency_manifest_sha256'),('model_manifest','model_manifest_sha256'),
                         ('tokenizer_verification','tokenizer_verification_sha256')):
            if key in inputs and isinstance(inputs[key],dict) and 'sha256' in inputs[key]:
                bind(name,inputs[key]['sha256'])
    explicit=saved.get('runtime_contract',{})
    if not isinstance(explicit,dict):raise ValueError('checkpoint runtime contract must be a mapping')
    for name in _RUNTIME_FIELDS:
        if name in explicit:bind(name,explicit[name])
    return expected


def tensor_hash(items):
    h = hashlib.sha256()
    for name, value in sorted(items):
        v = value.detach().cpu().contiguous()
        h.update(json.dumps([name, str(v.dtype), list(v.shape)]).encode())
        h.update(v.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()
def _tensor_spec(value: Tensor) -> dict:
    if (not isinstance(value, Tensor) or value.layout != torch.strided
            or value.device.type == "meta"):
        raise ValueError("module state must contain only materialized strided tensors")
    return {"shape": list(value.shape), "dtype": str(value.dtype)}

def _content_sha256(value) -> str:
    """Hash typed, length-framed content, independent of torch archive metadata.

    This detects accidental corruption, not a malicious author who can replace
    both a checkpoint and its digest. Tensor bytes retain dtype and shape, and
    state_dict's module-version metadata is included as well.
    """
    digest = hashlib.sha256()

    def frame(tag: bytes, data: bytes = b""):
        digest.update(tag)
        digest.update(struct.pack("!Q", len(data)))
        digest.update(data)

    def visit(item):
        if isinstance(item, Tensor):
            frame(b"tensor")
            visit(_tensor_spec(item))
            # Preserve the existing byte-framed digest without allocating a
            # second tensor-sized Python bytes object (potentially GiB for
            # occurrence rows). CPU/contiguous conversion may still copy the
            # tensor itself; save/restore snapshots are not constant-memory.
            data = memoryview(item.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy())
            digest.update(b"bytes")
            digest.update(struct.pack("!Q", len(data)))
            for start in range(0, len(data), 1024 * 1024):
                digest.update(data[start:start + 1024 * 1024])
        elif isinstance(item, dict):
            frame(b"dict", str(len(item)).encode("ascii"))
            for key in sorted(item, key=lambda key: (type(key).__name__, str(key))):
                visit(key)
                visit(item[key])
            if hasattr(item, "_metadata"):
                frame(b"metadata")
                visit(item._metadata)
            else:
                frame(b"no_metadata")
        elif type(item) in (list, tuple):
            frame(type(item).__name__.encode("ascii"), str(len(item)).encode("ascii"))
            for entry in item:
                visit(entry)
        elif item is None:
            frame(b"none")
        elif type(item) is bool:
            frame(b"bool", b"1" if item else b"0")
        elif type(item) is int:
            frame(b"int", str(item).encode("ascii"))
        elif type(item) is float:
            frame(b"float", struct.pack("!d", item))
        elif type(item) is str:
            frame(b"str", item.encode("utf-8"))
        else:
            raise ValueError("checkpoint contains an unsupported content type")

    visit(value)
    return digest.hexdigest()

def read_bundle(path):
    saved=torch.load(path,map_location='cpu',weights_only=False)
    if saved.get('schema') not in ('mean_slot_training','v8_clean_8b_training_v1'):
        raise ValueError('not a single-row mean writer checkpoint')
    claimed=saved.pop('content_sha256',None)
    if claimed is not None and claimed!=_content_sha256(saved):
        raise ValueError('checkpoint content hash differs')
    if tensor_hash(saved['writer'].items())!=saved['writer_sha256']:
        raise ValueError('checkpoint writer hash differs')
    return saved

def load_calibration(pool_path,cap_path):
    pool=torch.load(pool_path,map_location='cpu',weights_only=True)
    receipt=json.loads(Path(pool_path).with_suffix('.receipt.json').read_bytes())
    if receipt['calibration_sha256']!=hashlib.sha256(Path(pool_path).read_bytes()).hexdigest():
        raise ValueError('pool calibration digest differs')
    if receipt['contract']!=pool['contract'] or receipt['contract_sha256']!=pool['contract_sha256']:
        raise ValueError('pool calibration contract differs')
    cap=json.loads(Path(cap_path).read_bytes())
    if cap['status']!='complete' or cap['epsilon']!=.01*cap['c_max']:
        raise ValueError('cap calibration differs')
    if tensor_hash([('baseline',pool['baseline'])])!=pool['contract']['baseline_tensor_sha256']:
        raise ValueError('pool baseline digest differs')
    return pool,cap

def raw_episode(episode):
    if episode.get('schema')=='v7_raw_lm_episode_v1':
        return {**episode,'schema':'raw_lm_episode'}
    return episode
