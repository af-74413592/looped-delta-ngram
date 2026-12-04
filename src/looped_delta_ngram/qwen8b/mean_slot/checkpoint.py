"""Atomic writer checkpoints, independent of source-code fingerprints."""
from pathlib import Path
import copy
import hashlib,json
import os
import random
import tempfile
import torch
from ...compat.mean_slot_checkpoint import read_bundle,tensor_hash,_content_sha256,checkpoint_runtime_contract
from .factory import build_runner,runtime_contract


def validate_calibration_contract(saved,actual):
    """Validate archived runtime semantics before applying any writer tensor.

    Legacy contracts are projected onto semantic fields. Their source hashes,
    schema names, paths, and unrelated evaluation metadata are not compared.
    """
    expected=checkpoint_runtime_contract(saved)
    required=('c_max','epsilon','seed','budget')
    if any(name not in expected for name in required):
        raise ValueError('checkpoint is missing its non-tensor calibration binding')
    for name,value in expected.items():
        if name not in actual or actual[name]!=value:
            raise ValueError('checkpoint calibration differs: '+name)
    return dict(checked_fields=sorted(expected),source_fingerprints_required=False)

def _cpu_snapshot(value):
    if isinstance(value,torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value,dict):
        result=copy.copy(value)
        for key,item in value.items():result[key]=_cpu_snapshot(item)
        if hasattr(value,'_metadata'):result._metadata=copy.deepcopy(value._metadata)
        return result
    if isinstance(value,list):return [_cpu_snapshot(item) for item in value]
    if isinstance(value,tuple):return tuple(_cpu_snapshot(item) for item in value)
    return copy.deepcopy(value)


def save_checkpoint(path,runner,optimizer=None,*,step,contract=None,rng=None,capture_rng=False):
    """Publish one immutable snapshot, optionally including optimizer and RNG.

    ``capture_rng=True`` records Python, CPU Torch, and initialized CUDA RNGs.
    Alternatively supply a pre-captured ``rng`` dictionary. Saving never changes
    model parameters, gradients, modes, or any RNG state.
    """
    path=Path(path)
    if path.exists():raise FileExistsError(path)
    if type(step) is not int or step<0:raise ValueError('step must be a nonnegative integer')
    if runner.readout_arm not in ('R','X'):raise ValueError('arm must be R or X')
    if type(capture_rng) is not bool or (capture_rng and rng is not None):
        raise ValueError('choose either supplied RNG state or capture_rng')
    if capture_rng:
        rng=dict(python=random.getstate(),torch=torch.get_rng_state(),
                 cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else [])
    writer=_cpu_snapshot(runner.writer.state_dict())
    value=dict(schema='mean_slot_training',readout_arm=runner.readout_arm,step=step,
               writer=writer,writer_sha256=tensor_hash(writer.items()),
               method_contract=_cpu_snapshot({} if contract is None else contract),
               runtime_contract=runtime_contract(runner))
    validate_calibration_contract(value,value['runtime_contract'])
    if optimizer is not None:value['optimizer']=_cpu_snapshot(optimizer.state_dict())
    if rng is not None:value['rng']=_cpu_snapshot(rng)
    value['content_sha256']=_content_sha256(value)
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary=None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent,prefix='.checkpoint-',suffix='.tmp',delete=False) as stream:
            temporary=Path(stream.name)
            torch.save(value,stream)
            stream.flush()
            os.fsync(stream.fileno())
        # Hard-link publication is atomic and fails if another writer won the path.
        os.link(temporary,path)
        if os.name=='posix':
            descriptor=os.open(path.parent,os.O_RDONLY)
            try:os.fsync(descriptor)
            finally:os.close(descriptor)
    finally:
        if temporary is not None:temporary.unlink(missing_ok=True)
    return dict(step=step,readout_arm=runner.readout_arm,writer_sha256=value['writer_sha256'],
                content_sha256=value['content_sha256'])


def load_checkpoint(run,checkpoint,*,device='cuda:0'):
    config=json.loads((Path(run)/'config.json').read_bytes())
    saved=read_bundle(checkpoint)
    arm=config.get('readout_arm',config.get('arm'))
    if saved['readout_arm']!=arm:raise ValueError('checkpoint arm differs')
    runner,contract=build_runner({**config,'device':device})
    try:
        calibration=validate_calibration_contract(saved,runtime_contract(runner,contract))
        runner.writer.load_state_dict(saved['writer'],strict=True)
        if tensor_hash(runner.writer.state_dict().items())!=saved['writer_sha256']:
            raise ValueError('loaded writer hash differs')
        runner.writer.eval()
        return runner,config,contract,dict(step=saved['step'],readout_arm=arm,
            checkpoint_sha256=hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest(),writer_sha256=saved['writer_sha256'],
            calibration_binding=calibration)
    except BaseException:
        runner.close()
        raise
