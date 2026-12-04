"""Construct the frozen backbone and calibrated single-row memory directly."""
from pathlib import Path
import copy
import hashlib
import torch
from ...common.addressing import TokenNormalizer,MMapKeyFrequency
from ...common.text import ENCODING_PREFIX
from ...compat.mean_slot_checkpoint import load_calibration,tensor_hash
from .backbone import FrozenQwenPilot
from .attention import AttentionSumCapture,PRECISION_CONTRACT
from .pooling import BidirectionalExcessAttentionPool
from .memory import MeanSlotConfig,MeanSlotMemory
from .runner import MeanSlotRunner


def calibration_contract(config,*,calibration=None,caps=None):
    """Read the numerical/input binding without constructing the backbone.

    Artifact contents are bound by digest; file locations and source-code
    fingerprints are deliberately absent from this runtime contract.
    """
    if config.get('seed',17)!=17:raise ValueError('the formal initialization uses seed 17')
    if calibration is None or caps is None:
        calibration,caps=load_calibration(config['pool_calibration'],config['cap_calibration'])
    result=dict(method='mean_slot',seed=17,budget=10.,c_max=caps['c_max'],epsilon=caps['epsilon'],
        kappa_forward_init=calibration['kappa_forward_init'],
        kappa_backward_init=calibration['kappa_backward_init'],
        pool_calibration_contract_sha256=calibration['contract_sha256'],
        baseline_tensor_sha256=tensor_hash([('baseline',calibration['baseline'])]),
        capture=dict(layers=36,query_heads=32,kv_heads=8),
        precision_contract=dict(PRECISION_CONTRACT),
        feature_order=['H','right_mean_4','excess_future','excess_past'],
        injection_boundary='before decoder layers[1] in prefill and every decode step')
    memory_config=MeanSlotConfig(c_max=caps['c_max'],epsilon=caps['epsilon'])
    for name in ('hidden_size','row_dim','buckets','writer_width','head_dim','right_window','idf_enabled'):
        result[name]=getattr(memory_config,name)
    result['max_block_tokens']=128
    for key,name in (('pool_calibration','pool_calibration_sha256'),('cap_calibration','cap_calibration_sha256'),
                     ('frequencies','frequency_manifest_sha256'),('model_manifest','model_manifest_sha256'),
                     ('tokenizer_verification','tokenizer_verification_sha256')):
        if key in config:
            with Path(config[key]).open('rb') as stream:
                result[name]=hashlib.file_digest(stream,'sha256').hexdigest()
    return result


def runtime_contract(runner,contract=None):
    """Bind values that a writer tensor state_dict cannot carry."""
    result=copy.deepcopy(getattr(runner,'calibration_contract',{}) if contract is None else contract)
    config=runner.memory.config
    for name in ('seed','c_max','epsilon','hidden_size','row_dim','buckets','writer_width','head_dim',
                 'right_window','idf_enabled'):
        result[name]=getattr(config,name)
    result.update(method='mean_slot',budget=runner.memory.budget,max_block_tokens=runner.max_block_tokens,
        baseline_tensor_sha256=tensor_hash([('baseline',runner.writer.excess_pool.baseline)]))
    return result


def build_runner(config):
    if config.get('seed',17)!=17:raise ValueError('the formal initialization uses seed 17')
    calibration,caps=load_calibration(config['pool_calibration'],config['cap_calibration'])
    contract=calibration_contract(config,calibration=calibration,caps=caps)
    pilot=FrozenQwenPilot.from_pretrained(config['model'],config.get('device','cuda:0'),
        qa_checkpointing=config.get('activation_checkpointing',False))
    capture=None
    try:
        if pilot.ids(ENCODING_PREFIX)!=calibration['prefix_ids']:
            raise ValueError('source prefix differs from its calibration')
        normalizer=TokenNormalizer(pilot.tokenizer)
        frequencies=MMapKeyFrequency.load(config['frequencies'],normalizer)
        memory=MeanSlotMemory(MeanSlotConfig(c_max=caps['c_max'],epsilon=caps['epsilon']),normalizer,frequencies)
        # Preserve registration order in the archived state dict.
        projection=memory.W1.next_token_projection
        del memory.W1.next_token_projection
        pool=BidirectionalExcessAttentionPool(calibration['baseline'],calibration['kappa_forward_init'],
            calibration['kappa_backward_init'],learnable=True)
        memory.W1.add_module('excess_pool',pool)
        memory.W1.add_module('next_token_projection',projection)
        memory.to(pilot.device)
        capture=AttentionSumCapture(pilot.base.model,expected_layers=36,expected_query_heads=32,expected_kv_heads=8)
        runner=MeanSlotRunner(pilot,memory,arm=config.get('readout_arm',config.get('arm')),
            attention_capture=capture,cache_sources=config.get('cache_sources',256))
        runner.calibration_contract=runtime_contract(runner,contract)
        return runner,{**runner.calibration_contract,
            'initialization_sha256':tensor_hash(runner.writer.state_dict().items())}
    except BaseException:
        if capture is not None:capture.close()
        raise
