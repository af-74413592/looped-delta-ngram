"""Synchronous native free generation and read-only natural-text validation.

Every expert rank runs a real, unpadded lane. Equal-source-length seats keep
source and optional router-code forwards aligned; short groups copy their
first real record. Completed lanes continue their own autoregressive tokens
until all lanes finish, while only their first-EOS result is reported.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import random

import numpy as np
import torch
import torch.distributed as dist

from ...common.scoring import score_row, summarize_outputs, policy_contract, VALIDATION_STRATA, VALIDATION_COUNTS
from .adjoint import DirectBackward
from .backend import NativeForwardFrame, merge_expert_indices, merge_read_views
from .checkpoint import _content_sha256
from .distributed import DistributedTopology
from .native_bridge import NativeReadBatch
from .schedule import SourceInput, WriteBlock, UpdatePlan, make_raw_trajectory, execute_update, normalize_question_kind


def canonical_sha256(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
        ensure_ascii=False, allow_nan=False).encode('utf8')).hexdigest()


def file_sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def collective_info(runtime):
    topology = runtime.topology
    if not isinstance(topology, DistributedTopology):
        raise TypeError('native evaluation requires an explicit DistributedTopology')
    topology.validate()
    size = topology.expert_parallel_size
    rank = dist.get_rank(topology.expert_group) if size > 1 else 0
    return rank, size, topology.expert_group


def gather_objects(runtime, value):
    _, size, group = collective_info(runtime)
    if size == 1:
        return [value]
    peers = [None] * size
    dist.all_gather_object(peers, value, group=group)
    return peers


def collective_preflight(runtime, callback):
    """Every rank reports local admission failure before entering the model."""
    value, error = None, None
    try:
        value = callback()
    except Exception as caught:
        error = f'{type(caught).__name__}: {caught}'
    peers = gather_objects(runtime, dict(error=error, value=value))
    if any(peer['error'] is not None for peer in peers):
        raise ValueError('native evaluation preflight failed: ' + repr([peer['error'] for peer in peers]))
    if any(peer['value'] != value for peer in peers):
        raise ValueError('expert ranks supplied different evaluation records or settings')
    return value


def root_result(runtime, callback):
    """Publish once, and propagate publication errors to every participating rank."""
    rank, _, _ = collective_info(runtime)
    packet = None
    if rank == 0:
        try:
            packet = dict(result=callback(), error=None)
        except Exception as error:
            packet = dict(result=None, error=f'{type(error).__name__}: {error}')
    packet = gather_objects(runtime, packet)[0]
    if packet['error'] is not None:
        raise RuntimeError('native evaluation publication failed: ' + packet['error'])
    return packet['result']


def _parameter_identity(module):
    return {name: (id(parameter), parameter.data_ptr(), parameter._version, parameter.requires_grad)
            for name, parameter in module.named_parameters()}


@contextmanager
def preserve_runtime(runtime):
    """Keep each rank's RNG, module modes, trainable state and gradients intact."""
    module = runtime.module
    if not isinstance(module, torch.nn.Module):
        raise TypeError('runtime.module must own the complete trainable add-ons')
    modes = [(child, child.training) for child in module.modules()]
    rng = (random.getstate(), np.random.get_state(), torch.get_rng_state(),
           torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else [])
    before = _content_sha256(module.state_dict())
    gradients = _content_sha256({name: parameter.grad for name, parameter in module.named_parameters()})
    identity = _parameter_identity(module)
    backbone = getattr(runtime, 'model', None)
    frozen = None if backbone is None else _parameter_identity(backbone)
    try:
        module.eval()
        with torch.no_grad():
            yield
    finally:
        for child, mode in modes:
            child.training = mode
        random.setstate(rng[0])
        np.random.set_state(rng[1])
        torch.set_rng_state(rng[2])
        if rng[3]:
            torch.cuda.set_rng_state_all(rng[3])
        if (_parameter_identity(module) != identity or _content_sha256(module.state_dict()) != before
                or _content_sha256({name: parameter.grad for name, parameter in module.named_parameters()}) != gradients):
            raise RuntimeError('native evaluation changed trainable parameters or gradients')
        if backbone is not None and (_parameter_identity(backbone) != frozen
                or any(parameter.requires_grad or parameter.grad is not None for parameter in backbone.parameters())
                or any(child.training for child in backbone.modules())):
            raise RuntimeError('native evaluation changed the frozen backbone')


def memory_sha256(state):
    value = dict(owner_name=state.owner_name, owner_id=state.owner_id, source_history=state.source_history)
    for name in ('native', 'unigram'):
        bank = getattr(state.memory, name)
        value[name] = {key: getattr(bank, key) for key in ('scores', 'masks', 'priors')}
        value[name]['rows'] = {key: getattr(bank.rows, key)
            for key in ('owner_ids', 'row_ids', 'delta', 'counts', 'base_rows')}
    value['controllers'] = {key: controller.tensor_state_dict() for key, controller in state.memory.controllers.items()}
    value['expert_index'] = None if state.expert_index is None else state.expert_index.state_dict()
    return _content_sha256(value)


def token_ids(values, *, name, minimum=1, maximum=None):
    if not isinstance(values, (list, tuple)) or len(values) < minimum or (maximum is not None and len(values) > maximum):
        raise ValueError(name + ' has an invalid token length')
    if any(type(value) is not int or not 0 <= value < 2**31 for value in values):
        raise ValueError(name + ' must contain native nonnegative int32 token IDs')
    return tuple(values)


def source_blocks(record):
    blocks = record.get('source_blocks')
    if not isinstance(blocks, (tuple, list)) or not blocks:
        raise ValueError('each evaluation record requires at least one real source block')
    return tuple(token_ids(block, name='source block', maximum=128) for block in blocks)


def bucket_seats(records, seats=4):
    """Stable K buckets; unused seats duplicate this group's rank-zero record."""
    if type(seats) is not int or seats < 1:
        raise ValueError('the seat count must be a positive integer')
    buckets = defaultdict(list)
    for index, record in enumerate(records):
        buckets[len(source_blocks(record))].append(index)
    groups = []
    for length, indices in sorted(buckets.items()):
        for start in range(0, len(indices), seats):
            real = indices[start:start+seats]
            groups.append(dict(source_blocks=length, indices=real + [real[0]] * (seats-len(real)),
                               real_seats=len(real)))
    return groups


def _write_records_with_provenance(runtime, records, *, expert_fallback=False):
    """Rebuild distinct per-lane owners and optional active-row write provenance."""
    records = tuple(records)
    if not records:
        raise ValueError('write_records requires at least one evaluation record')
    backend = runtime.inference_backend(expert_fallback=expert_fallback)
    if backend.inference_only is not True or backend.topology.contract() != runtime.topology.contract():
        raise ValueError('runtime must supply an inference backend with the same topology')
    all_blocks = [source_blocks(record) for record in records]
    steps = {len(blocks) for blocks in all_blocks}
    if len(steps) != 1:
        raise ValueError('batched evaluation source writes require equal source block counts')
    reserved = {record['id'] for record in records}
    states, used = [], set()
    for lane, record in enumerate(records):
        name = record['id']
        if name in used:
            suffix = lane
            name = f"{record['id']}#dup{suffix}"
            while name in reserved or name in used:
                suffix += 1
                name = f"{record['id']}#dup{suffix}"
        used.add(name)
        states.append(backend.create_state(name))
    states = tuple(states)
    provenance = (
        [{'latest': {'native': {}, 'unigram': {}}, 'contributors': {'native': {}, 'unigram': {}}}
         for _ in records]
        if expert_fallback else None
    )
    for step in range(next(iter(steps))):
        inputs = tuple(SourceInput(state.owner_name, state, WriteBlock(blocks[step]))
                       for state, blocks in zip(states, all_blocks))
        encoded = backend.source_batch(inputs)
        prev_alive = (
            [{bank: set(getattr(state.memory, bank).rows.row_ids.tolist()) for bank in ('native', 'unigram')}
             for state in states]
            if provenance is not None else None
        )
        written_rows = None
        if provenance is not None:
            written_rows = []
            for source in encoded:
                mask = source.frame.write_mask
                native_written = set(
                    int(row) for row in source.observation.base.physical_rows[mask].flatten().tolist() if row > 0
                )
                unigram_written = set(int(token) for token in source.block_tokens)
                written_rows.append({'native': native_written, 'unigram': unigram_written})
        states = backend.write_batch(inputs, encoded)
        if len(states) != len(records):
            raise ValueError('source writes must preserve every real evaluation lane')
        if provenance is not None:
            for lane, state in enumerate(states):
                for bank in ('native', 'unigram'):
                    now_alive = set(getattr(state.memory, bank).rows.row_ids.tolist())
                    latest = provenance[lane]['latest'][bank]
                    contributors = provenance[lane]['contributors'][bank]
                    for dead in list(latest):
                        if dead not in now_alive:
                            latest.pop(dead, None)
                            contributors.pop(dead, None)
                    for row_id in written_rows[lane][bank] & now_alive:
                        latest[row_id] = step
                        if row_id in prev_alive[lane][bank] and row_id in contributors:
                            contributors[row_id].add(step)
                        else:
                            contributors[row_id] = {step}
    return backend, states, provenance


def write_records(runtime, records, *, expert_fallback=False):
    """Rebuild distinct per-lane owners across one equal-K batch of records."""
    backend, states, _ = _write_records_with_provenance(runtime, records, expert_fallback=expert_fallback)
    return backend, states


def write_record(runtime, record, *, expert_fallback=False):
    """Rebuild a distinct owner using the unchanged source and write callbacks."""
    backend, states = write_records(runtime, (record,), expert_fallback=expert_fallback)
    return backend, states[0]


def inference_logits(runtime, backend, state, tokens, *, question_kind=None):
    """Read a frozen memory through the actual native no-label model binding."""
    if torch.is_grad_enabled() or not backend.inference_only:
        raise RuntimeError('native logits inference requires no_grad and an inference backend')
    tokens = token_ids(tokens, name='native inference input', maximum=runtime.max_length)
    ids = torch.tensor([tokens], dtype=torch.long, device=backend.device)
    valid = torch.ones_like(ids, dtype=torch.bool)
    frame = NativeForwardFrame(ids, valid, valid, None, torch.zeros_like(valid), torch.zeros_like(valid),
        state.owner_id, question_kind=normalize_question_kind(question_kind, allow_raw=True), inference_only=True)
    backend._validate_expert_index(state)
    codes = backend._expert_codes(frame)
    backend.topology.validate_query_graph(False)
    view = state.memory.reader_view()
    owners = torch.tensor([state.owner_id], device=backend.device, dtype=torch.long)
    native = NativeReadBatch.base_only(owners)
    binding = getattr(backend.query_forward, '__self__', None)
    if binding is None or binding.fusion_scope is not backend.read_scope or not callable(getattr(binding, 'logits_forward', None)):
        raise ValueError('inference requires the backend-bound native logits callback')
    unigram = backend._unigram_read(frame, view)
    with backend.read_scope.bind(frame, view, expert_index=state.expert_index, expert_codes=codes,
                                 native_state_cap=backend.policy.state_caps.native):
        logits, _ = backend.adapter.run_native(lambda: binding.logits_forward(frame, unigram),
            input_ids=ids, valid_mask=valid, owner_ids=native.local_owner_ids,
            mode=native.adapter_mode, state=native.state)
    if (not isinstance(logits, torch.Tensor) or logits.ndim != 3 or logits.shape[:2] != ids.shape
            or not logits.is_floating_point() or logits.device != ids.device or logits.shape[-1] < 1
            or not bool(torch.isfinite(logits).all())):
        raise ValueError('native inference must return finite floating [1,T,V] logits')
    return logits


def inference_logits_batch(runtime, backend, states, token_sequences, *, question_kinds=None):
    """Read B independent frozen memories in one right-padded [B,T,V] native forward."""
    if torch.is_grad_enabled() or not backend.inference_only:
        raise RuntimeError('native logits inference requires no_grad and an inference backend')
    states = tuple(states)
    sequences = [token_ids(seq, name='native inference input', maximum=runtime.max_length) for seq in token_sequences]
    if not states or len(states) != len(sequences):
        raise ValueError('batched inference requires matching nonempty state and token sequences')
    if question_kinds is None:
        kinds = [None] * len(states)
    else:
        kinds = [normalize_question_kind(kind, allow_raw=True) for kind in question_kinds]
        if len(kinds) != len(states):
            raise ValueError('question_kinds must match the batched inference lane count')
    if len(states) == 1:
        return inference_logits(runtime, backend, states[0], sequences[0], question_kind=kinds[0])
    owners = tuple(state.owner_id for state in states)
    if len(set(owners)) != len(owners):
        raise ValueError('batched inference requires distinct trajectory owners per lane')
    lengths = [len(seq) for seq in sequences]
    max_len = max(lengths)
    batch = len(states)
    ids = torch.zeros((batch, max_len), dtype=torch.long, device=backend.device)
    valid = torch.zeros((batch, max_len), dtype=torch.bool, device=backend.device)
    for lane, (seq, length) in enumerate(zip(sequences, lengths)):
        ids[lane, :length] = torch.tensor(seq, dtype=torch.long, device=backend.device)
        valid[lane, :length] = True
    zeros = torch.zeros_like(valid)
    shared_kind = kinds[0] if len(set(kinds)) == 1 else None
    frame = NativeForwardFrame(ids, valid, valid, None, zeros, zeros,
        owners[0], question_kind=shared_kind, inference_only=True, owner_ids=owners)
    for state in states:
        backend._validate_expert_index(state)
    codes = backend._expert_codes(frame)
    backend.topology.validate_query_graph(False)
    merged_view = merge_read_views([(state.owner_id, state.memory.reader_view()) for state in states])
    expert_entries = [(state.owner_id, state.expert_index) for state in states if state.expert_index is not None]
    merged_expert = merge_expert_indices(expert_entries) if expert_entries else None
    owner_tensor = torch.tensor(owners, device=backend.device, dtype=torch.long)
    native = NativeReadBatch.base_only(owner_tensor)
    binding = getattr(backend.query_forward, '__self__', None)
    if binding is None or binding.fusion_scope is not backend.read_scope or not callable(getattr(binding, 'logits_forward', None)):
        raise ValueError('inference requires the backend-bound native logits callback')
    unigram = backend._unigram_read(frame, merged_view)
    with backend.read_scope.bind(frame, merged_view, expert_index=merged_expert, expert_codes=codes,
                                 native_state_cap=backend.policy.state_caps.native):
        logits, _ = backend.adapter.run_native(lambda: binding.logits_forward(frame, unigram),
            input_ids=ids, valid_mask=valid, owner_ids=native.local_owner_ids,
            mode=native.adapter_mode, state=native.state)
    if (not isinstance(logits, torch.Tensor) or logits.ndim != 3 or logits.shape[:2] != ids.shape
            or not logits.is_floating_point() or logits.device != ids.device or logits.shape[-1] < 1
            or not bool(torch.isfinite(logits).all())):
        raise ValueError('native inference must return finite floating [B,T,V] logits')
    return logits


def eos_token_id(runtime):
    value = getattr(runtime, 'eos_token_id', runtime.tokenizer.eos_token_id)
    if type(value) is not int or value < 0:
        raise ValueError('native evaluation requires one explicit chat-template EOS token')
    return value


def greedy_generate(runtime, backend, state, prompt_ids, *, question_kind=None, max_new_tokens=256):
    if type(max_new_tokens) is not int or max_new_tokens != 256:
        raise ValueError('native free generation uses exactly the fixed 256-token ceiling')
    prompt = token_ids(prompt_ids, name='question prompt')
    if len(prompt) + max_new_tokens > runtime.max_length:
        raise ValueError('question prompt plus generation ceiling exceeds native max_length')
    eos = eos_token_id(runtime)
    before = memory_sha256(state)
    generated, first_eos = [], None
    _, size, group = collective_info(runtime)
    for _ in range(max_new_tokens):
        logits = inference_logits(runtime, backend, state, prompt + tuple(generated), question_kind=question_kind)
        following = int(logits[0, -1].argmax())
        generated.append(following)
        if first_eos is None and following == eos:
            first_eos = len(generated)
        complete = torch.tensor(int(first_eos is not None), dtype=torch.int64, device=backend.device)
        if size > 1:
            dist.all_reduce(complete, op=dist.ReduceOp.MIN, group=group)
        if bool(complete):
            break
    if memory_sha256(state) != before:
        raise RuntimeError('native greedy generation changed historical memory')
    reported = generated if first_eos is None else generated[:first_eos-1]
    through_eos = generated if first_eos is None else generated[:first_eos]
    return dict(text=runtime.tokenizer.decode(reported, skip_special_tokens=True), tokens=reported,
        tokens_including_eos=through_eos, completed=first_eos is not None, truncated=first_eos is None,
        finish_reason='length' if first_eos is None else 'eos', first_eos_step=first_eos,
        synchronized_forward_steps=len(generated), prompt_tokens=len(prompt), generated_tokens=len(reported),
        first_generated_token_id=generated[0], memory_readonly=True, provided_action_prefix='', vocabulary_mask=False)


def greedy_generate_batch(runtime, backend, states, prompt_sequences, *, question_kinds=None, max_new_tokens=256):
    if type(max_new_tokens) is not int or max_new_tokens != 256:
        raise ValueError('native free generation uses exactly the fixed 256-token ceiling')
    states = tuple(states)
    prompts = [token_ids(prompt, name='question prompt') for prompt in prompt_sequences]
    if not states or len(states) != len(prompts):
        raise ValueError('batched greedy generation requires matching nonempty states and prompts')
    if question_kinds is None:
        kinds = [None] * len(states)
    else:
        kinds = list(question_kinds)
        if len(kinds) != len(states):
            raise ValueError('question_kinds must match the batched generation lane count')
    if len(states) == 1:
        return [greedy_generate(runtime, backend, states[0], prompts[0],
                                question_kind=kinds[0], max_new_tokens=max_new_tokens)]
    if any(len(prompt) + max_new_tokens > runtime.max_length for prompt in prompts):
        raise ValueError('question prompt plus generation ceiling exceeds native max_length')
    eos = eos_token_id(runtime)
    before = [memory_sha256(state) for state in states]
    generated = [[] for _ in states]
    first_eos = [None] * len(states)
    _, size, group = collective_info(runtime)
    for _ in range(max_new_tokens):
        sequences = [prompt + tuple(tokens) for prompt, tokens in zip(prompts, generated)]
        logits = inference_logits_batch(runtime, backend, states, sequences, question_kinds=kinds)
        for lane, sequence in enumerate(sequences):
            following = int(logits[lane, len(sequence) - 1].argmax())
            generated[lane].append(following)
            if first_eos[lane] is None and following == eos:
                first_eos[lane] = len(generated[lane])
        complete = torch.tensor(int(all(step is not None for step in first_eos)),
                                dtype=torch.int64, device=backend.device)
        if size > 1:
            dist.all_reduce(complete, op=dist.ReduceOp.MIN, group=group)
        if bool(complete):
            break
    if [memory_sha256(state) for state in states] != before:
        raise RuntimeError('native greedy generation changed historical memory')
    results = []
    for prompt, lane_tokens, eos_step in zip(prompts, generated, first_eos):
        reported = lane_tokens if eos_step is None else lane_tokens[:eos_step-1]
        through_eos = lane_tokens if eos_step is None else lane_tokens[:eos_step]
        results.append(dict(text=runtime.tokenizer.decode(reported, skip_special_tokens=True), tokens=reported,
            tokens_including_eos=through_eos, completed=eos_step is not None, truncated=eos_step is None,
            finish_reason='length' if eos_step is None else 'eos', first_eos_step=eos_step,
            synchronized_forward_steps=len(lane_tokens), prompt_tokens=len(prompt), generated_tokens=len(reported),
            first_generated_token_id=lane_tokens[0], memory_readonly=True,
            provided_action_prefix='', vocabulary_mask=False))
    return results


def resolve_expert_receipt(runtime, *, expert_fallback, expert_receipt=None):
    if not expert_fallback:
        if expert_receipt is not None:
            raise ValueError('expert_receipt requires expert_fallback=True')
        return None
    bound = getattr(runtime, 'sidecar_expert_receipt', None)
    if expert_receipt is None:
        expert_receipt = bound
    elif bound is not None and dict(expert_receipt) != dict(bound):
        raise ValueError('supplied expert_receipt differs from the bound sidecar expert spec')
    if expert_receipt is None:
        return None
    required = {
        'source', 'sidecar_calibration_sha256', 'sidecar_manifest_sha256',
        'base_calibration_sha256', 'pool_contract_sha256', 'train_blocks_sha256',
        'expert_pt_sha256', 'provider_identity_sha256', 'threshold_identity_sha256',
        'threshold_origin', 'min_overlap', 'maximum_overlap',
    }
    if not isinstance(expert_receipt, dict) or not required <= expert_receipt.keys():
        raise ValueError('expert_receipt omits required sidecar provenance fields')
    spec = getattr(runtime, 'expert_spec', None)
    if isinstance(spec, dict) and isinstance(spec.get('config'), dict):
        if (spec['config'].get('min_overlap') != expert_receipt['min_overlap']
                or spec['config'].get('calibration_sha256') != expert_receipt['threshold_identity_sha256']):
            raise ValueError('expert_receipt threshold differs from runtime.expert_spec')
    return dict(expert_receipt)


def _qa_preflight(runtime, records, *, split, expert_fallback, max_new_tokens, plan, formal,
                  batch_size=1, expert_receipt=None):
    if (split not in ('val', 'test') or type(expert_fallback) is not bool or type(formal) is not bool
            or type(max_new_tokens) is not int or max_new_tokens != 256
            or type(batch_size) is not int or batch_size < 1):
        raise ValueError('native QA requires an explicit split, boolean expert mode, positive batch_size and 256-token ceiling')
    resolved_expert = resolve_expert_receipt(
        runtime, expert_fallback=expert_fallback, expert_receipt=expert_receipt,
    )
    if not records:
        raise ValueError('native QA records are empty')
    identifiers = set()
    eos = eos_token_id(runtime)
    for record in records:
        identifier = record.get('id')
        if not isinstance(identifier, str) or not identifier or identifier in identifiers or record.get('split') != split:
            raise ValueError('native QA requires distinct occurrence IDs from the requested split')
        identifiers.add(identifier)
        if any(not isinstance(record.get(key), str) or not record[key]
               for key in ('world_id', 'question_id', 'family', 'group_id')):
            raise ValueError('native QA requires complete frozen occurrence and family identities')
        blocks = source_blocks(record)
        prompt = token_ids(record.get('prompt_ids'), name='question prompt')
        target = token_ids(record.get('target_ids'), name='question target', maximum=256)
        reference = record.get('reference', {})
        if (record.get('kind') not in ('memory', 'absent', 'common') or reference.get('kind') != record['kind']
                or not isinstance(reference.get('answer'), str) or not reference['answer'].strip()
                or type(reference.get('needs_recall')) is not bool
                or record.get('stratum') != str(record.get('family')) + '/' + record['kind']
                or target[-1] != eos or type(record.get('eos_token_id')) is not int
                or record['eos_token_id'] != eos):
            raise ValueError('native QA reference, stratum or EOS binding differs')
        if len(prompt)+256 > runtime.max_length or any(len(block) > runtime.max_length for block in blocks):
            raise ValueError('native QA exceeds the configured context ceiling')
    strata = {record['stratum'] for record in records}
    if formal:
        if len(records) != {'val': 320, 'test': 3095}[split] or strata != set(VALIDATION_STRATA):
            raise ValueError('formal native QA differs from the registered count or complete strata')
        counts = Counter('unknown' if record['kind'] == 'absent' else record['kind'] for record in records)
        if split == 'val' and counts != VALIDATION_COUNTS:
            raise ValueError('formal native QA differs from the registered question-group counts')
    if plan is not None:
        if len(plan['items']) != len(records) or {item['id'] for item in plan['items']} != identifiers:
            raise ValueError('native QA records differ from the complete registered plan')
        indexed = {record['id']: record for record in records}
        if any(any(key not in indexed[item['id']] or indexed[item['id']][key] != value
                   for key, value in item.items()) for item in plan['items']):
            raise ValueError('native QA occurrence metadata differs from its registered plan')
        if len(plan['strata']) != len(strata) or set(plan['strata']) != strata:
            raise ValueError('native QA strata differ from the complete registered plan')
    return dict(records_sha256=canonical_sha256(records), split=split, expert_fallback=expert_fallback,
        max_new_tokens=max_new_tokens, max_length=runtime.max_length, eos_token_id=eos, formal=formal,
        batch_size=batch_size, plan_sha256=None if plan is None else canonical_sha256(plan),
        expert_calibration=resolved_expert)


def _ordered_rows(runtime, local, records):
    rows = [row for group in gather_objects(runtime, local) for row in group]
    identifiers = [row['id'] for row in rows]
    expected = [record['id'] for record in records]
    if len(identifiers) != len(expected) or len(set(identifiers)) != len(expected) or set(identifiers) != set(expected):
        raise RuntimeError('native evaluation omitted, duplicated or added an occurrence')
    indexed = {row['id']: row for row in rows}
    return [indexed[identifier] for identifier in expected]


def _resolve_supported_write_blocks(runtime, record):
    kind = record.get('kind')
    if kind in ('absent', 'common'):
        return True, frozenset()
    if kind != 'memory':
        return False, frozenset()
    blocks = [list(block) for block in source_blocks(record)]
    explicit = record.get('support_write_block_indices')
    if isinstance(explicit, (list, tuple)):
        if explicit and all(type(idx) is int and 0 <= idx < len(blocks) for idx in explicit):
            return True, frozenset(explicit)
        return False, frozenset()
    recall = record.get('reference', {}).get('recall')
    encode_fn = getattr(getattr(runtime, 'tokenizer', None), 'encode', None)
    if not isinstance(recall, list) or not recall or not callable(encode_fn):
        return False, frozenset()
    from ...common import text
    matched = set()
    for line in recall:
        if not isinstance(line, str) or not line.strip():
            return False, frozenset()
        chunks = text.tokenize_source_blocks(runtime.tokenizer, [line], max_block_tokens=128)
        if not chunks:
            return False, frozenset()
        hits = [
            start for start in range(len(blocks) - len(chunks) + 1)
            if blocks[start:start + len(chunks)] == chunks
        ]
        if len(hits) != 1:
            return False, frozenset()
        matched.update(range(hits[0], hits[0] + len(chunks)))
    return True, frozenset(matched)


def _summarize_question_expert_reads(events, lane_provenance, *, label_known, supported_blocks, trajectory_tokens):
    by_bank = {bank: {'query_reads': 0, 'exact': 0, 'borrowed': 0, 'miss': 0} for bank in ('native', 'unigram')}
    code_supported = code_unsupported = value_supported = value_unsupported = indeterminate = 0
    for event in events:
        if not 0 <= event.token_position < trajectory_tokens:
            continue
        bucket = by_bank[event.bank]
        bucket['query_reads'] += 1
        bucket[event.outcome] += 1
        if event.outcome == 'borrowed':
            row_id = event.selected_row
            latest_block = lane_provenance['latest'][event.bank].get(row_id)
            contributor_blocks = lane_provenance['contributors'][event.bank].get(row_id)
            if not label_known or latest_block is None or contributor_blocks is None:
                indeterminate += 1
            else:
                if latest_block in supported_blocks:
                    code_supported += 1
                else:
                    code_unsupported += 1
                if contributor_blocks & supported_blocks:
                    value_supported += 1
                else:
                    value_unsupported += 1
    query_reads = sum(item['query_reads'] for item in by_bank.values())
    exact = sum(item['exact'] for item in by_bank.values())
    borrowed = sum(item['borrowed'] for item in by_bank.values())
    rejected = sum(item['miss'] for item in by_bank.values())
    exact_misses = borrowed + rejected
    determinate = code_supported + code_unsupported
    return {
        'trajectory_tokens': trajectory_tokens,
        'query_reads': query_reads,
        'exact_hits': exact,
        'exact_misses': exact_misses,
        'borrowed': borrowed,
        'rejected_misses': rejected,
        'borrow_rate_given_miss': borrowed / exact_misses if exact_misses else None,
        'support_label_known': label_known,
        'supported_write_blocks': sorted(supported_blocks) if label_known else None,
        'determinate_borrows': determinate,
        'indeterminate_borrows': indeterminate,
        'code_source_supported_borrows': code_supported,
        'code_source_unsupported_borrows': code_unsupported,
        'value_contributor_supported_borrows': value_supported,
        'value_contributor_unsupported_borrows': value_unsupported,
        'by_bank': by_bank,
    }


def _aggregate_expert_reads(rows):
    by_bank = {bank: {'query_reads': 0, 'exact': 0, 'borrowed': 0, 'miss': 0} for bank in ('native', 'unigram')}
    for row in rows:
        info = row['expert_reads']
        for bank in ('native', 'unigram'):
            for field in ('query_reads', 'exact', 'borrowed', 'miss'):
                by_bank[bank][field] += info['by_bank'][bank][field]
    query_reads = sum(row['expert_reads']['query_reads'] for row in rows)
    exact_hits = sum(row['expert_reads']['exact_hits'] for row in rows)
    exact_misses = sum(row['expert_reads']['exact_misses'] for row in rows)
    borrowed = sum(row['expert_reads']['borrowed'] for row in rows)
    rejected = sum(row['expert_reads']['rejected_misses'] for row in rows)

    def support_block(subset):
        determinate = sum(r['expert_reads']['determinate_borrows'] for r in subset)
        indeterminate = sum(r['expert_reads']['indeterminate_borrows'] for r in subset)
        code_sup = sum(r['expert_reads']['code_source_supported_borrows'] for r in subset)
        code_unsup = sum(r['expert_reads']['code_source_unsupported_borrows'] for r in subset)
        val_sup = sum(r['expert_reads']['value_contributor_supported_borrows'] for r in subset)
        val_unsup = sum(r['expert_reads']['value_contributor_unsupported_borrows'] for r in subset)
        sub_borrows = sum(r['expert_reads']['borrowed'] for r in subset)
        return {
            'questions': len(subset),
            'label_known_questions': sum(bool(r['expert_reads']['support_label_known']) for r in subset),
            'borrowed': sub_borrows,
            'determinate_borrows': determinate,
            'indeterminate_borrows': indeterminate,
            'label_coverage': determinate / sub_borrows if sub_borrows else None,
            'code_source_supported': code_sup,
            'code_source_unsupported': code_unsup,
            'code_source_unsupported_rate': code_unsup / determinate if determinate else None,
            'value_contributor_supported': val_sup,
            'value_contributor_unsupported': val_unsup,
            'value_contributor_unsupported_rate': val_unsup / determinate if determinate else None,
        }

    return {
        'deduplication': 'first causal read per trajectory token before first EOS; duplicate tail seats excluded',
        'query_reads': query_reads,
        'exact_hits': exact_hits,
        'exact_misses': exact_misses,
        'borrowed': borrowed,
        'rejected_misses': rejected,
        'borrow_rate_given_miss': borrowed / exact_misses if exact_misses else None,
        'by_bank': by_bank,
        'all_questions_support_proxy': support_block(rows),
        'memory_questions_support_proxy': support_block([row for row in rows if row['kind'] == 'memory']),
    }


def evaluate_records(runtime, records, *, split='val', expert_fallback=False, max_new_tokens=256,
                     plan=None, formal=False, batch_size=1, expert_receipt=None):
    """Evaluate an explicitly registered record list; also supports small CPU fixtures."""
    records = list(records)
    admission = collective_preflight(runtime, lambda: _qa_preflight(runtime, records, split=split,
        expert_fallback=expert_fallback, max_new_tokens=max_new_tokens, plan=plan, formal=formal,
        batch_size=batch_size, expert_receipt=expert_receipt))
    rank, size, _ = collective_info(runtime)
    total_seats = size * batch_size
    seats, local = bucket_seats(records, total_seats), []
    with preserve_runtime(runtime):
        for group in seats:
            seat_positions = [rank * batch_size + lane for lane in range(batch_size)]
            lane_records = [records[group['indices'][pos]] for pos in seat_positions]
            backend, states, provenance = _write_records_with_provenance(
                runtime, lane_records, expert_fallback=expert_fallback,
            )
            observe_fn = getattr(getattr(backend, 'read_scope', None), 'observe_expert_reads', None)
            lane_events = None
            if expert_fallback and callable(observe_fn):
                owner_to_lane = {state.owner_id: lane for lane, state in enumerate(states)}
                seen_positions = [set() for _ in states]
                lane_events = [[] for _ in states]

                def record_event(event):
                    if event.phase != 'query':
                        return
                    lane = owner_to_lane.get(event.owner_id)
                    if lane is None:
                        return
                    key = (event.token_position, event.bank, event.native_head)
                    if key in seen_positions[lane]:
                        return
                    seen_positions[lane].add(key)
                    lane_events[lane].append(event)

                with observe_fn(record_event):
                    generations = greedy_generate_batch(
                        runtime, backend, states,
                        [record['prompt_ids'] for record in lane_records],
                        question_kinds=[record['kind'] for record in lane_records],
                        max_new_tokens=max_new_tokens,
                    )
            else:
                generations = greedy_generate_batch(runtime, backend, states,
                    [record['prompt_ids'] for record in lane_records],
                    question_kinds=[record['kind'] for record in lane_records],
                    max_new_tokens=max_new_tokens)
            for lane, (pos, record, generation) in enumerate(zip(seat_positions, lane_records, generations)):
                if pos < group['real_seats']:
                    row = {key: record[key] for key in ('id', 'world_id', 'question_id', 'family', 'kind', 'stratum', 'group_id', 'split')}
                    if plan is not None:
                        row.update(next(item for item in plan['items'] if item['id'] == record['id']))
                    row.update(readout_arm='R', reference=record['reference'], generation=generation)
                    scores = score_row(row, arm='R')
                    row['score'] = {key: scores[key] for key in ('strict_answer_correct', 'lenient_answer_correct', 'normalized_em')}
                    if lane_events is not None:
                        known, sup_blocks = _resolve_supported_write_blocks(runtime, record)
                        traj_tokens = generation['prompt_tokens'] + generation['generated_tokens']
                        row['expert_reads'] = _summarize_question_expert_reads(
                            lane_events[lane], provenance[lane],
                            label_known=known, supported_blocks=sup_blocks,
                            trajectory_tokens=traj_tokens,
                        )
                    local.append(row)
    rows = _ordered_rows(runtime, local, records)
    strata = VALIDATION_STRATA if formal else sorted({record['stratum'] for record in records})
    summary = summarize_outputs(rows, arm='R', plan=plan, full_plan=True, expected_strata=strata,
        expected_counts=VALIDATION_COUNTS if formal and split == 'val' else None)
    summary.update(schema='qwen38_native_free_generation', status='complete', split=split,
        primary_metric='normalized_em_macro', primary_macro_accuracy=summary['normalized_em_macro'],
        selects_checkpoint=False, selection_candidate=False, expert_fallback=expert_fallback,
        parameters_unchanged=True, gradients_unchanged=True, rng_preserved=True, memory_readonly=True,
        optimizer_steps=0, records_sha256=admission['records_sha256'],
        duplicate_seats_discarded=sum(total_seats-group['real_seats'] for group in seats),
        synchronized_groups=len(seats), expert_parallel_size=size,
        **({'eval_batch_size': batch_size} if batch_size != 1 else {}),
        **({'expert_calibration': dict(admission['expert_calibration'])} if admission['expert_calibration'] is not None else {}),
        **({'expert_reads': _aggregate_expert_reads(rows)} if rows and all('expert_reads' in row for row in rows) else {}))
    return rows, summary


def publish_results(runtime, out, *, rows, summary, protocol, rows_name):
    def publish():
        directory = Path(out)
        directory.mkdir(parents=True, exist_ok=False)
        path = directory / rows_name
        with path.open('x', encoding='utf8', newline='\n') as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
        completed = {**summary, 'outputs_file': rows_name, 'outputs_sha256': file_sha256(path)}
        for name, value in (('protocol.json', protocol), ('summary.json', completed)):
            with (directory/name).open('x', encoding='utf8', newline='\n') as stream:
                json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
                stream.write('\n')
        return completed
    return root_result(runtime, publish)


def evaluate(runtime, records, out, *, split='val', expert_fallback=False, max_new_tokens=256, plan=None,
             checkpoint_receipt=None, batch_size=1, expert_receipt=None):
    """Formal VAL320/TEST3095 entry point, shared by CLI and training monitors."""
    records = list(records)
    def formal_admission():
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError('formal native QA requires a positive integer batch_size')
        if split not in ('val', 'test') or len(records) != {'val': 320, 'test': 3095}[split]:
            raise ValueError('formal native QA requires all VAL320 or TEST3095 occurrences')
        if collective_info(runtime)[1] != 4:
            raise ValueError('formal native QA requires the four-rank expert stack')
        if checkpoint_receipt is not None:
            if not isinstance(checkpoint_receipt, dict):
                raise ValueError('standalone evaluation requires a validated checkpoint receipt')
            cursor, endpoint = (checkpoint_receipt.get(key) for key in ('completed_updates', 'planned_endpoint_updates'))
            is_endpoint = checkpoint_receipt.get('is_planned_endpoint')
            if (type(cursor) is not int or type(endpoint) is not int or not 0 <= cursor <= endpoint or endpoint < 1
                    or type(is_endpoint) is not bool or is_endpoint != (cursor == endpoint)
                    or (not is_endpoint and split != 'val')
                    or checkpoint_receipt.get('selects_checkpoint') is not False
                    or checkpoint_receipt.get('evaluation_split') != split
                    or checkpoint_receipt.get('checkpoint_policy') != 'fixed_endpoint'):
                raise ValueError('standalone checkpoint receipt differs from the requested evaluation boundary')
        return dict(count=len(records), split=split, checkpoint=checkpoint_receipt, batch_size=batch_size)
    collective_preflight(runtime, formal_admission)
    rows, summary = evaluate_records(runtime, records, split=split, expert_fallback=expert_fallback,
        max_new_tokens=max_new_tokens, plan=plan, formal=True, batch_size=batch_size,
        expert_receipt=expert_receipt)
    protocol = dict(schema='qwen38_native_evaluation_protocol', records_sha256=canonical_sha256(records),
        expected_ids=[record['id'] for record in records], expert_parallel_size=4,
        seats=bucket_seats(records, 4 * batch_size), decoding='greedy full-vocabulary argmax; no KV cache',
        max_new_tokens=256, max_length=runtime.max_length, eos_token_id=eos_token_id(runtime),
        eos_policy='continue each real autoregressive lane until all first EOS or 256 steps; report first EOS only',
        token_reporting='tokens excludes first EOS; tokens_including_eos includes first EOS',
        duplicate_policy='copy group rank zero into empty seats, execute and discard',
        scoring=policy_contract(), expert_fallback=expert_fallback, checkpoint_policy='fixed_endpoint',
        **({'eval_batch_size': batch_size} if batch_size != 1 else {}),
        **({'expert_calibration': dict(summary['expert_calibration'])} if 'expert_calibration' in summary else {}))
    if checkpoint_receipt is not None:
        metadata = {key: checkpoint_receipt[key] for key in
                    ('completed_updates', 'planned_endpoint_updates', 'is_planned_endpoint')}
        metadata.update(selects_checkpoint=False, checkpoint=dict(checkpoint_receipt))
        summary.update(metadata)
        protocol.update(metadata)
    return publish_results(runtime, out, rows=rows, summary=summary, protocol=protocol, rows_name='generations.jsonl')


def raw_validation_records(runtime, records):
    """Read every natural article once with the unchanged causal raw plan."""
    records = list(records)
    def admission():
        identifiers = [record.get('id') for record in records]
        if not records or len(set(identifiers)) != len(records) or any(not isinstance(value, str) or not value for value in identifiers):
            raise ValueError('raw validation requires distinct frozen article IDs')
        for record in records:
            if record.get('split') != 'val':
                raise ValueError('raw validation must contain only held-out natural articles')
            token_ids(record.get('token_ids'), name='native raw article', minimum=2048, maximum=2048)
        if runtime.max_length < 640:
            raise ValueError('native raw queries require at least 640 positions')
        return dict(records_sha256=canonical_sha256(records), max_length=runtime.max_length)
    admitted = collective_preflight(runtime, admission)
    rank, size, _ = collective_info(runtime)
    local = []
    with preserve_runtime(runtime):
        for start in range(0, len(records), size):
            count = min(size, len(records)-start)
            record = records[start+rank if rank < count else start]
            backend = runtime.inference_backend(expert_fallback=False)
            plan = UpdatePlan('raw', (make_raw_trajectory(record['id'], record['token_ids'], prefix_tokens=128),))
            runtime.topology.validate_plan(plan, DirectBackward(), backend=backend)
            result = execute_update(plan, backend)
            if result.target_count != 1536 or result.write_blocks != 12 or result.query_blocks != 3:
                raise RuntimeError('native raw validation differs from the frozen 512/1536 token protocol')
            if rank < count:
                local.append(dict(id=record['id'], group_id=record.get('group_id'), split='val',
                    target_tokens=result.target_count, raw_loss_sum=float(result.loss_sum),
                    write_blocks=result.write_blocks, query_blocks=result.query_blocks,
                    full_ce_nats_per_token=float(result.normalized_loss)))
    rows = _ordered_rows(runtime, local, records)
    count = sum(row['target_tokens'] for row in rows)
    loss = sum(row['raw_loss_sum'] for row in rows)
    return rows, dict(schema='qwen38_native_raw_validation', status='complete', split='val', episodes=len(rows),
        target_tokens=count, raw_loss_sum=loss, full_token_loss_sum=loss, full_ce_nats_per_token=loss/count,
        records_sha256=admitted['records_sha256'], selects_checkpoint=False, selection_candidate=False,
        optimizer_steps=0, parameters_unchanged=True, gradients_unchanged=True, rng_preserved=True,
        expert_parallel_size=size, source_write_blocks=sum(row['write_blocks'] for row in rows),
        query_blocks=sum(row['query_blocks'] for row in rows))


def raw_validation(runtime, records, out):
    records = list(records)
    def admission():
        if len(records) != 24 or collective_info(runtime)[1] != 4:
            raise ValueError('formal raw validation requires 24 native articles on four ranks')
        return dict(articles=24)
    collective_preflight(runtime, admission)
    rows, summary = raw_validation_records(runtime, records)
    return publish_results(runtime, out, rows=rows, summary=summary, rows_name='episodes.jsonl',
        protocol=dict(records_sha256=canonical_sha256(records), article_tokens=2048, warmup_tokens=512,
            supervised_tokens=1536, write_block_tokens=128, query_block_tokens=512, query_prefix_tokens=128,
            source_write_blocks=12, query_blocks=3, checkpoint_policy='fixed_endpoint', selects_checkpoint=False))
