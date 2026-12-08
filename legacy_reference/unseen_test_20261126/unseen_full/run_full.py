"""Append-only full-context controls on the frozen 3,095-question TEST sample."""
from pathlib import Path
import gc
import hashlib
import json
import sys
import time

ROOT = Path(__file__).resolve().parent
BASE = Path('/data/codex-8b-unseen-six-20261126')
sys.path.insert(0, str(BASE))
from common import DATA, SAMPLE, POLICY, V8, V103, read, digest, file_sha, sample, publish
from memory_qa_scoring import score_row, policy_sha256
import torch
import transformers
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, GenerationConfig

# This is the byte-for-byte copy of the user's specified context_v2 VAL worker.
# Import its actual function, rather than maintaining another prompt implementation.
sys.path.insert(0, str(ROOT))
from prompt_source import public_prompt

LABELS = ('strict_answer_correct', 'lenient_answer_correct', 'normalized_em')


def record_once(path, value):
    if path.exists():
        assert read(path) == value, path
    else:
        publish(path, value)


def run(arm):
    assert arm in ('R', 'X') and policy_sha256() == POLICY
    started = time.monotonic()
    group = 'full_' + arm
    folder = ROOT / 'groups' / group
    items = sample()
    source_receipt = read(ROOT / 'source_receipt.json')
    assert file_sha(ROOT / 'prompt_source.py') == source_receipt['prompt_source_sha256']
    assert file_sha(Path(sys.modules['memory_qa_scoring'].__file__)) == source_receipt['scorer_file_sha256']
    verified = read(BASE / 'inputs_verified.json')
    assert verified['sample'] == SAMPLE and verified['policy'] == POLICY
    path = read(V8 / f'config_{arm}.json')['model']
    assert path == read(V103 / f'config_formal_{arm}.json')['model_path']
    model_manifest = read(ROOT / 'model_verified.json')
    assert model_manifest['model'] == path
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True, padding_side='left')
    config = AutoConfig.from_pretrained(path, local_files_only=True)
    code_sha = file_sha(Path(__file__))
    index = read(BASE / 'index.json')

    def target(item):
        return folder / 'rows' / f"{item['ordinal']:06}.json"

    prepared, lengths, committed = [], [], 0
    old_wid = None
    with (DATA / 'test_worlds.jsonl').open('rb') as stream:
        for item in items:
            wid = item['world_id']
            if wid != old_wid:
                entry = index[wid]
                stream.seek(entry['offset'])
                world = json.loads(stream.read(entry['length']))
                assert world['id'] == wid and world['split'] == 'test' and digest(world) == entry['sha256']
                questions = {q['id']: q for q in world['questions']}
                context = '\n'.join(world['blocks'])
                context_sha = hashlib.sha256(context.encode()).hexdigest()
                old_wid = wid
            q = questions[item['question_id']]
            assert q['kind'] == item['kind']
            prompt = public_prompt(tok, q['question'], arm, context, 'clean')
            # The two formal families share this rendered control prompt.
            assert prompt == public_prompt(tok, q['question'], arm, context, 'bucket')
            ids = tok.encode(prompt, add_special_tokens=False, truncation=False)
            assert len(ids) + 256 <= config.max_position_embeddings, (item['ordinal'], len(ids), config.max_position_embeddings)
            lengths.append(len(ids))
            metadata = dict(prompt_tokens=len(ids), prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
                            context_sha256=context_sha, context_blocks=len(world['blocks']))
            if target(item).exists():
                row = read(target(item))
                assert all(row[k] == v for k, v in item.items())
                assert all(row[k] == v for k, v in metadata.items())
                assert (row['group'], row['sample_sha256'], row['scorer_sha256'], row['checkpoint_sha256']) == (group, SAMPLE, POLICY, None)
                assert row['reference'] == {k: q[k] for k in ('answer', 'kind', 'needs_recall')}
                assert row['id'] == wid+'::'+item['question_id'] and row['readout_arm'] == arm
                assert type(row['generation']['completed']) is bool and isinstance(row['generation']['text'], str)
                assert 0 <= row['n_generated'] <= 256 and (row['generation']['completed'] or row['n_generated'] == 256)
                score = score_row(row, arm=arm)
                assert row['score'] == {k: score[k] for k in LABELS}
                committed += 1
            else:
                reference = {k: q[k] for k in ('answer', 'kind', 'needs_recall')}
                prepared.append((ids, item, reference, metadata))
    lengths.sort()
    length_stats = dict(min=min(lengths), median=lengths[len(lengths)//2], max=max(lengths),
                        p95=lengths[int(len(lengths)*0.95)], total=sum(lengths))
    protocol = dict(group=group, sample_sha256=SAMPLE, policy_sha256=POLICY, backend_sha256=code_sha,
        checkpoint_sha256=None, prompt_source=source_receipt, frozen_model=model_manifest,
        backend=dict(model=path, arm=arm, dtype='bfloat16', attn_implementation='sdpa', generation_mode='greedy_search',
                     max_new_tokens=256, do_sample=False, num_beams=1, truncate=False, padding_side='left',
                     context='"\\n".join(world["blocks"])', prompt_function='prompt_source.public_prompt',
                     verification='effective HF generation config asserted on every generate call',
                     batching='ascending input length; at most 12; padded input token budget 7500; halve on CUDA OOM',
                     max_position_embeddings=config.max_position_embeddings),
        prompt_tokens=length_stats, questions=len(items), source_groups=437,
        versions=dict(torch=torch.__version__, transformers=transformers.__version__))
    record_once(folder / 'protocol.json', protocol)
    print(json.dumps(dict(event='prepared', group=group, pending=len(prepared), prompt_tokens=length_stats)), flush=True)
    if not prepared:
        assert {p.name for p in (folder/'rows').glob('*.json')} == {target(i).name for i in items}
        if not (folder / 'complete.json').exists():
            publish(folder / 'complete.json', dict(group=group, n=len(items), sample_sha256=SAMPLE, policy=POLICY,
                backend_sha256=code_sha, resumed_rows=committed, prompt_tokens=length_stats,
                recovered_after_all_rows_committed=True))
        print('already complete', group, flush=True)
        return

    model = AutoModelForCausalLM.from_pretrained(path, device_map={'': 'cuda:0'}, torch_dtype=torch.bfloat16,
        attn_implementation='sdpa', local_files_only=True).eval().requires_grad_(False)
    assert model.config._attn_implementation == 'sdpa'
    assert all(p.dtype == torch.bfloat16 and not p.requires_grad for p in model.parameters())
    eos = tok.eos_token_id
    assert eos == tok.convert_tokens_to_ids('<|im_end|>')
    cfg = GenerationConfig(max_new_tokens=256, do_sample=False, num_beams=1, eos_token_id=eos,
                           pad_token_id=tok.pad_token_id, use_cache=True)
    native = model._prepare_generation_config
    checked_calls = 0

    def checked(*args, **kwargs):
        nonlocal checked_calls
        effective, kw = native(*args, **kwargs)
        assert effective.get_generation_mode().value == 'greedy_search' and effective.max_new_tokens == 256
        assert effective.do_sample is False and effective.num_beams == 1
        assert effective.eos_token_id == eos and effective.use_cache is True
        checked_calls += 1
        return effective, kw

    model._prepare_generation_config = checked
    torch.cuda.reset_peak_memory_stats()

    @torch.inference_mode()
    def generate(batch):
        ids = [task[0] for task in batch]
        inputs = tok.pad({'input_ids': ids}, padding=True, return_tensors='pt').to('cuda:0')
        output = model.generate(**inputs, generation_config=cfg, use_model_defaults=False,
                                do_sample=False, num_beams=1)
        return output[:, inputs.input_ids.shape[1]:].tolist()

    def commit(task, tokens, elapsed):
        ids, item, reference, metadata = task
        completed = eos in tokens
        tokens = tokens[:tokens.index(eos)] if completed else tokens
        assert completed or len(tokens) == 256
        row = dict(**item, id=item['world_id']+'::'+item['question_id'], stratum=item['family']+'/'+item['kind'],
                   group=group, readout_arm=arm, sample_sha256=SAMPLE, checkpoint_sha256=None, scorer_sha256=POLICY,
                   reference=reference, generation=dict(text=tok.decode(tokens, skip_special_tokens=True), completed=completed),
                   n_generated=len(tokens), elapsed_seconds=elapsed, **metadata)
        score = score_row(row, arm=arm)
        row['score'] = {k: score[k] for k in LABELS}
        publish(target(item), row)

    prepared.sort(key=lambda task: len(task[0]))
    cursor, oom_retries, max_batch, token_budget = 0, 0, 12, 7500
    while cursor < len(prepared):
        size = 1
        while cursor+size < len(prepared) and size < max_batch and len(prepared[cursor+size][0])*(size+1) <= token_budget:
            size += 1
        while True:
            failed = False
            begin = time.monotonic()
            try:
                outputs = generate(prepared[cursor:cursor+size])
            except torch.OutOfMemoryError:
                if size == 1:
                    raise
                failed = True
            if not failed:
                break
            # Outside the exception block so traceback-held GPU tensors are released.
            gc.collect()
            torch.cuda.empty_cache()
            oom_retries += 1
            old_size, size = size, max(1, size//2)
            max_batch = min(max_batch, size)
            token_budget = min(token_budget, size*len(prepared[cursor+size-1][0]))
            print(json.dumps(dict(event='oom_reduce_batch', group=group, old=old_size, new=size, ordinal=prepared[cursor][1]['ordinal'])), flush=True)
        elapsed = time.monotonic()-begin
        for task, tokens in zip(prepared[cursor:cursor+size], outputs, strict=True):
            commit(task, tokens, elapsed/size)
        cursor += size
        print(json.dumps(dict(event='progress', group=group, done=committed+cursor, total=len(items), batch=size,
            prompt_tokens=len(prepared[cursor-1][0]), seconds=round(time.monotonic()-started, 2),
            peak_allocated_gib=round(torch.cuda.max_memory_allocated()/2**30, 3))), flush=True)

    assert {p.name for p in (folder/'rows').glob('*.json')} == {target(i).name for i in items}
    publish(folder / 'complete.json', dict(group=group, n=len(items), sample_sha256=SAMPLE, policy=POLICY,
        backend_sha256=code_sha, elapsed_seconds=time.monotonic()-started, resumed_rows=committed,
        checked_generate_calls=checked_calls, oom_batch_retries=oom_retries, prompt_tokens=length_stats,
        peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30, peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30))
    print(json.dumps(dict(event='complete', group=group, n=len(items))), flush=True)


if __name__ == '__main__':
    run(sys.argv[1])
