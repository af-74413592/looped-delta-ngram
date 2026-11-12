"""CPU contracts for full-format curriculum CE and isolated native memory."""
import copy
import json
from pathlib import Path
import random
import sys
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
import train_v5_curriculum as training
from looped_delta_ngram.memory.state import MemoryConfig
from looped_delta_ngram.memory.writers import RowWriter
from looped_delta_ngram.memory.v4 import V4Memory


class Tokenizer:
    def __call__(self, text, **kwargs):
        return {'input_ids': list(map(ord, text)),
                'offset_mapping': [(i, i+1) for i in range(len(text))]}

    def encode(self, text, **kwargs):
        return list(map(ord, text))

    def convert_ids_to_tokens(self, token):
        return chr(token)

    def get_vocab(self):
        return {chr(i): i for i in range(256)}

    def apply_chat_template(self, messages, **kwargs):
        return 'USER:'+messages[0]['content']+'\nASSISTANT:'

    def decode(self, ids, **kwargs):
        return ''.join(map(chr, ids))

    eos_token_id = 0


class TinyPilot:
    def __init__(self):
        self.device = torch.device('cpu')
        self.tokenizer, self.eos = Tokenizer(), 0
        config = MemoryConfig(hidden_size=4, row_dim=4, writer_width=6, head_dim=2)
        self.mem = SimpleNamespace(W1=RowWriter(config))
        self.calls = []

    def ids(self, text):
        return self.tokenizer.encode(text)

    def embeddings(self, ids):
        values = torch.tensor(ids, dtype=torch.float32)/256
        return values[:, None].expand(-1, 4).clone()

    def run_base(self, embeddings, cache=None, residual=None):
        self.calls.append({'embeddings': embeddings.detach().clone(),
                           'residual': None if residual is None else residual.detach().clone()})
        values = embeddings if residual is None else embeddings+residual
        # Small causal surrogate: early prompt memory influences every later
        # prediction, including the first action marker. Cache stores a sum.
        previous = values.new_zeros(4) if cache is None else cache
        hidden = values.cumsum(0)+previous
        # Match the real backbone's BF16 hidden output so the reused v4 source
        # cache and a fresh post-resume source encode have identical bytes.
        return (hidden/32).to(torch.bfloat16).float(), hidden[-1]

    def logit(self, hidden):
        weights = torch.linspace(-1, 1, 256)[None, :].expand(4, -1)
        return hidden @ weights


def make_runner(seed=17):
    torch.manual_seed(seed)
    pilot = TinyPilot()
    memory = V4Memory.from_m1(pilot.mem.W1, pilot.tokenizer, c_max=2., epsilon=.02,
                              idf_enabled=False)
    return training.CurriculumRunner(pilot, memory, cache_sources=8, pooling='block')


def question(qid='q', kind='memory', needs_recall=True):
    return {'id': qid, 'question': 'What color is the key?', 'answer': 'red',
            'recall': ['The key is red.'], 'needs_recall': needs_recall, 'kind': kind}


def world(index=0, difficulty=0, split='train', blocks=None, questions=None):
    return {'schema': training.WORLD_SCHEMA, 'id': f'w{index}', 'group_id': f'g{index}',
        'split': split, 'family': 'tiny', 'difficulty': difficulty, 'variant': 'base',
        'blocks': ['The key is red.'] if blocks is None else blocks,
        'questions': [question()] if questions is None else questions, 'metadata': {}}


def worlds():
    return [world(i, difficulty=i, questions=[question('m'), question('c', 'common', False),
             question('a', 'absent', False)]) for i in range(8)]


def curriculum():
    return {'schema': training.CURRICULUM_SCHEMA, 'questions_per_update': 3,
        'stages': [{'name': f'level_{i}', 'max_difficulty': i, 'updates': 20,
                    'warmup': i < 7, 'replay_fraction': .4,
                    'kind_weights': {'memory': 1.} if i < 7 else
                                    {'memory': .6, 'common': .2, 'absent': .2}}
                   for i in range(8)]}


def write_dataset(path, records):
    path.write_text(''.join(json.dumps(w)+'\n' for w in records), encoding='utf-8')


def test_dataset_group_split_isolation_and_all_required_labels(tmp_path):
    path = tmp_path/'worlds.jsonl'
    write_dataset(path, worlds())
    loaded, manifest = training.load_worlds(path)
    assert loaded == worlds() and manifest['group_split_isolation']
    heldout = world(99, split='val')
    heldout['group_id'] = 'g0'
    write_dataset(path, worlds()+[heldout])
    with pytest.raises(ValueError, match='crosses'):
        training.load_worlds(path)
    invalid = world()
    invalid['questions'][0]['needs_recall'] = 1
    write_dataset(path, [invalid])
    with pytest.raises(ValueError, match='needs_recall'):
        training.load_worlds(path)


@pytest.mark.parametrize('separator', ['\u2028', '\u2029', '\u0085'])
def test_jsonl_loader_preserves_unicode_separators_in_source_text(tmp_path, separator):
    records = [world(0), world(1)]
    records[0]['blocks'][0] = 'The key is'+separator+'red.'
    records[0]['questions'][0]['recall'] = records[0]['blocks'].copy()
    path = tmp_path/'worlds.jsonl'
    path.write_text('\n'+''.join(json.dumps(record, ensure_ascii=False)+'\n'
                                for record in records), encoding='utf-8')
    assert len(path.read_text(encoding='utf-8').splitlines()) > 3
    loaded, manifest = training.load_worlds(path)
    assert loaded == records
    assert manifest['worlds'] == 2
    assert list(training.read_jsonl(path)) == records


def test_same_question_stream_both_arms_and_progressive_replay():
    data = worlds()+[world(99, difficulty=6, split='test')]
    schedule = training.make_schedule(data, curriculum(), 17)
    assert schedule == training.make_schedule(list(reversed(data)), curriculum(), 17)
    assert training.canonical(schedule) == training.canonical(copy.deepcopy(schedule))
    lookup = {w['id']: w for w in data}
    seen_final = set()
    replay = 0
    for entry in schedule['entries']:
        for item in entry['questions']:
            selected = lookup[item['world_id']]
            assert selected['split'] == 'train' and selected['difficulty'] <= entry['stage_index']
            replay += selected['difficulty'] < entry['stage_index']
            q = next(q for q in selected['questions'] if q['id'] == item['question_id'])
            assert training.target_text(q, 'format_supervised', not entry['warmup']) == training.target_text(q, 'no_action_loss', not entry['warmup'])
            if not entry['warmup']:
                seen_final.add(q['kind'])
    assert replay > 0 and seen_final == set(training.KINDS)
    assert schedule['question_exposures'] == 8*20*3


def test_replay_balances_difficulty_before_question_pool_size():
    data = worlds()
    data.extend(world(1000+i, difficulty=1, questions=[question('q'+str(j)) for j in range(12)])
                for i in range(100))
    config = curriculum()
    for stage in config['stages']:
        stage['updates'] = 1
        stage['questions_per_update'] = 1
    config['stages'][-1].update(updates=8000, replay_fraction=7/8,
        kind_weights={'memory': .999998, 'common': .000001, 'absent': .000001})
    plan = training.make_schedule(data, config, 17)
    lookup = {w['id']: w for w in data}
    counts = {i: 0 for i in range(8)}
    for entry in plan['entries']:
        if entry['stage_index'] == 7:
            for item in entry['questions']:
                counts[lookup[item['world_id']]['difficulty']] += 1
    # Difficulty 1 has >100 times the questions but gets one of eight equal
    # difficulty weights, rather than almost all lower-difficulty replay.
    assert all(800 < count < 1200 for count in counts.values())


@pytest.mark.parametrize('change', ['jump', 'no_mixture', 'warmup_again'])
def test_curriculum_rejects_unlocked_phase_contract(change):
    config = curriculum()
    if change == 'jump':
        config['stages'][0]['max_difficulty'] = 2
    elif change == 'no_mixture':
        config['stages'][-1]['kind_weights'] = {'memory': 1.}
    else:
        config['stages'][2]['warmup'] = False
    with pytest.raises(ValueError):
        training.make_schedule(worlds(), config, 17)


def test_prompt_never_contains_gold_support_or_control_labels_and_all_markers_are_targets():
    runner = make_runner()
    q = question()
    q.update(answer='SECRET_ANSWER', recall=['SECRET_SUPPORT'], needs_recall=False)
    prompt = runner.prompt_text(q['question'])
    assert 'SECRET' not in prompt and 'needs_recall' not in prompt and 'memory' not in prompt
    assert prompt == runner.prompt_text({**q, 'answer': 'CHANGED'}['question'])
    for recall, marker in [(True, 'Recall:\n'), (False, 'Answer: ')]:
        q['needs_recall'] = recall
        p, target, action = runner.layout(q)
        assert p == runner.pilot.ids(prompt) and target[-1] == runner.pilot.eos
        assert runner.pilot.tokenizer.decode(target[:-1]) == training.target_text(q)
        assert action == [0]
        assert runner.pilot.tokenizer.decode([target[i] for i in action]) == marker[0]
    assert training.target_text(q) == 'Answer: SECRET_ANSWER'
    with pytest.raises(ValueError, match='question string'):
        runner.prompt_text(q)


def test_long_blocks_are_sliced_as_exact_token_ids_and_worlds_restart_empty():
    runner = make_runner()
    text = 'abc '*100
    chunks = runner.source_blocks(world(blocks=[text, '', 'tail']))
    assert all(1 <= len(ids) <= 128 for ids in chunks)
    assert sum(chunks, []) == runner.pilot.ids(text)+runner.pilot.ids('tail')
    runner.write_world(world(blocks=['earlier'])).detach()
    state = runner.write_world(world(1, blocks=['second'])).detach()
    fresh = make_runner().write_world(world(1, blocks=['second'])).detach()
    assert training.state_fingerprint(state) == training.state_fingerprint(fresh)
    assert not runner.write_world(world(2, blocks=[])).delta


def test_full_format_ce_and_marker_gradients_reach_only_writer():
    runner = make_runner()
    q, w = question(), world()
    state = runner.write_world(w)
    loss = runner.question_loss(state, q)
    params = list(runner.writer.parameters())
    _, action_norm = training.gradient_values(loss.action_loss_sum, params, retain_graph=True)
    _, full_norm = training.gradient_values(loss.loss_sum, params)
    assert action_norm > 0 and full_norm > 0 and loss.prompt_read_hits > 0
    assert loss.action_tokens == 1 and loss.target_tokens == len(runner.layout(q)[1])
    assert all(p.grad is None for p in params)  # diagnostics do not populate buffers


def test_mixed_batch_trains_memory_but_empty_question_is_observation_only():
    runner = make_runner()
    optimizer = torch.optim.AdamW(runner.writer.parameters(), lr=1e-3)
    common = question('common', 'common', False)
    empty = world(1, blocks=[], questions=[common])
    before = training.tensor_hash(runner.writer.state_dict().items())
    result = training.train_update(runner, optimizer, [(world(), question()), (empty, common)],
                                   arm='format_supervised', audit_action_gradient=True)
    assert result['optimizer_step_applied'] and result['no_gradient_questions'] == 1
    assert result['questions'][0]['target_recall'] and not result['questions'][1]['target_recall']
    assert result['questions'][1]['empty_memory'] and not result['questions'][1]['loss_has_graph']
    assert result['questions'][1]['action_potential_writer_gradient_norm'] == 0
    assert before != training.tensor_hash(runner.writer.state_dict().items())


@pytest.mark.parametrize('blocks', [[], ['~']])
def test_empty_or_nonempty_nohit_batch_skips_optimizer_even_with_momentum(blocks):
    runner = make_runner()
    optimizer = torch.optim.AdamW(runner.writer.parameters(), lr=1e-3, weight_decay=.1)
    training.train_update(runner, optimizer, [(world(), question())], arm='format_supervised')
    before = training.tensor_hash(runner.writer.state_dict().items())
    steps = [state['step'].item() for state in optimizer.state.values()]
    q = question(kind='common', needs_recall=False)
    result = training.train_update(runner, optimizer, [(world(blocks=blocks), q)], arm='no_action_loss', audit_action_gradient=True)
    assert result['skipped_no_gradient'] and not result['optimizer_step_applied']
    assert result['no_gradient_questions'] == 1 and result['target_tokens'] > 0
    assert result['questions'][0]['prompt_read_hits'] == 0
    assert result['questions'][0]['action_potential_writer_gradient_norm'] == 0
    assert steps == [state['step'].item() for state in optimizer.state.values()]
    assert before == training.tensor_hash(runner.writer.state_dict().items())


def test_arms_share_targets_exposures_full_denominator_and_only_action_ce_differs():
    runners = [make_runner(), make_runner()]
    q = question()
    results = []
    for arm, runner in zip(training.ARMS, runners):
        optimizer = torch.optim.AdamW(runner.writer.parameters(), lr=1e-3)
        results.append(training.train_update(runner, optimizer, [(world(), q)], arm=arm, audit_action_gradient=True))
    full, masked = results
    assert full['target_tokens'] == masked['target_tokens']
    assert full['question_exposures'] == masked['question_exposures'] == 1
    assert full['full_token_loss_sum'] == masked['full_token_loss_sum']
    assert full['full_ce_nats_per_token'] == masked['full_ce_nats_per_token']
    assert full['optimization_loss_sum'] == full['full_token_loss_sum']
    assert masked['optimization_loss_sum'] == pytest.approx(masked['full_token_loss_sum']-masked['questions'][0]['action_loss_sum'])
    assert masked['optimization_nats_per_target_token'] == masked['optimization_loss_sum']/full['target_tokens']
    assert full['action_gradient_questions'] == 1 and masked['action_gradient_questions'] == 0
    assert full['action_path_questions'] == masked['action_path_questions'] == 1
    assert full['questions'][0]['optimized_action_tokens'] == 1
    assert masked['questions'][0]['optimized_action_tokens'] == 0
    assert training.tensor_hash(runners[0].writer.state_dict().items()) != training.tensor_hash(runners[1].writer.state_dict().items())
    for phase in (True, False):
        assert training.target_text(q, training.ARMS[0], phase) == training.target_text(q, training.ARMS[1], phase)


def test_action_ablation_preserves_inner_answer_content_and_eos():
    runner = make_runner()
    q = question()
    state = runner.write_world(world())
    full = runner.question_loss(state, q)
    masked = runner.question_loss(state, q, action_supervised=False)
    prompt, target, action = runner.layout(q)
    ids = prompt+target[:-1]
    hidden, _ = runner.pilot.run_base(runner.pilot.embeddings(ids), residual=runner.native(state, ids))
    losses = torch.nn.functional.cross_entropy(runner.pilot.logit(hidden[len(prompt)-1:]),
                                               torch.tensor(target), reduction='none')
    assert float(masked.loss_sum.detach()) == pytest.approx(float(losses[len(action):].sum().detach()))
    assert float(full.loss_sum.detach()) == pytest.approx(float(losses.sum().detach()))
    assert target[-1] == runner.pilot.eos
    assert 'Answer: red' in runner.pilot.tokenizer.decode(target[len(action):-1])
    assert masked.target_tokens == full.target_tokens
    with pytest.raises(ValueError, match='formal training arms'):
        training.train_update(runner, torch.optim.SGD(runner.writer.parameters(), lr=.01), [(world(), q)], arm='always')


def test_normal_update_has_only_one_backward_and_unmeasured_action_gradient_is_null(monkeypatch):
    runner = make_runner()
    optimizer = torch.optim.SGD(runner.writer.parameters(), lr=.001)
    calls = []
    original = training.gradient_values
    def observed(*args, **kwargs):
        calls.append(kwargs.get('retain_graph', False))
        return original(*args, **kwargs)
    monkeypatch.setattr(training, 'gradient_values', observed)
    row = training.train_update(runner, optimizer, [(world(), question())], arm='format_supervised')
    assert calls == [False] and row['optimizer_step_applied']
    assert row['action_gradient_audited_questions'] == 0
    assert row['questions'][0]['action_potential_writer_gradient_norm'] is None
    assert row['questions'][0]['action_path_nonzero'] is None
    assert row['questions'][0]['optimized_action_gradient_nonzero'] is None
    calls.clear()
    row = training.train_update(runner, optimizer, [(world(), question())], arm='no_action_loss', audit_action_gradient=True)
    assert calls == [True, False] and row['action_gradient_audited_questions'] == 1
    assert row['questions'][0]['action_potential_writer_gradient_norm'] > 0
    assert row['questions'][0]['optimized_action_gradient_nonzero'] is False


def test_decode_is_readonly_full_vocabulary_and_has_no_forced_action_prefix():
    runner = make_runner()
    state = runner.write_world(world()).detach()
    before = training.state_fingerprint(state)
    original = runner.pilot.logit
    def z_wins(hidden):
        logits = original(hidden)*0
        logits[..., ord('Z')] = 100
        return logits
    runner.pilot.logit = z_wins
    output = runner.generate_question(state, 'What is stored?', limit=3)
    assert output['text'] == 'ZZZ' and output['tokens'] == [ord('Z')]*3
    assert output['memory_readonly'] and not output['vocabulary_mask']
    assert output['provided_action_prefix'] == '' and not output['completed']
    assert training.state_fingerprint(state) == before
    assert runner.generate_question(state, 'What is stored?', limit=3)['tokens'] == output['tokens']


def test_checkpoint_restores_writer_optimizer_rng_cursor_and_has_no_gate(tmp_path):
    runner = make_runner()
    optimizer = torch.optim.AdamW(runner.writer.parameters(), lr=1e-3)
    sample = [(world(), question())]
    training.train_update(runner, optimizer, sample, arm='format_supervised')
    contract = {'arm': 'format_supervised', 'schedule_sha256': 'locked'}
    ledger = {'attempted_updates': 1, 'optimizer_steps': 1, 'target_tokens': 55}
    path = tmp_path/'resume.pt'
    training.save_checkpoint(path, runner, optimizer, contract=contract, cursor=1, ledger=ledger)
    expected_rng = (random.random(), torch.rand(3))
    expected_update = training.train_update(runner, optimizer, sample, arm='format_supervised')
    expected_writer = training.tensor_hash(runner.writer.state_dict().items())
    restored = make_runner(23)
    restored_optimizer = torch.optim.AdamW(restored.writer.parameters(), lr=.5)
    cursor, restored_ledger = training.restore_checkpoint(path, restored, restored_optimizer, contract)
    assert cursor == 1 and restored_ledger == ledger
    assert random.random() == expected_rng[0] and torch.equal(torch.rand(3), expected_rng[1])
    actual = training.train_update(restored, restored_optimizer, sample, arm='format_supervised')
    assert actual == expected_update
    assert training.tensor_hash(restored.writer.state_dict().items()) == expected_writer
    payload = torch.load(path, weights_only=False)
    assert payload['gate'] is None and not any('policy' in key for key in payload['writer'])
    with pytest.raises(ValueError, match='contract differs'):
        training.restore_checkpoint(path, restored, restored_optimizer, {**contract, 'arm': 'no_action_loss'})


def test_prepare_only_never_loads_backbone_or_trains(tmp_path, monkeypatch):
    import eval_v5_curriculum as evaluation
    dataset, plan, out = tmp_path/'worlds.jsonl', tmp_path/'curriculum.json', tmp_path/'prepared'
    write_dataset(dataset, worlds())
    plan.write_text(json.dumps(curriculum()), encoding='utf-8')
    monkeypatch.setattr(training, 'build_runner', lambda *_: pytest.fail('prepare-only loaded model'))
    monkeypatch.setattr(evaluation, 'build_validation_plan', lambda *args, **kwargs:
        {'counts': evaluation.VAL_COUNTS, 'plan_sha256': 'fixed-plan'})
    monkeypatch.setattr(evaluation, 'verify_plan', lambda *args, **kwargs: None)
    monkeypatch.setattr(sys, 'argv', ['train_v5_curriculum', '--dataset', str(dataset),
        '--curriculum', str(plan), '--out', str(out), '--arm', 'format_supervised', '--prepare-only'])
    training.main()
    summary = json.loads((out/'summary.json').read_text())
    assert summary['status'] == 'prepared' and summary['question_exposures'] == 480
    assert json.loads((out/'val_plan.json').read_text())['plan_sha256'] == 'fixed-plan'
    assert not list(out.glob('*.pt'))


def test_first_token_only_mask_keeps_suffix_and_newline_supervised():
    runner = make_runner()
    optimizer = torch.optim.SGD(runner.writer.parameters(), lr=.001)
    result = training.train_update(runner, optimizer, [(world(), question())], arm='no_action_loss')
    groups = result['format_ce']
    assert groups['first_token']['tokens'] == 1 and groups['first_token']['supervised_tokens'] == 0
    assert groups['format_suffix']['tokens'] == groups['format_suffix']['supervised_tokens'] == 7
    assert groups['recall_newline']['tokens'] == groups['recall_newline']['supervised_tokens'] == 1
    prefix = result['questions'][0]['format_diagnostics']['prefix_tokens']
    assert prefix[0]['text'] == 'R' and not prefix[0]['supervised']
    assert all(token['supervised'] for token in prefix[1:])
    assert prefix[-1]['text'] == '\n' and groups['recall_newline']['ce_nats_per_token'] > 0


def test_first_token_guard_rejects_answer_content_without_masking_later_merged_tokens():
    class MergedTokenizer(Tokenizer):
        def __init__(self, first_content):
            self.first_content = first_content
        def __call__(self, text, **kwargs):
            if text == 'P':
                return {'input_ids': [80], 'offset_mapping': [(0, 1)]}
            if self.first_content:
                return {'input_ids': [80, 501], 'offset_mapping': [(0, 1), (1, len(text))]}
            return {'input_ids': [80, 502, 503], 'offset_mapping': [(0, 1), (1, 7), (7, len(text))]}
    with pytest.raises(ValueError, match='first action token contains answer content'):
        training.encode_target(MergedTokenizer(True), 'P', 'Answer: red')
    encoded = training.encode_target(MergedTokenizer(False), 'P', 'Answer: red')
    assert encoded['action_indices'] == [0] and encoded['target_ids'][1] == 503
    assert encoded['loss_denominator'] == 3  # second merged content token and EOS still count


def test_real_qwen_tokenizer_action_spans_and_first_tokens():
    from transformers import AutoTokenizer
    path = Path(__file__).resolve().parents[1]/'models/Qwen3-0.6B'
    if not (path/'tokenizer.json').exists():
        pytest.skip('local Qwen tokenizer unavailable')
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    for kind, recall, expected_id, expected_text in [('memory', True, 3820, 'Rec'),
                                                   ('absent', False, 16141, 'Answer'),
                                                   ('common', False, 16141, 'Answer')]:
        q = question(kind=kind, needs_recall=recall)
        encoded = training.encode_target(tokenizer, training.question_prompt(tokenizer, q['question']),
                                         training.target_text(q))
        assert encoded['action_indices'] == [0]
        assert encoded['first_token_id'] == expected_id and encoded['first_token_text'] == expected_text
        assert encoded['loss_denominator'] == len(encoded['target_ids'])
        if recall:
            assert [tokenizer.decode([encoded['target_ids'][i]]) for i in encoded['format_suffix_indices']] == ['all', ':\n']
            assert encoded['recall_newline_indices'] == [2]
        else:
            assert tokenizer.decode(encoded['target_ids'][1:-1]) == ': red'


def test_difficulty_seven_is_required_and_eight_is_rejected(tmp_path):
    path = tmp_path/'worlds.jsonl'
    write_dataset(path, [world(difficulty=7)])
    assert training.load_worlds(path)[0][0]['difficulty'] == 7
    write_dataset(path, [world(difficulty=8)])
    with pytest.raises(ValueError, match='0..7'):
        training.load_worlds(path)
    old = curriculum()
    old['stages'] = old['stages'][:-1]
    old['stages'][-1].update(warmup=False, kind_weights={'memory': .6, 'common': .2, 'absent': .2})
    with pytest.raises(ValueError, match='final stage'):
        training.normalize_curriculum(old)


def test_operational_prefix_resume_matches_continuous_main_and_preserves_initial(tmp_path, monkeypatch):
    import eval_v5_curriculum as evaluation
    dataset, stages = tmp_path/'worlds.jsonl', tmp_path/'stages.json'
    write_dataset(dataset, worlds())
    config = curriculum()
    for stage in config['stages']:
        stage.update(updates=1, questions_per_update=1)
    stages.write_text(json.dumps(config), encoding='utf-8')
    frequencies, calibration = tmp_path/'frequencies.json', tmp_path/'calibration.pt'
    frequencies.write_bytes(b'frequency'); calibration.write_bytes(b'calibration')
    plan = {'counts': evaluation.VAL_COUNTS, 'plan_sha256': 'fixed-plan'}
    monkeypatch.setattr(evaluation, 'build_validation_plan', lambda *args, **kwargs: plan)
    monkeypatch.setattr(evaluation, 'verify_plan', lambda *args, **kwargs: None)
    monkeypatch.setattr(evaluation, 'preflight_targets', lambda *args, **kwargs: {})
    def build(config):
        runner = make_runner(config['seed'])
        runner.pilot.base = torch.nn.Linear(1, 1).requires_grad_(False)
        runner.close = lambda: None
        return runner, {}
    monkeypatch.setattr(training, 'build_runner', build)
    monkeypatch.setattr(training, 'pool_state_receipt', lambda *args: {})
    monkeypatch.setattr(training.time, 'monotonic', lambda: 0.)
    def evaluate(runner, worlds, plan, out, **kwargs):
        out.mkdir(parents=True)
        evaluation.append(out/'outputs.jsonl', {'step': kwargs['runtime']['step']})
        value = {'status': 'complete', 'split': 'val', 'full_plan': kwargs['max_difficulty'] is None,
            'macro_strict_accuracy': .25, 'macro_selection_accuracy': .5, 'plan_sha256': 'fixed-plan',
            'writer_sha256': training.tensor_hash(runner.writer.state_dict().items()),
            'outputs_file': 'outputs.jsonl', 'outputs_sha256': evaluation.file_sha(out/'outputs.jsonl')}
        evaluation.dump(out/'summary.json', value)
        return value
    monkeypatch.setattr(evaluation, 'evaluate_plan', evaluate)
    def run(out, extras):
        monkeypatch.setattr(sys, 'argv', ['train_v5_curriculum', '--dataset', str(dataset),
            '--curriculum', str(stages), '--out', str(out), '--arm', 'no_action_loss',
            '--model', 'tiny', '--writer-bundle', 'tiny', '--frequencies', str(frequencies),
            '--pool-calibration', str(calibration), '--c-max', '2', '--epsilon', '.02', *extras])
        training.main()
    continuous, paused = tmp_path/'continuous', tmp_path/'paused'
    run(continuous, [])
    run(paused, ['--stop-after-updates', '1'])
    assert json.loads((paused/'summary.json').read_text())['status'] == 'interrupted'
    original_config = (paused/'config.json').read_bytes()
    original_contract = (paused/'method_contract.json').read_bytes()
    initial_bytes = (paused/'initial.pt').read_bytes()
    assert 'stop_after_updates' not in json.loads(original_config)
    initial = torch.load(paused/'initial.pt', weights_only=False)
    assert initial['step'] == initial['curriculum_cursor'] == 0
    assert initial['method_contract']['initial_writer_sha256'] == training.tensor_hash(initial['writer'].items())
    assert not initial['optimizer']['state']
    run(paused, ['--resume', str(paused/'step_000001.pt')])
    assert (paused/'config.json').read_bytes() == original_config
    assert (paused/'method_contract.json').read_bytes() == original_contract
    assert (paused/'initial.pt').read_bytes() == initial_bytes
    assert json.loads((paused/'summary.json').read_text())['status'] == 'complete'
    complete = torch.load(continuous/'final.pt', weights_only=False)
    resumed = torch.load(paused/'final.pt', weights_only=False)
    assert complete['step'] == resumed['step'] == 8
    assert training.tensor_hash(complete['writer'].items()) == training.tensor_hash(resumed['writer'].items())
    assert complete['optimizer']['param_groups'] == resumed['optimizer']['param_groups']
    for key in complete['optimizer']['state']:
        for name, value in complete['optimizer']['state'][key].items():
            assert torch.equal(value, resumed['optimizer']['state'][key][name])
    assert torch.equal(complete['rng']['torch'], resumed['rng']['torch'])
    assert complete['rng']['python'] == resumed['rng']['python']
    for key in complete['ledger']:
        if key != 'selection':  # summary hashes include each run's config identity
            assert complete['ledger'][key] == resumed['ledger'][key]
    assert complete['ledger']['selection']['best_step'] == resumed['ledger']['selection']['best_step'] == 8
    assert complete['ledger']['selection']['best_score'] == resumed['ledger']['selection']['best_score'] == .5
    for out in (continuous, paused):
        assert [json.loads(line)['step'] for line in (out/'train.jsonl').read_text().splitlines()] == list(range(1, 9))
