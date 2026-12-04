import pytest
import numpy as np
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM
from looped_delta_ngram.qwen8b.mean_slot.backbone import FrozenQwenPilot
from looped_delta_ngram.qwen8b.mean_slot.pooling import BidirectionalExcessAttentionPool
from looped_delta_ngram.qwen8b.mean_slot.attention import AttentionSumCapture
from looped_delta_ngram.qwen8b.mean_slot.memory import MeanSlotConfig,MeanSlotMemory
from looped_delta_ngram.qwen8b.mean_slot.runner import MeanSlotRunner
from looped_delta_ngram.common.addressing import TokenNormalizer,DictKeyFrequency
from looped_delta_ngram.qwen8b.mean_slot.expert import attach_expert,ExpertCodes,Record,RowIndex
class CharacterTokenizer:
    eos_token_id = 2

    def encode(self, text, **kwargs):
        return [ord(character)+3 for character in text]

    def decode(self, ids, **kwargs):
        return "".join(chr(int(value)-3) if int(value) >= 3 else "" for value in ids)

    def __call__(self, text, **kwargs):
        return {"input_ids": self.encode(text), "offset_mapping": [(i, i+1) for i in range(len(text))]}

    def apply_chat_template(self, messages, **kwargs):
        assert kwargs["enable_thinking"] is False
        return "User: " + messages[0]["content"] + "\nAssistant: "

    def convert_ids_to_tokens(self, value):
        return self.decode([value])

def tiny_pilot(*, recompute=False, seed=148):
    torch.manual_seed(seed)
    config = Qwen3Config(vocab_size=256, hidden_size=16, intermediate_size=24,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=4,
        max_position_embeddings=2048, attention_dropout=0.0, eos_token_id=2, bos_token_id=1)
    config._attn_implementation = "sdpa"
    return FrozenQwenPilot(Qwen3ForCausalLM(config), CharacterTokenizer(), "cpu",
                           qa_checkpointing=recompute)

def tiny_runner(arm="R", *, recompute=False):
    pilot = tiny_pilot(recompute=recompute)
    memory = MeanSlotMemory(MeanSlotConfig(hidden_size=16, row_dim=16, writer_width=12, head_dim=4,
                               buckets=1024, idf_enabled=False, c_max=3.0, epsilon=.03),
                       TokenNormalizer(pilot.tokenizer))
    projection=memory.W1.next_token_projection
    del memory.W1.next_token_projection
    memory.W1.add_module("excess_pool", BidirectionalExcessAttentionPool(torch.zeros(512, 512), .2, .2))
    memory.W1.add_module("next_token_projection",projection)
    memory.frequencies=DictKeyFrequency(1,{})
    capture = AttentionSumCapture(pilot.base.model, expected_layers=2,
                                   expected_query_heads=4, expected_kv_heads=2)
    return MeanSlotRunner(pilot, memory, arm=arm, attention_capture=capture, cache_sources=2)

def question():
    return {"id": "q", "question": "A?", "answer": "red", "kind": "memory",
            "needs_recall": True, "recall": ["A red key."]}
@pytest.fixture(autouse=True)
def single_thread():
    before=torch.get_num_threads();torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)

@pytest.fixture
def runner():
    value=tiny_runner();value.writer.eval()
    yield value
    value.close()


@torch.no_grad()
def test_switch_off_matches_existing_generation(runner):
    state = runner.write_world(WORLD)
    expected = runner.generate_question(state, "A?", limit=3)
    with attach_expert(runner, None, enabled=False):
        got = runner.generate_question(runner.write_world(WORLD), "A?", limit=3)
    assert expected == got

class ConstantCodes:
    units = 100
    def __init__(self):
        self.source_calls = self.query_calls = 0

    def reset(self):
        pass

    def capture(self, ids, positions, *, query=False):
        self.source_calls += int(not query)
        self.query_calls += int(query)
        return np.broadcast_to(np.arange(32,dtype=np.uint16),(len(positions),36,32))

@torch.no_grad()
def test_source_is_exact_and_updates_latest_codes(runner):
    expected = runner.write_world(WORLD)
    provider = ConstantCodes()
    with attach_expert(runner, provider):
        state = runner.write_world(WORLD)
    assert provider.source_calls == 2 and provider.query_calls == 0
    assert set(state.expert_index.records) == set(expected.delta)
    for key in expected.delta:
        assert torch.equal(state.delta[key],expected.delta[key])
        assert torch.equal(state.masks[key],expected.masks[key])
    row = runner.trace(state,runner.pilot.ids("a"))[0]["row"]
    assert state.expert_index.records[row].block == 1
    assert state.expert_index.records[row].contributors == (0,1)

@torch.no_grad()
def test_only_exact_misses_can_borrow(runner):
    provider = ConstantCodes()
    with attach_expert(runner, provider):
        state = runner.write_world(WORLD).detach()
        ids = runner.pilot.ids("az")
        exact = runner.memory.read(state, ids)
        assert [r["row"] is None for r in runner.trace(state,ids)] == [False,True]
        got = runner.native(state,ids)
        assert torch.equal(got[0],exact[0])
        assert exact[1].count_nonzero() == 0
        order = state.expert_index.search[0]
        assert torch.equal(got[1],state.delta[order[0]]*state.masks[order[0]])
        assert got[1].count_nonzero() > 0 and provider.query_calls == 1

@torch.no_grad()
def test_clean_cache_top_codes_use_original_stable_tie_rule(runner):
    model = runner.pilot.base.model
    provider = ExpertCodes(model, torch.zeros(2,24), k=4)
    ids = runner.pilot.ids("abc")
    initial = provider.capture(ids[:2], [0,1],query=True)
    last = provider.capture(ids, [2],query=True)
    assert initial.shape == (2,2,4) and last.shape == (1,2,4)
    activations = []
    hooks=[layer.mlp.down_proj.register_forward_pre_hook(lambda _,args:activations.append(args[0][0].clone()))
           for layer in model.layers]
    try:
        model(input_ids=torch.tensor([ids]),use_cache=False)
    finally:
        for h in hooks:
            h.remove()
    expected=np.stack([np.sort(np.argsort(-a.float().numpy(),axis=-1,kind="stable")[:,:4],axis=-1)
                       for a in activations],axis=1)
    np.testing.assert_array_equal(provider.capture(ids,[0,1,2]),expected)

def test_inverted_overlap_matches_original_layerwise_intersections_and_ties():
    rng = np.random.default_rng(17)
    def code():
        return np.stack([np.sort(rng.choice(64,32,replace=False)) for _ in range(36)]).astype(np.uint16)
    records = {(i%3,i):Record(tuple(range(i%3+1)),i%5,i%7,code(),()) for i in range(19)}
    records[(2,19)] = Record((0,1,2),10,7,records[(0,0)].code,())
    q = [records[(0,0)].code,code(),code()]
    index = RowIndex(records,64)
    expected = []
    for query in q:
        scores = {k:sum(len(np.intersect1d(x,y)) for x,y in zip(query,r.code)) for k,r in records.items()}
        row = min(records,key=lambda k:(-scores[k],-len(records[k].key),-records[k].block,-records[k].position,k))
        expected.append((row,scores[row]))
    assert index.best(q) == expected
WORLD={"id":"world","blocks":["ab","ac"]}


@torch.no_grad()
@pytest.mark.parametrize('arm',['R','X'])
def test_evaluation_rebuilds_memory_for_adjacent_questions(arm,monkeypatch):
    from looped_delta_ngram.qwen8b.mean_slot.evaluation import evaluate_worlds
    runner=tiny_runner(arm)
    questions=[question(),dict(question(),id='q2',question='B?')]
    world=dict(WORLD,family='babi_qa1',questions=questions)
    write,generate=runner.write_world,runner.generate_question
    try:
        expected=[generate(write(world),q['question'],limit=3) for q in questions]
        states=[]
        def observed_write(incoming):
            state=write(incoming);states.append(state);return state
        def short_generation(state,text,*,limit):
            assert limit==256
            return generate(state,text,limit=3)
        monkeypatch.setattr(runner,'write_world',observed_write)
        monkeypatch.setattr(runner,'generate_question',short_generation)
        actual=evaluate_worlds(runner,[world])
        assert len(states)==2 and states[0] is not states[1]
        assert [row['generation'] for row in actual]==expected
    finally:
        runner.close()


@pytest.mark.parametrize('arm',['R','X'])
def test_native_source_decode_and_complete_cycle_match_reference(arm):
    import os
    from looped_delta_ngram.qwen8b.mean_slot.training import train_update
    from looped_delta_ngram.qwen8b.mean_slot.raw import raw_train_update
    from test_mean_slot import same
    path=os.environ.get('MEAN_SLOT_REFERENCE_FIXTURE')
    if path is None:pytest.skip('read-only reference export is required')
    expected=torch.load(path,weights_only=True)['native'][arm]
    runner=tiny_runner(arm)
    q=question()
    world=dict(id='world',family='babi_qa1',difficulty=1,blocks=['A red key.','A blue key.'],questions=[q])
    optimizer=torch.optim.AdamW([p for p in runner.writer.parameters() if p.requires_grad],lr=3e-4,weight_decay=.01)
    try:
        same(runner.writer.state_dict(),expected['initial'])
        with torch.no_grad():
            state=runner.write_world(world)
            actual=runner.generate_question(state,q['question'],limit=8)
        same(state.delta,expected['delta'])
        assert actual['tokens']==expected['tokens']
        for i in range(5):
            if i<4:
                result=train_update(runner,optimizer,[(world,q)],arm=arm)
            else:
                ids=(runner.pilot.ids('A red key.')*60)[:517]
                episode=dict(schema='raw_lm_episode',id='article',group_id='group',split='train',kind='document',
                             articles=[dict(id='a',token_ids=ids)])
                result=raw_train_update(runner,optimizer,episode,arm=arm)
            assert result['full_token_loss_sum']==expected['cycle'][i]['loss']
            same({k:p.grad for k,p in runner.writer.named_parameters()},expected['cycle'][i]['grad'])
            same(runner.writer.state_dict(),expected['cycle'][i]['after'])
    finally:
        runner.close()


def test_source_prefix_is_never_a_write_address(runner):
    from looped_delta_ngram.common.text import ENCODING_PREFIX
    block=runner.pilot.ids('z')
    state=runner.write_blocks([block])
    assert set(state.row_keys.values())=={('z',)}
    prefix=runner.pilot.ids(ENCODING_PREFIX)
    assert all(item['row'] is None for item in runner.trace(state,prefix))


@torch.no_grad()
def test_cached_decode_preserves_native_full_forward(runner):
    ids=runner.pilot.ids('A red key')
    emb=runner.pilot.embeddings(ids)
    residual=torch.randn(len(ids),16)*.03
    full,_=runner.pilot.run_base(emb,residual=residual)
    first,cache=runner.pilot.run_base(emb[:-1],residual=residual[:-1])
    last,_=runner.pilot.run_base(emb[-1:],cache,residual=residual[-1:])
    torch.testing.assert_close(last[-1],full[-1],rtol=1e-5,atol=1e-6)


def test_checkpoint_strict_roundtrip_without_source_fingerprints(tmp_path,monkeypatch):
    import json
    from looped_delta_ngram.compat.mean_slot_checkpoint import tensor_hash,_content_sha256
    from looped_delta_ngram.qwen8b.mean_slot import checkpoint
    original=tiny_runner('R')
    with torch.no_grad():original.writer.next_token_projection.weight.fill_(.125)
    saved=dict(schema='mean_slot_training',readout_arm='R',step=48322,
               writer=original.writer.state_dict(),writer_sha256=tensor_hash(original.writer.state_dict().items()),
               method_contract=dict(sources={'stale_source.py':'ignored_source_fingerprint'},
                                    pooling=dict(c_max=3.,epsilon=.03,seed=17,budget=10.)))
    saved['content_sha256']=_content_sha256(saved)
    archive=tmp_path/'terminal.pt';torch.save(saved,archive)
    (tmp_path/'config.json').write_text(json.dumps(dict(arm='R')))
    monkeypatch.setattr(checkpoint,'build_runner',lambda config:(tiny_runner(config['arm']),{}))
    loaded,_,_,receipt=checkpoint.load_checkpoint(tmp_path,archive,device='cpu')
    try:
        from test_mean_slot import same
        same(loaded.writer.state_dict(),original.writer.state_dict())
        assert receipt['step']==48322
        with pytest.raises(RuntimeError):
            loaded.writer.load_state_dict({k:v for k,v in saved['writer'].items() if k!='next_token_projection.weight'},strict=True)
    finally:
        original.close();loaded.close()
    saved['writer']['next_token_projection.weight'].zero_()
    torch.save(saved,archive)
    with pytest.raises(ValueError,match='hash'):
        checkpoint.load_checkpoint(tmp_path,archive,device='cpu')


@pytest.mark.parametrize('change',['caps','right_window','pool_calibration_sha256','cap_calibration_sha256','frequency_manifest_sha256'])
def test_checkpoint_rejects_non_tensor_runtime_mismatch_before_loading(tmp_path,monkeypatch,change):
    from dataclasses import replace
    from unittest.mock import Mock
    import json
    from looped_delta_ngram.qwen8b.mean_slot import checkpoint
    original,candidate=tiny_runner('R'),tiny_runner('R')
    original.calibration_contract={name:'a'*64 for name in
        ('pool_calibration_sha256','cap_calibration_sha256','frequency_manifest_sha256')}
    candidate.calibration_contract=dict(original.calibration_contract)
    archive=tmp_path/'writer.pt'
    try:
        checkpoint.save_checkpoint(archive,original,step=1)
        if change=='caps':
            candidate.memory.config=replace(candidate.memory.config,c_max=6.,epsilon=.06)
        elif change=='right_window':
            candidate.memory.config=replace(candidate.memory.config,right_window=2)
        else:candidate.calibration_contract[change]='b'*64
        (tmp_path/'config.json').write_text(json.dumps(dict(arm='R')))
        monkeypatch.setattr(checkpoint,'build_runner',lambda config:(candidate,candidate.calibration_contract))
        load=Mock(wraps=candidate.writer.load_state_dict)
        monkeypatch.setattr(candidate.writer,'load_state_dict',load)
        with pytest.raises(ValueError,match='calibration differs'):
            checkpoint.load_checkpoint(tmp_path,archive,device='cpu')
        load.assert_not_called()
        assert candidate.attention_capture._closed
    finally:
        original.close();candidate.close()


def test_checkpoint_save_optimizer_rng_and_atomic_no_overwrite(tmp_path,monkeypatch):
    import json
    import random
    from looped_delta_ngram.compat.mean_slot_checkpoint import read_bundle,_content_sha256
    from looped_delta_ngram.qwen8b.mean_slot import checkpoint
    from test_mean_slot import same
    original=tiny_runner('R')
    optimizer=torch.optim.AdamW([p for p in original.writer.parameters() if p.requires_grad],lr=3e-4)
    objective=sum(p.square().sum() for p in original.writer.parameters() if p.requires_grad)
    objective.backward();optimizer.step()
    archive=tmp_path/'writer.pt'
    cpu_rng=torch.get_rng_state().clone();python_rng=random.getstate()
    before={name:p.detach().clone() for name,p in original.writer.named_parameters()}
    try:
        receipt=checkpoint.save_checkpoint(archive,original,optimizer,step=17,
            contract={'objective':'full_token_cross_entropy'},capture_rng=True)
        assert torch.equal(cpu_rng,torch.get_rng_state()) and python_rng==random.getstate()
        saved=read_bundle(archive)
        assert saved['schema']=='mean_slot_training' and saved['step']==17
        assert saved['runtime_contract']['c_max']==3. and saved['runtime_contract']['epsilon']==.03
        assert saved['runtime_contract']['seed']==17 and saved['runtime_contract']['budget']==10.
        assert saved['writer_sha256']==receipt['writer_sha256']
        assert _content_sha256(saved)==receipt['content_sha256']
        assert torch.equal(saved['rng']['torch'],cpu_rng)
        assert saved['rng']['python']==python_rng
        assert saved['optimizer']['state']
        restored_optimizer=torch.optim.AdamW([p for p in original.writer.parameters() if p.requires_grad],lr=1.)
        restored_optimizer.load_state_dict(saved['optimizer'])
        assert restored_optimizer.param_groups[0]['lr']==optimizer.param_groups[0]['lr']
        assert _content_sha256(restored_optimizer.state_dict())==_content_sha256(optimizer.state_dict())
        same(dict(original.writer.named_parameters()),before)
        (tmp_path/'config.json').write_text(json.dumps(dict(arm='R')))
        monkeypatch.setattr(checkpoint,'build_runner',lambda config:(tiny_runner(config['arm']),{}))
        restored,_,_,loaded=checkpoint.load_checkpoint(tmp_path,archive,device='cpu')
        try:
            same(restored.writer.state_dict(),original.writer.state_dict())
            assert loaded['step']==17
        finally:restored.close()
        bytes_before=archive.read_bytes()
        with pytest.raises(FileExistsError):checkpoint.save_checkpoint(archive,original,step=18)
        assert archive.read_bytes()==bytes_before
        assert not list(tmp_path.glob('.checkpoint-*.tmp'))
        minimal=tmp_path/'minimal.pt'
        checkpoint.save_checkpoint(minimal,original,step=18)
        minimal_saved=read_bundle(minimal)
        assert 'optimizer' not in minimal_saved and 'rng' not in minimal_saved
    finally:original.close()


def test_checkpoint_publication_failure_leaves_no_partial_file(tmp_path,monkeypatch,runner):
    from looped_delta_ngram.qwen8b.mean_slot import checkpoint
    def failed_link(source,destination):raise OSError('simulated publication failure')
    monkeypatch.setattr(checkpoint.os,'link',failed_link)
    archive=tmp_path/'writer.pt'
    with pytest.raises(OSError,match='publication'):
        checkpoint.save_checkpoint(archive,runner,step=0)
    assert not archive.exists()
    assert list(tmp_path.iterdir())==[]
