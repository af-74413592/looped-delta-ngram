"""Read-only adapter for the preserved development worktree."""
from pathlib import Path
import sys
import looped_delta_ngram
archive_root=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(Path(__file__).resolve().parent/'external'))
reference=archive_root/'src/looped_delta_ngram'
looped_delta_ngram.__path__.append(str(reference))
from looped_delta_ngram.train.qwen38.v8_clean import V8CleanQwen38Addons as Addons
from looped_delta_ngram.train.qwen38.source_features import V75SourceFeatures as Features
from looped_delta_ngram.train.qwen38 import online, state, writer, native_capture, successor, adjoint
READOUT='v8_clean'
from looped_delta_ngram.train.qwen38 import source_features as feature_module, schedule
from looped_delta_ngram.train.qwen38.v8_clean import make_v8_clean_backend as make_backend
sys.path.insert(0,str(reference.parents[1]/'tests'))
from test_qwen38_v75_integration import FixtureMcore, FixtureSplitPLE, FixtureTokenizer, fixture_caps, CALIBRATION_ID, CAPTURE_ID
from test_qwen38_native_bridge import adapter_context
from contextlib import contextmanager

@contextmanager
def fixture_backend(api,module,model,bridge):
    from delta_ngram.qwen38_native import Qwen38PLELayout
    sf=api.feature_module
    contract=sf.NativeAttentionContract(tuple(sf.NativeAttentionSite(f'decoder.layers.{i}.self_attention',4,2,4,.5) for i in (1,2)),('decoder.layers.0.self_attention',),CAPTURE_ID)
    capture=sf.NativeAttentionSumCapture(model,contract)
    layout_type=getattr(api,'PLELayout',Qwen38PLELayout)
    layout=layout_type(tuple(4*i for i in range(16)),(4,)*16)
    policy=api.online.OnlinePolicy('33'*32,(api.online.BudgetPopulation('shared',('native','unigram'),.3),),readout=api.READOUT,
        state_caps=api.state.StateCapPolicy(native=api.state.StateCapConfig('native_relative',.1)))
    priors={**{('native',i):.01 for i in range(1,65)},**{('unigram',i):.01 for i in range(4)}}
    try:
        with getattr(api,'NativePLEAdapter',adapter_context)(model.decoder.layers[1].ple,layout) as adapter:
            yield api.make_backend(module,model,adapter,attention_capture=capture,tokenizer=FixtureTokenizer(),
                policy=policy,prior_probabilities=priors,prior_contract_sha256='33'*32,caps_provider=fixture_caps,bridge=bridge)
    finally:capture.close()
