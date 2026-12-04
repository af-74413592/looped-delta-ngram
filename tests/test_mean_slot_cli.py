import json
import sys
from types import ModuleType
from unittest.mock import Mock

import pytest

from looped_delta_ngram.qwen8b.mean_slot import cli


@pytest.fixture
def commands(monkeypatch):
    data=ModuleType('looped_delta_ngram.qwen8b.mean_slot.data')
    data.read_config=Mock(return_value=dict(arm='R',seed=17))
    data.prepare=Mock(return_value=dict(model_loaded=False))
    training=ModuleType('looped_delta_ngram.qwen8b.mean_slot.training')
    training.run_training=Mock(return_value=dict(completed_steps=5))
    monkeypatch.setitem(sys.modules,data.__name__,data)
    monkeypatch.setitem(sys.modules,training.__name__,training)
    return data,training


def test_prepare_and_train_dispatch_keep_run_controls_out_of_preparation(tmp_path,commands):
    data,training=commands
    config=tmp_path/'inputs.json'
    run=tmp_path/'run'
    cli.main(['prepare','--config',str(config),'--out',str(run)])
    data.prepare.assert_called_once_with(dict(arm='R',seed=17),run)
    training.run_training.assert_not_called()
    cli.main(['train','--config',str(config),'--out',str(run),
              '--stop-after-step','5','--val-every','2','--checkpoint-every','3'])
    training.run_training.assert_called_once_with(dict(arm='R',seed=17),run,
        resume=None,stop_after_step=5,val_every=2,checkpoint_every=3)


def test_resume_reads_published_config_and_does_not_override_saved_intervals(tmp_path,commands):
    data,training=commands
    (tmp_path/'config.json').write_text(json.dumps(dict(arm='R')))
    saved=tmp_path/'step_000003.pt'
    cli.main(['train','--out',str(tmp_path),'--resume',str(saved),'--stop-after-step','5'])
    data.read_config.assert_called_once_with(tmp_path/'config.json')
    training.run_training.assert_called_once_with(dict(arm='R',seed=17),tmp_path,
        resume=saved,stop_after_step=5,val_every=None,checkpoint_every=None)


@pytest.mark.parametrize('extra',[
    [],['--resume','missing.pt'],['--config','input.json','--val-every','0'],
    ['--config','input.json','--checkpoint-every','-2'],
    ['--config','input.json','--stop-after-step','48323'],
    ['--config','input.json','--stop-after-step','0'],
])
def test_invalid_cli_configuration_fails_before_loading_inputs(tmp_path,commands,extra):
    data,training=commands
    with pytest.raises(SystemExit) as error:
        cli.main(['train','--out',str(tmp_path),*extra])
    assert error.value.code==2
    data.read_config.assert_not_called()
    training.run_training.assert_not_called()


@pytest.mark.parametrize('command,module_name',[
    ('evaluate','evaluation'),('evaluate-drift','drift'),
])
def test_evaluation_dispatch_preserves_every_argument(monkeypatch,command,module_name):
    module=ModuleType('looped_delta_ngram.qwen8b.mean_slot.'+module_name)
    module.main=Mock(return_value='finished')
    monkeypatch.setitem(sys.modules,module.__name__,module)
    arguments=['--run','run','--checkpoint','end.pt','--expert-fallback','--expert-mu','mu.pt']
    assert cli.main([command,*arguments])=='finished'
    module.main.assert_called_once_with(arguments)


def test_top_level_help_does_not_load_training_inputs(commands,capsys):
    with pytest.raises(SystemExit) as error:
        cli.main(['--help'])
    assert error.value.code==0
    assert 'evaluate-drift' in capsys.readouterr().out
    commands[0].read_config.assert_not_called()
