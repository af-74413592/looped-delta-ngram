"""Roundtrip real native CPU checkpoints, arrays and a tiny local Qwen3."""
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from looped_delta_ngram.common.addressing import FREQUENCY_SCHEMA, NORMALIZATION, TokenNormalizer
from looped_delta_ngram.common.text import ENCODING_PREFIX
from looped_delta_ngram.compat.mean_slot_checkpoint import tensor_hash
from looped_delta_ngram.qwen8b.bucket_delta import checkpoint as bucket
from looped_delta_ngram.qwen8b.bucket_delta.artifacts import canonical_hash, file_hash
from looped_delta_ngram.qwen8b.evaluation import address_and_timing as tiny
from looped_delta_ngram.qwen8b.mean_slot import checkpoint as mean
from looped_delta_ngram.qwen8b.webui.bundle import export_bundle, load_bundle, main
from looped_delta_ngram.qwen8b.webui.bundle_runtime import _root


def _json(path, obj):
    path.write_text(json.dumps(obj), encoding="utf-8")
    return path


def _frequency(path, tokenizer):
    normalizer = TokenNormalizer(tokenizer)
    vocabulary = normalizer.vocabulary_fingerprint()
    tokens = normalizer(range(128))
    pieces = sorted(set(tokens))

    def record(name, data, dtype=None):
        target = path / name
        if dtype:
            np.save(target, np.array(data, dtype=dtype))
            metadata = {"dtype": dtype}
        else:
            _json(target, data)
            metadata = {"count": len(data), "content_sha256": canonical_hash(data)}
        return dict(file=name, sha256=file_hash(target), bytes=target.stat().st_size, **metadata)

    orders = {str(n): dict(entries=1, keys=record(f"keys{n}.npy", [0], "uint64"),
                           df=record(f"df{n}.npy", [1], "uint32")) for n in (1, 2, 3)}
    data = dict(schema=FREQUENCY_SCHEMA, normalization=NORMALIZATION, smoothing="(df+1)/(N+1)",
                segment_length=128, complete_orders=[1, 2, 3], documents=2,
                encoding="fixed_radix_normalized_piece_ids_separate_order",
                df_definition="once_per_nonoverlapping_128_token_pool_segment",
                pool=dict(documents=2, shape=[2, 128], segment_length=128, dtype="int32",
                          sha256="a"*64, manifest_sha256="b"*64, path=str(path)),
                normalized_pieces=record("pieces.json", pieces), radix=len(pieces),
                token_id_to_piece_id=record("map.npy", [pieces.index(k) for k in tokens], "int32"),
                vocabulary_sha256=vocabulary, tokenizer=dict(vocabulary_sha256=vocabulary, sha256="c"*64),
                orders=orders, total_keys=3)
    data["content_sha256"] = canonical_hash(data)
    return _json(path / "frequency.json", data)


@pytest.fixture
def training(tmp_path, space_tokenizer):
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    source = tmp_path / "training"
    source.mkdir()
    freq = _frequency(source, space_tokenizer)
    common = dict(readout_arm="R", frequencies=str(freq), model_path=str(source / "missing-model"))
    prefix_ids = space_tokenizer.encode(ENCODING_PREFIX)
    runner = tiny.tiny_mean_slot(space_tokenizer, ["abc"])
    model = tmp_path / "model"
    runner.pilot.base.resize_token_embeddings(len(space_tokenizer.get_vocab()))
    runner.pilot.base.save_pretrained(model)
    tokenizer = Tokenizer(models.WordLevel(space_tokenizer.get_vocab(), unk_token=chr(0)))
    tokenizer.pre_tokenizer = pre_tokenizers.Split("", behavior="isolated")
    fast = PreTrainedTokenizerFast(tokenizer_object=tokenizer, eos_token=chr(2), unk_token=chr(0))
    fast.chat_template = "User: {{ messages[0]['content'] }}\nAssistant: "
    fast.save_pretrained(model)
    baseline = runner.writer.excess_pool.baseline
    contract = dict(baseline_tensor_sha256=tensor_hash([("baseline", baseline)]))
    pool = dict(prefix_ids=prefix_ids, kappa_forward_init=.2, kappa_backward_init=.2,
                contract=contract, contract_sha256=canonical_hash(contract))
    mean_pool = source / "mean_pool.pt"
    torch.save(dict(baseline=baseline, **pool), mean_pool)
    _json(mean_pool.with_suffix(".receipt.json"), dict(calibration_sha256=file_hash(mean_pool), **pool))
    cap = _json(source / "cap.json", dict(status="complete", c_max=3., epsilon=.03))
    _json(source / "config.json", dict(pool_calibration="mean_pool.pt", cap_calibration=str(cap), **common))
    mean.save_checkpoint(source / "mean.pt", runner, step=12, capture_rng=True)
    runner.close()

    delta = tiny.tiny_bucket(space_tokenizer, ["abc"])
    delta.memory.reader.mu.fill_(.01)
    bucket_pool = source / "bucket_pool.pt"
    torch.save(dict(schema="bucket_delta_pool", prefix_ids=prefix_ids, kappa_forward_init=.1,
                    kappa_backward_init=.1, baseline=delta.memory.source_features.baseline), bucket_pool)
    config = dict(require_8b=False, memory=delta.memory.config.to_dict(), pool_calibration=str(bucket_pool), **common)
    artifacts = {k: {"sha256": file_hash(config[k])} for k in ("pool_calibration", "frequencies")}
    contract = dict(config=config, artifacts=artifacts, readout_arm="R")
    _json(source / "prepared.json", dict(schema="bucket_delta_preparation", contract=contract,
                                         contract_sha256=canonical_hash(contract)))
    bucket.save_checkpoint(source / "bucket.pt", delta.memory, step=12, contract=contract)
    try:
        yield source, model
    finally:
        torch.set_num_threads(threads)


def test_movable_bundle_and_shared_native_backbone(tmp_path, training, monkeypatch):
    from transformers import AutoModelForCausalLM
    source, model = training
    out = tmp_path / "bundle"
    out.mkdir()
    main(["--out", str(out), "--mean-run-dir", str(source), "--mean-checkpoint", str(source / "mean.pt"),
          "--bucket-prepared", str(source / "prepared.json"), "--bucket-checkpoint", str(source / "bucket.pt")])
    assert not list(out.rglob("*.pt"))
    assert len(list(out.rglob("*.npy"))) == 7
    assert all("training" not in p.read_text(encoding="utf-8") for p in out.rglob("*.json"))
    moved = out.rename(tmp_path / "relocated")
    source = source.rename(tmp_path / "removed")
    loads = []
    original = AutoModelForCausalLM.from_pretrained

    def tracked(*args, **kwargs):
        loads.append(args[0])
        return original(*args, **kwargs)

    monkeypatch.setattr(AutoModelForCausalLM, "from_pretrained", tracked)
    chains = load_bundle(model, moved, device="cpu")
    assert len(loads) == 1
    first, second = chains["mean_slot"], chains["bucket_delta"]
    assert first.runner.pilot.base is second.runner.backbone.base
    assert first.runner.memory.frequencies is second.runner.memory.frequencies
    assert first.checkpoint_sha256 == file_hash(source / "mean.pt")
    assert second.checkpoint_sha256 == file_hash(source / "bucket.pt")
    assert torch.all(second.runner.memory.reader.mu == .01)
    for name, chain in chains.items():
        assert chain.arm == "R" and not any(p.requires_grad for p in chain.runner.memory.parameters())
        # Compare each shared path with its single-adapter counterpart, including source hooks.
        single = load_bundle(model, moved, name, "cpu")[name]
        chain.max_new_tokens = single.max_new_tokens = 2
        state = chain.write(chain.empty(), "abc")
        reference = single.write(single.empty(), "abc")
        assert chain.save(state) == single.save(reference)
        assert chain.generate(state, "abc") == single.generate(reference, "abc")
        if name == "mean_slot":
            single.runner.close()
    first.runner.close()
    with next(moved.rglob("df3.npy")).open("ab") as stream:
        stream.write(b"!")
    with pytest.raises(ValueError, match="frequency file identity"):
        load_bundle(model, moved, device="cpu")


def test_hub_selection_and_tamper_rejection(tmp_path, training, monkeypatch):
    import huggingface_hub

    source, model = training
    out = tmp_path / "single"
    manifest = export_bundle(out, method="bucket_delta", bucket_prepared=source / "prepared.json",
                             bucket_checkpoint=source / "bucket.pt")
    requests = []
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda **kw: requests.append(kw) or out)
    assert list(load_bundle(model, "owner/demo", "bucket_delta", "cpu")) == ["bucket_delta"]
    assert requests[0]["repo_id"] == "owner/demo"
    assert "mean_slot.safetensors" not in requests[0]["allow_patterns"]
    with pytest.raises(ValueError, match="no mean_slot"):
        load_bundle(model, out, device="cpu")
    weight = out / "bucket_delta.safetensors"
    with weight.open("ab") as stream:
        stream.write(b"!")
    with pytest.raises(ValueError, match="SHA-256"):
        load_bundle(model, out, "bucket_delta", "cpu")
    content = json.loads(manifest.read_bytes())
    content.pop("content_sha256")
    content["methods"]["bucket_delta"]["weights"]["path"] = "../escaped"
    _json(manifest, {**content, "content_sha256": canonical_hash(content)})
    with pytest.raises(ValueError, match="bundle path"):
        load_bundle(model, out, "bucket_delta", "cpu")


def test_bad_calibration_never_publishes(tmp_path, training):
    source, _ = training
    _json(source / "cap.json", dict(status="complete", c_max=5., epsilon=.05))
    with pytest.raises(ValueError, match="calibration"):
        export_bundle(tmp_path / "bad", method="mean_slot", mean_run_dir=source,
                      mean_checkpoint=source / "mean.pt")
    assert not (tmp_path / "bad").exists()


def test_explicit_local_paths_never_download(tmp_path, monkeypatch):
    import huggingface_hub

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda **kw: pytest.fail(str(kw)))
    (tmp_path / "file").write_text("x")
    for source in (
        tmp_path / "missing", Path("owner/demo"), Path("missing"), "file", "", "./missing",
        "../missing", "user/dir/missing", "missing/", "~/missing-bundle-for-test",
        "/missing-bundle-for-test", r".\missing", r"..\missing", r"C:\missing-bundle-for-test",
        r"owner\demo", "C:/missing-bundle-for-test",
    ):
        with pytest.raises(ValueError, match="local bundle directory"):
            _root(source, ("mean_slot",))
        with pytest.raises(ValueError, match="local model directory"):
            load_bundle(source, "owner/valid-bundle", device="cpu")
    local = tmp_path / "owner" / "demo"
    local.mkdir(parents=True)
    assert _root("owner/demo", ("mean_slot",)) == local.resolve()


@pytest.mark.parametrize("repo", ["owner/demo", "owner/demo-8B.r", "bare-repo"])
def test_repo_id_kept_verbatim(tmp_path, monkeypatch, repo):
    import huggingface_hub

    monkeypatch.chdir(tmp_path)
    calls = []
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda **kw: calls.append(kw) or tmp_path)
    assert _root(repo, ("mean_slot",)) == tmp_path.resolve()
    assert [call["repo_id"] for call in calls] == [repo]


@pytest.mark.parametrize("zero_gpu,device", [(True, "cuda"), (False, "cuda:0"), (False, "cpu")])
def test_model_placement(monkeypatch, zero_gpu, device):
    from types import SimpleNamespace
    from unittest.mock import Mock
    from transformers import AutoConfig, AutoModelForCausalLM
    from looped_delta_ngram.qwen8b.webui.bundle_runtime import _load_base

    config = SimpleNamespace(model_type="qwen3", hidden_size=4096, num_hidden_layers=36,
                             num_attention_heads=32, num_key_value_heads=8)
    monkeypatch.setattr(AutoConfig, "from_pretrained", Mock(return_value=config))
    base = Mock()
    base.to.return_value = base.requires_grad_.return_value = base.eval.return_value = base
    load = Mock(return_value=base)
    monkeypatch.setattr(AutoModelForCausalLM, "from_pretrained", load)
    assert _load_base("org/model", 4096, device, zero_gpu=zero_gpu) is base
    assert load.call_args.kwargs["dtype"] == torch.bfloat16
    if zero_gpu or device == "cpu":
        assert "device_map" not in load.call_args.kwargs
        base.to.assert_called_once_with(device)
    else:
        assert load.call_args.kwargs["device_map"] == {"": device}
        base.to.assert_not_called()
    base.requires_grad_.assert_called_once_with(False)
    base.eval.assert_called_once_with()
