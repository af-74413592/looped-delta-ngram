"""The demo exporter accepts the two native Mean-Slot training envelopes."""
import pickle

import pytest
import torch

from looped_delta_ngram.compat.mean_slot_checkpoint import _content_sha256, tensor_hash
from looped_delta_ngram.qwen8b.webui.bundle import _read_mean_checkpoint


def _save(path, schema):
    writer = {"weight": torch.ones(2)}
    payload = dict(readout_arm="R", step=48322, writer=writer, writer_sha256=tensor_hash(writer.items()))
    if schema is not None:
        payload["schema"] = schema
    payload["content_sha256"] = _content_sha256(payload)
    torch.save(payload, path)


@pytest.mark.parametrize("schema", ["mean_slot_training", "v8_clean_8b_training_v1"])
def test_supported_training_schemas(tmp_path, schema):
    checkpoint = tmp_path / "writer.pt"
    _save(checkpoint, schema)
    assert _read_mean_checkpoint(checkpoint)["schema"] == schema


@pytest.mark.parametrize("schema", [None, "", "mean_slot", "other_training", "bucket_delta.checkpoint"])
def test_schema_required_even_with_valid_digests(tmp_path, schema):
    checkpoint = tmp_path / "writer.pt"
    _save(checkpoint, schema)
    with pytest.raises(ValueError, match="Mean-Slot checkpoint schema"):
        _read_mean_checkpoint(checkpoint)


def test_no_unrestricted_pickle_fallback(tmp_path):
    checkpoint = tmp_path / "writer.pt"
    _save(checkpoint, "v8_clean_8b_training_v1")
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    payload.pop("content_sha256")
    payload["extra"] = object()
    torch.save(payload, checkpoint)
    with pytest.raises(pickle.UnpicklingError):
        _read_mean_checkpoint(checkpoint)
