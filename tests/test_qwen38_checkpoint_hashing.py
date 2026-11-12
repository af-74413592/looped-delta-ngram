"""Chunked tensor hashing retains the published checkpoint digest format."""
import pytest
import torch

from looped_delta_ngram.train.qwen38 import checkpoint


@pytest.mark.parametrize("value, expected", [
    (torch.arange(30, dtype=torch.float32).reshape(5, 6).T,
     "4d95443adcd35219828687bf590b7f9b80dbfdb86be73aadc61d1c0976dab5e9"),
    (torch.tensor([1., -.5, 0., 128.], dtype=torch.bfloat16),
     "0eaad8791b23a93fa6753c98716b86837fc2766b206cea678ddfd14a4dcf3e49"),
    (torch.empty(0, 3, dtype=torch.int64),
     "ee676a54fc498c114532b5fdbedf583c5afe899f3c17b5a943e68a66a67e1882"),
])
def test_tensor_digest_matches_pre_chunking_checkpoint_revision(value, expected):
    # Constants produced by the complete-byte hashing implementation in 9cab308.
    assert checkpoint._content_sha256(value) == expected


def test_large_tensor_hash_passes_bounded_buffer_views_without_tensor_sized_bytes(monkeypatch):
    real_sha = checkpoint.hashlib.sha256
    chunks = []
    class ObservedDigest:
        def __init__(self):
            self.inner = real_sha()
        def update(self, value):
            if isinstance(value, memoryview):
                chunks.append(len(value))
            else:
                assert len(value) < 1024
            self.inner.update(value)
        def hexdigest(self):
            return self.inner.hexdigest()
    monkeypatch.setattr(checkpoint.hashlib, "sha256", ObservedDigest)
    value = torch.arange(600000, dtype=torch.int32)
    assert checkpoint._content_sha256(value) == "d12346a8cede5d25913b850db5a9dfe0b6861970446a97a010234407e61b869a"
    assert len(chunks) == 3 and max(chunks) <= 1024 * 1024
    assert sum(chunks) == value.numel() * value.element_size()
