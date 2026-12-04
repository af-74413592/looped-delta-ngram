"""Read historical prior identities without changing their data or arithmetic."""
import hashlib
import json


def _normalization(manifest):
    return manifest.get("normalization")


def prior_contract_matches(manifest, expected):
    comparison = dict(manifest)
    if comparison.get("schema") == "v7_full_normalized_key_df_v1":
        comparison["schema"] = "full_normalized_key_df"
    if comparison.get("normalization") == "token_surface_strip_leading_space_markers_ascii_lower_v2":
        comparison["normalization"] = "token_surface_strip_leading_space_markers_ascii_lower"
    return all(comparison.get(k) == value for k, value in expected.items())


def vocabulary_identity(manifest, entries):
    raw = json.dumps([_normalization(manifest), entries], ensure_ascii=False,
                     sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(raw).hexdigest()


def normalizer_identity(manifest, normalizer):
    entries = (sorted(normalizer._pieces.items()) if normalizer.tokenizer is None else
               sorted((int(i), normalizer.normalize_piece(p))
                      for p, i in normalizer.tokenizer.get_vocab().items()))
    return vocabulary_identity(manifest, entries)
