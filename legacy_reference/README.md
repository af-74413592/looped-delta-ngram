# Archived pre-unification references

The annotated tag `archive/pre-unification-20261204` preserves the complete
development snapshot at the repository root, the 68 original Bucket-Delta
files under `bucket_delta`, and the small comparison helpers under `parity_refs`.
`archive_manifest.json` binds every original file to its source path and SHA256.
All original bytes, including line endings, are retained. This archive is not
merged into the clean `master` library. Treat the tag as immutable.

No model weights, raw datasets, virtual environments or bytecode caches are
included. The 38 MB Mean-Slot CPU fixture remains external and is reproducible
with the archived `parity_refs/mean_reference.py`; its expected hash is recorded
in the manifest. Eleven small native adapter dependency modules are preserved
under `parity_refs/external/delta_ngram`.

To use a checkout of this tag in any directory, run:

```text
python -B legacy_reference/parity_refs/configure.py --out /new/external/reference-directory
```

The command prints the reference environment variables and the exact fixture
generation command. The portable native adapter is a separately named helper;
the original adapter and its historical absolute-path manifest remain intact.
Run differential tests from the clean `master` worktree with those reference
environment variables. Generation requires the same Python/Torch dependencies
as the CPU checks, but no frozen language-model weights.
