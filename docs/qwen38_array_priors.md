# Corpus-scale Qwen3.8 priors

The production prior path is
`ExternalBlockFrequencyBuilder -> ArrayPriorArtifact -> lookup_batch` in
[`array_priors.py`](../src/looped_delta_ngram/train/qwen38/array_priors.py).
It does not build a Python dictionary or a JSON count record per observed
address. The old `BlockFrequencyBuilder` / `FrequencyPriorArtifact` APIs are
small-fixture compatibility paths and reject more than 100,000 addresses.

Each real source lane is one block, even if lanes share an owner. The builder
uses the supplied native physical rows directly: repeated token hits and
native hash collisions contribute one DF hit per physical bucket in that
block. The sixteen heads remain distinct through their disjoint global
physical ranges. Unigram DF is the union of source token IDs per block.
No native key is rehashed or inferred from token text. Only `write_mask`
positions count; framing, history, query and dummy positions are excluded.
Full/tail/empty policies, block size, tokenizer/model/corpus/layout/mask
identities and smoothing remain explicit in `PriorContract`.

```python
from looped_delta_ngram.train.qwen38.array_priors import (
    ExternalBlockFrequencyBuilder, ArrayPriorArtifact,
)

with ExternalBlockFrequencyBuilder(
    contract, workspace="scratch/prior-build",
    chunk_events=262_144, merge_chunk_rows=65_536,
) as builder:
    for observation, input_ids, real_lanes in actual_native_observations:
        builder.observe(
            observation, input_ids,
            contract_sha256=contract.sha256, real_lanes=real_lanes,
        )
    artifact = builder.finish("artifacts/corpus-prior")

# Persist artifact.sha256 in the online policy and external run identity.
# A later process verifies both that identity and the external contract:
loaded = ArrayPriorArtifact.load(
    "artifacts/corpus-prior", expected_contract=contract,
    expected_artifact_sha256=recorded_artifact_sha256,
)
# Tensor int8 banks: 0=native, 1=unigram; Tensor int64 rows, same shape.
# Returns detached float64 on rows.device. No per-address Python lookup.
p0 = loaded.priors.lookup_batch(banks, rows)
```

The builder validates an entire incoming observation before committing it.
Its incoming native observation batch is owned and bounded by the caller.
Internally it processes at most one source lane at a time, buffers a fixed
number of uint64 address events, sorts that buffer in NumPy and spills a
sorted run. Native and unigram use a lossless high-bit bank encoding in
temporary runs. Real native row zero remains invalid; unigram token zero
remains legal unless the contract explicitly reserves it as padding.

Pairwise compaction uses two bounded sequential input windows. NumPy merges
and reduces each selected window, with no Python loop per address. At most
one run per binary level is retained, so the number of file descriptors/run
descriptors grows logarithmically. Compaction and final output use bounded
file reads, not a whole-run mmap that would fault the whole build table into
process memory. Sorting/merging still rewrites data: merging runs is linear
in their total rows apart from sorting bounded windows; it is not an O(1)
array insertion operation. Scratch disk space and I/O remain real costs.

The artifact contains `native.rows.i64`, `native.df.u64`,
`unigram.rows.i64`, `unigram.df.u64`, plus a small `manifest.json`.
Observed storage is 16 bytes per unique address before filesystem overhead.
Unseen legal addresses are resolved from smoothing without materializing
the full namespace. Lookup performs vectorized `searchsorted` separately
for the two banks, requiring O(Q) scratch for Q queries and O(Q log A)
search work for A observed addresses. The native backend retains this
mapping and verifies artifact identity, layout/vocabulary and source-mask
binding; it does not call `dict(mapping)`.

Every array has an exact dtype, length, byte size and SHA-256. Loading checks
the external contract and artifact identity, hashes files in bounded reads,
and validates strict ordering, address legality, DF bounds and per-head/
unigram block coverage in bounded chunks before opening read-only mmaps.
This avoids forcing all mapped pages resident during validation. Runtime
lookups fault only the pages they touch; filesystem caching and mmap
residency remain OS-managed, so this is not a constant-RSS promise.
The backing files must stay immutable while an artifact is open.

Publication reserves a new destination exclusively, installs verified arrays
with non-overwriting hard links and atomically links `manifest.json` last.
The manifest is the commit point; readers reject a directory without it.
Existing destinations and race winners are preserved. Temporary directories
belong solely to the builder. Failed disk writes poison the builder so it
cannot publish a partial corpus as a completed prior. `finish` is single-use;
it does not claim that the caller supplied a complete real corpus.

The lookup-only Mapping interface remains for small legacy callers, but
enumeration is disabled. Mainline online writes use `lookup_batch` for newly
created rows, cache their FP64 priors alongside the row state, retain the
cache on existing rows, and query again on rebirth. The cache is checkpointed
with the full artifact identity. Original physical-address DF and independent
online exposure counts retain their separate meanings.

An opt-in reproducible synthetic scale check is provided without weights,
a tokenizer, GPU execution or a real 40M-token corpus pass:

```sh
python scripts/benchmark_qwen38_array_priors.py \
  --out results/array-prior-cpu-check \
  --blocks 512 --block-tokens 16 \
  --chunk-events 4096 --merge-chunk-rows 1024 \
  --queries 65536 --query-batch 4096
```

It checks lookup values against independently computed synthetic counts and
reports artifact size, build/lookup timings, bounded-buffer diagnostics,
traced allocation peaks and optional process RSS. Increasing `--blocks`
increases synthetic source/observed addresses; `--head-rows` can instead
force repeated addresses to exercise DF accumulation. These are measured
implementation checks, not full-corpus frequency artifacts or GPU results.
