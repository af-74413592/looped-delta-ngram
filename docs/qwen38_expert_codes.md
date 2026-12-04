# Frozen expert-code fallback for Qwen3.8

For the current V8 clean validation ablation, see the [native training guide](qwen38_training.md).

For the historical V7.5 counterpart, the 2026-11-15 user decision retains expert fallback and enables it during
the sole Qwen3.8 training trajectory. The main backend requires its provider;
exact-only execution is an explicitly named control. Missing registered
false-acceptance or drift limits do not block an unregistered execution, and
never imply that an acceptance gate passed. No native calibration, H200 cost
measurement or training has been performed by these APIs. The selected writer remains fresh `compact_bypass`; the address path
adds no trainable parameters.

## Read and write contract

The existing exact address wins whenever its row is active, including when
its value is zero. In the native bank, exact means the existing physical
`(owner, head, bucket)` lookup; physical collisions retain their native
semantics. This does not add the 8B string-key collision validator. Unigram
addresses are native token IDs.

Only an exact miss can use fallback. Candidates are current active rows of
the same owner and, for native memory, the same PLE head. Template/padding
positions cannot become write events. Writes continue to update only the
actual exact addresses. Each active row stores the code from its latest
source write position, distinct from the learned 64-dimensional occurrence
routing code. Pruning removes its address code; rebirth requires a new write.
The latest code describes one occurrence, not all facts mixed into the row.

The selected donor supplies its residual and existing occurrence candidates,
with the current donor mask applied once and the selected slot reader. The
v6 formal configuration includes null and has no gamma; expert fallback does
not bypass the null decision.
Native fallback then projects the resulting residual against the **receiving**
row's radius `c * norm(T0_receiver)`, before adding the receiving T0. It never
copies donor T0. Exact reads are unchanged. Unigram keeps its existing
zero-base capped-target/occurrence semantics; it cannot use a native relative
cap against a zero base.

Row-space bounds do not prove a hidden-state or output-KL bound. The original
exact-key frequency prior also does not estimate the new fallback access
frequency. Report fallback rate and donor reuse, and run the registered drift
protocol with fallback actually enabled.

## Frozen address branch

[`expert_code.py`](../src/looped_delta_ngram/train/qwen38/expert_code.py)
defines `ExpertCodeConfig`, `RouterLogitSite`, `FrozenRouterCodeProvider` and
the functional index. Dimensions and capture sites are explicit, not guessed
from a model name. Raw router logits are centered by a frozen per-layer mean,
then stable top-k selects distinct local IDs. Centered top-k generally differs
from the model's executed expert routing; this address capture does not change
that routing. Equal activations choose smaller unit IDs deterministically.

The provider runs a separate frozen no-memory causal forward outside the
online read scope, through the native adapter's evidence mode. Frozen native
T0 remains present. Actual mcore router logits come from `router.gating`, not
the router's final probabilities/dispatch output. Explicit module-output
capture also supports verified logit-producing modules and CPU fixtures.
Each site must occur once, with its declared full, unsharded layout. Codes
are compressed inside the capture; the vocabulary output head is not run.
Scoped wrappers/hooks are removed on success and failure.

An eval-mode flag alone is insufficient. The supported address path rejects
router input jitter, forced balancing, token-capacity dropping, active
router replay and adaptive expert bias. These modes can mutate
routing state or make a token's expert choice depend on later tokens. Any
future support requires an explicit causal, frozen-state contract.

The provider uses the complete current frame without KV caching. For source
encoding this is the declared source template plus current block, with the
existing source-history policy; it is not silently expanded to the entire
document history. Query frames contain their supplied causal prefix. It does not reuse
memory-conditioned hidden states or deep-layer caches. Source and query code
forwards have no autograd graph. The subsequent donor read, masks, slot/null routing,
receiver projection and query loss retain their normal value gradients.
The address argmax has no new STE; the existing learned slot routing still
has its declared straight-through gradient. Budget pruning can change the
active candidate set, so the entire selected-address function is not
mathematically independent of writer parameters.

## Configuration and recovery

Pass a provider with bound `threshold_evidence` through `expert_provider`
to `make_v75_backend`; `expert_mode="required"` is the default. A missing
provider is an error. Exact-only controls explicitly use
`expert_mode="disabled_control"` and cannot also pass a provider. The config
binds the model, native threshold evidence and 8B evidence identities,
dimensions, top-k and a fixed integer minimum overlap. `L * k + 1` disables fallback and
retains exact reads. These fields are provenance requirements, not an
automatic assessment of whether the scientific evidence is positive: the
caller must supply the verified artifacts. The 8B evidence identifier binds
the observed experiment and does not declare its historical proxy gate passed. Never use fabricated identifiers
or unit-test fixtures as native calibration.

The provider contract binds means and capture sites as well as the matching
rule. The per-trajectory index follows active rows and travels with detached
long-stream boundary state. Restore must match the method, provider and index
identities; it cannot silently enable a new expert path on an old exact-only
boundary. Mid-window graphs and model KV caches remain outside the checkpoint
contract.

For `TrainingSession` and `LongStreamTrainingSession`, also pass
`expert_contract=provider.contract()` explicitly. This binds the full provider
even at a checkpoint with no live trajectories. The backend factory must
return the same contract on every update; changing means, threshold or sites
requires a different declared run, not an unnoticed continuation.

## Validation and remaining native work

CPU checks must cover exact-first behavior, owner/head isolation, zero-valued
exact rows, tie handling, rejected thresholds, pruning/rebirth, donor mixed
and occurrence gradients, receiver-relative caps, masks applied once,
disabled parity, clean-forward cleanup and long-stream restoration.

The [initial implementation receipt](validation/qwen38_expert_code_review.json)
records **1912 passed, 1 skipped** in the complete offline regression. The
skip is the unavailable local Qwen tokenizer. Nineteen focused expert tests
include the real optional native adapter around a small CPU model, direct and
streaming backward, and exact Adam/module/memory/index continuation after a
saved TBPTT boundary. All 84 published 8B V7.5 reference file hashes remain
unchanged. This is implementation evidence, not native-model quality evidence.

The subsequent [compact-storage/search receipt](validation/qwen38_expert_efficiency_review.json)
records **1968 passed** in the complete offline regression, including legacy
checkpoint migration, unsigned storage/posting boundaries, an independent
set-overlap oracle, cache invalidation and direct/streaming forward counting.
It embeds both CPU microbenchmark reports with cold and post-update rebuilds.
The 84 published 8B reference files remain unchanged; GPU acceptance is still pending.

Native execution still requires actual router paths/layouts, frozen means,
bound threshold provenance and model identity/precision validation. The 8B
experiment motivated retention as a candidate: memory improved 50 to 52 of
208 with no lost correct answers, but its historical source-support proxy
gate failed and drift was incomplete. A source-support proxy is not an answer
error rate. Calibrate conditional on exact misses against the real
active candidate distribution, using independent calibration/evaluation
worlds; record false acceptance, correct acceptance, rejection, generation
benefit and drift. A high closed-set top-1 alone does not satisfy this gate.
An optional broken-chain trigger changes that distribution and must be
calibrated as its own fixed rule. In this implementation it requires an exact
active hit at the previous valid position in the same bank/head within the
current frame; the first position does not inherit a hit from another frame.

The loaded-model backend remains single-process. Distributed MoE schedules,
full-model generation with two independent caches and real H200 throughput
are unfinished. Full-prefix clean forwards and candidate lookup/index builds may be
expensive; measure their cost and live index size before freezing the sole
training budget. Inference interventions on the final checkpoint also cost
GPU time. See the [single-run plan](qwen38_scaling_plan.md).

## Compact storage and exact inverted lookup

Persistent code IDs now use `uint16` when the declared per-layer vocabulary
has at most 65,536 units; larger vocabularies retain int64 without truncation.
Owner and physical-row addresses remain int64. For the explicit example
`L=48, k=10`, code payload is **960 bytes per row**, or **0.96 GB per million
rows**, compared with the previous 3,840 bytes and 3.84 GB. These are decimal
GB and code bytes only, not total memory or CUDA peak.

[`expert_storage.py`](../src/looped_delta_ngram/train/qwen38/expert_storage.py)
uses an int16 bit view for indexing because PyTorch does not implement all
uint16 kernels. Numeric validation widens bounded chunks; the persistent
table is not retained as a second int64 copy. Short-lived provider/query
codes remain int64 for event indexing. New checkpoints store index schema
v2; old v1 int64 codes are range/order-validated before lossless conversion.
Storage and lookup representation do not change the method/provider identity.

[`expert_lookup.py`](../src/looped_delta_ngram/train/qwen38/expert_lookup.py)
groups candidates by `(owner, native head)` or unigram owner before search.
Groups below 4,096 rows use a bounded group-local scan. Larger groups lazily
build exact CSR postings from `(layer, expert ID)` to group-local row offsets.
A very large, mostly empty vocabulary also keeps the scan when its dense
directory would exceed the group's code payload. Each layer is sorted
separately to avoid a full `N * L * k` int64 key/permutation allocation.

The posting payload uses uint16 for groups of at most 65,536 rows, int32
through 2^31 rows, and int64 beyond that; offsets into the full posting
array are int64. A 48-by-10 indexed row therefore adds 960 or 1,920 bytes
in the first two cases, plus a per-group directory. The fourfold saving
applies to **code storage**, not code plus postings. The census reports
code bytes, address metadata and derived-index bytes separately. Temporary
sorting, vote buffers, functional copies and allocator overhead are additional.

The index preserves exact-match priority, owner/head isolation, exact overlap,
smallest-row tie breaking and `min_overlap=0` behavior, including when no
posting is shared. Universal postings contribute a constant score without
enumerating every row. Repeated query codes share a vote within their group.
Gathering uses bounded chunks instead of a query-by-row-by-layer comparison
tensor. Derived caches include layout and tensor mutation versions; writes,
pruning, rebirth, clone and restore receive fresh caches. Caches are not
serialized. Address-equality checks reuse only validated tensor versions.
Inference tensors without mutation counters are rechecked/rebuilt rather
than trusting an invalidation signal that does not exist.

This is not an incremental long-stream posting store. A new functional bank
can rebuild its queried large groups after each write; cold construction and
post-write lookup must be budgeted alongside warm lookup. Dense voting and
argmax can still touch every group row. Under an illustrative independent
uniform 48-layer, 512-unit, k=10 code model, expected overlap per candidate
is `48 * 10^2 / 512 = 9.375`; nearly every candidate shares at least one term.
Inversion removes expensive pairwise code comparisons but does not promise
sublinear lookup or solve all long-stream scaling. No approximate retrieval
or altered acceptance threshold is introduced.

## Required cost measurement before native training

With an enabled provider, the current backend performs one extra no-memory
code forward per source frame and per nonempty pre-shifted query frame.
It does so even if that query ultimately uses only exact addresses or rejects
all fallback. Direct and streaming backward use this same path; streaming
does not run a second address forward for its reader adjoint. The provider
stops before the vocabulary head and does not record a backward graph.

Backbone forward work is close to doubled, but whole-training wall time is
not established by that fact: query activation backward, vocabulary heads,
writer/index work, synchronization and communication have different costs.
No free-generation implementation or independent address KV cache is present,
so incremental decode cost cannot be claimed from these teacher-forced counts.

[`benchmark_qwen38_expert.py`](../scripts/benchmark_qwen38_expert.py) provides
production-function align/cold/warm/post-update lookup measurements and a
temporary `BackendForwardProfiler` for a caller-supplied real backend. Pair
expert-off and expert-on runs with identical weights, data, shapes, precision
and warm-up. Measure a complete 4-QA-plus-1-raw cycle including backward and
optimizer; budget saving and required evaluation separately. Record source,
query and clean-code calls/tokens/time, index build/update/lookup, memory
peaks and fallback/donor reuse. Also measure the registered long-stream row
sizes and common-code stress case. Do not infer full-model cost from the CPU
fixture or a warm lookup microbenchmark. Native enablement requires this
measured budget; no native GPU timing has been recorded by this change.

## Native threshold evidence and unregistered execution

`expert_calibration.py` binds model, means, capture sites, dimensions and
trigger identity to immutable threshold evidence. The conservative native DEV
rule chooses one plus the maximum overlap of determinate unsupported reads;
if no negative observation exists it uses L*k+1, reports that evidence gap
and accepts no fallback. Each sample records its identifier, best overlap
and supported/unsupported/unclear/no-candidate label. Coverage, unsupported
acceptance among negatives and unsupported-source share among accepted reads
have separate denominators. Zero observed unsupported acceptance on the
calibration sample is not a population guarantee or semantic correctness.

An explicitly declared native code-fraction rule is available for an
unregistered exploratory run. It has no default fraction and does not copy
269. Its provenance is never described as measured DEV calibration. Both
rules leave registered scientific acceptance unregistered/not_assessed until
real limits and measurements exist; invalid identities or changed means
still fail validation. Threshold evidence and execution state enter provider
and session contracts, so they cannot change silently across continuation.

The user confirmed on 2026-11-15 that H200 hardware has not yet been rented.
The actual native DEV calibration, paired H200 expert-off/on cycle timing,
and expert-on representation drift are pending. The current single-process
backend is not a complete four-H200 launcher.

The [2026-11-15 enablement receipt](validation/qwen38_expert_training_review_20261115.json)
records 65 targeted CPU tests passed, with no failures or skips. The
[independent review](validation/qwen38_expert_training_independent_review_20261115.json)
verified source/test identities and the scope above. Native model/DEV SHA
fields are caller-supplied identities: the future loader must verify actual
weight and data artifacts. These checks do not establish native DEV quality,
H200 timing, representation drift or a distributed runtime.
