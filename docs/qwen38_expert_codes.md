# Frozen expert-code fallback for Qwen3.8

This optional path implements the 2026-11-13 decision: one formal Qwen3.8
training trajectory, with expert fallback enabled only after a positive 8B
zero-shot experiment and a separate frozen native calibration. Implementing
the path does not establish either result. No training is launched by these
APIs. The selected writer remains fresh `compact_bypass`; the address path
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
with the current donor mask applied once and the existing slot/gamma reader.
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
forwards have no autograd graph. The subsequent donor read, masks, gamma,
receiver projection and query loss retain their normal value gradients.
The address argmax has no new STE; the existing learned slot routing still
has its declared straight-through gradient. Budget pruning can change the
active candidate set, so the entire selected-address function is not
mathematically independent of writer parameters.

## Configuration and recovery

Pass an explicitly calibrated provider through the optional `expert_provider`
argument of `make_v75_backend`; its default is `None`. The config requires
model, native calibration and positive 8B evidence identities, dimensions,
top-k and a fixed integer minimum overlap. `L * k + 1` disables fallback and
retains exact reads. These fields are provenance requirements, not an
automatic assessment of whether the scientific evidence is positive: the
caller must supply the verified artifacts. Never use fabricated identifiers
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

The [2026-11-13 verification receipt](validation/qwen38_expert_code_review.json)
records **1912 passed, 1 skipped** in the complete offline regression. The
skip is the unavailable local Qwen tokenizer. Nineteen focused expert tests
include the real optional native adapter around a small CPU model, direct and
streaming backward, and exact Adam/module/memory/index continuation after a
saved TBPTT boundary. All 84 published 8B V7.5 reference file hashes remain
unchanged. This is implementation evidence, not native-model quality evidence.

Native enablement still requires the actual router paths/layouts, frozen
means and threshold calibration, model identity/precision validation and
8B quality evidence. Calibrate conditional on exact misses against the real
active candidate distribution, using independent calibration/evaluation
worlds; record false acceptance, correct acceptance, rejection, generation
benefit and drift. A high closed-set top-1 alone does not satisfy this gate.
An optional broken-chain trigger changes that distribution and must be
calibrated as its own fixed rule. In this implementation it requires an exact
active hit at the previous valid position in the same bank/head within the
current frame; the first position does not inherit a hit from another frame.

The loaded-model backend remains single-process. Distributed MoE schedules,
full-model generation with two independent caches and real H200 throughput
are unfinished. Full-prefix clean forwards and candidate scanning may be
expensive; measure their cost and live index size before freezing the sole
training budget. Inference interventions on the final checkpoint also cost
GPU time. See the [single-run plan](qwen38_scaling_plan.md).

The current index stores int64 local IDs: `8 * L * k` bytes per active row
for codes alone. For an explicitly verified 48-layer, k=10 configuration,
that is 3,840 bytes per row, or 3.84 GB per million rows, before address
arrays, values, slots and temporary buffers. Candidate scoring is a bounded
tensor scan, not yet an inverted or approximate-neighbor index. Bounded
temporary memory does not make lookup time independent of active-row count.
Measure this scaling and consider an exact compact index before committing
to long-stream row counts; a faster implementation must preserve the frozen
matching and tie semantics.
