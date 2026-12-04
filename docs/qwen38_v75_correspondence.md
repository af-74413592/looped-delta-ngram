# Qwen3.8 counterpart of the running V7.5 method

This is the method contract selected on 2026-11-12 and revised on 2026-11-14
for the single formal 3.8 run: gamma-free queries with a learned null slot.
It supersedes the earlier three-feature, mixed-only candidate and the v5
gamma readout as the main training implementation.
The native model still requires its own weights, tokenizer, attention
calibration, corpus priors and calibrated cap values. CPU fixtures establish
component behavior; they are not full-model training or quality evidence.

The [original integration receipt](validation/qwen38_v75_long_stream_review.json)
records an earlier implementation. The current method uses a freshly
initialized compact unigram writer plus a shared scalar E/U-next bypass,
and requires a native state cap. It also uses array-based frequencies and
factorized writer projections. The historical
[width and scaling review](validation/qwen38_native_widths_scaling_review.json)
records the preceding wide writer's validation. All 84 published V7.5 source files remain separate.
The [compact-bypass review](validation/qwen38_compact_bypass_review.json)
records the preceding initialization: 1893 offline CPU tests passed, one optional
tokenizer test skipped. It includes exact zero-scalar parity, live gradients,
native-adapter integration and checkpoint continuation, not full-model quality evidence.
The [native residual initialization review](validation/qwen38_native_zero_init_review.json)
records the preceding v4 T0+f method, exact native zero-write behavior, two-step
direct/streaming learning parity and rejection of old parameter semantics.
Its full offline regression passed 2005 tests with no skips.
The [v5 precision and two-bank initialization review](validation/qwen38_read_precision_zero_init_review.json)
records the subsequent necessary fixes and their targeted validation; the v4
full-suite count is not presented as a v5 full-model or full-suite result.
The v5 related suite passed 70 tests with no skips, including actual BF16 base
projections and FP32 selected-delta packets in CPU fixtures.
The [v6 readout review](validation/qwen38_v6_null_readout_review.json) records
564 passing targeted CPU tests for gamma removal, null routing, explicit
per-kind diagnostics, checkpoint rejection and the budget rounding boundary.
It does not reuse the older full-suite counts or establish full-model acceptance.
The subsequent [expert-code extension](qwen38_expert_codes.md) adds a separate
frozen address branch; the code-64 routing projections below retain their
existing role. The 2026-11-15 decision includes the extension during the sole
formal 3.8 training run: the main backend requires a provider with native
threshold evidence, while exact-only execution is an explicit control.
Missing scientific FPR/drift limits allow an unregistered execution, never
a passed acceptance result. Native calibration and H200 measurements remain
pending; the old 269 overlap threshold is not inherited.

## V7.5 correspondence and native adaptations

| Part | Implemented method | Explicit Qwen3.8 adaptation |
| --- | --- | --- |
| Source features | `[H, R4, p_forward, p_backward]` plus a learned 32-wide head embedding; two trainable attention-pool scalars | H is 2560 wide. Capture actual normalized, post-RoPE Q/K at softmax attention sites; exclude GDN layers explicitly. Bind a native full-position baseline to the capture identity. |
| Target | Two-layer SiLU MLP; next-token feature enters before SiLU | Native row 160 uses hidden 256 and complete target `T0 + f`, followed by mandatory state projection. Unigram row 2560 uses hidden 128, a shared scalar E/U-next bypass, then a smooth tanh target cap. Both final target weights and biases are exactly zero initially; score heads remain 128 because they output a scalar. |
| Next token | `first_input_then_output`: E[next] on first active-row write, U[next] thereafter; first-write bit; zero-initialized projection into target hidden layer | Native counts belong to physical PLE buckets, unigram counts to token IDs. Same-block events use pre-block counts. No query/answer lookup or next-block lookahead. |
| Score | Four source features + head embedding + detached old row + target-minus-old + log1p count | Native old row is T0+delta; unigram old row is zero-base state. The score's target path remains differentiable. |
| Online update | One averaged update per touched row/block, fixed alpha=.99; independent budget m | Native uses complete-row EMA around frozen T0, without zero-base bias correction. Unigram uses the V7.5 bias-corrected rule. Native physical collisions are averaged; there is no exact-key collision replacement. |
| Occurrences | K=2 unweighted recent occurrence values and codes; first occurrence is pending until recurrence | Native occurrence residual is mean complete target minus T0. Each bank has its own row namespace. |
| Query routing | 64-wide codes for mixed/oldest/newest; append a zero-value null candidate with scalar logit b_null | Each bank has its own b_null initialized to -1; null has no code or projection. Hard-forward/softmax-STE routing is retained. No rho_a, tau or gamma is constructed. Query hidden remains the differentiable mean of four pre-PLE streams. |
| Reads | Source encoding still reads masked mixed memory; query injection is current m times the selected value, including null or an expert donor's candidates | Native T0 is retained. Unigram is broadcast after native PLE convolution to the four residual streams; there is no extra trainable fusion gate. |
| Framing and data | Fixed source prefix `<\|im_start\|>user\n`, current body only; four QA updates followed by one raw continuation update | Prefix is tokenized by the actual native tokenizer. Four independent QA owners per QA update, one raw owner per raw update. Corpus/splits and long-stream windows are explicit artifacts. |

[`V75Qwen38Addons`](../src/looped_delta_ngram/train/qwen38/v75.py) fixes these
writer/readout choices. `make_v75_backend` connects its feature producer,
source observer, successor lookup, native model callbacks and contextual
readout in one backend. It rejects mixed-only readout, an unbound/mismatched
attention calibration, missing calibrated target caps, nontrainable attention
pools, or frequency kappa other than 1024. The constructor does not load a
model or manufacture calibration values. The source attention capture must
belong to the same already-loaded frozen eval model.

Attention observation recomputes probabilities from the actual native core
Q/K boundary; it does not claim bitwise reproduction of a fused kernel's
internal probabilities. Unsupported sparse/index masks, caches, packing,
parallel partitions and recomputation fail explicitly. Supported QSA boolean
masks remain part of the captured attention. Calibration must use this same
capture and source framing.

## Widths and cap policy

The correspondence follows the two-layer MLP structure, not the 8B hidden
width. Native target hidden width is 256 for row 160; unigram target hidden
width is 128 for row 2560. Both banks retain the zero-initialized hidden
projection of raw E/U-next plus the first-write bit before SiLU. Unigram also
adds `g * selected_E_or_U_next` to the MLP output before the smooth target cap;
the first-write bit is excluded from this direct vector. A single FP32 linear
parameter g starts at zero with a live gradient. The capped target is used by
the score, EMA and occurrence paths. There is no native direct bypass.

`V75Qwen38Addons(..., writer_variant="compact_bypass")` is the default.
`compact` selects the same narrow writer without a bypass; `wide` selects
unigram hidden 2560 without a bypass. The main configuration has 10,269,387
add-on parameters, compared with 10,269,386 for compact and 47,707,594 for
wide. The shared scalar provides a token-dependent embedding direction, not
an arbitrary full-rank target map; alignment with the injection space still
needs full-model validation.

All variants initialize new writer/readout parameters with declared seed 17;
no Paper 2 D1 weights or optimizer state are loaded. Writer hidden layers use
the standard Linear initializer and head embeddings have std .02. Native
predicts the residual f and returns the complete target `T0 + f`; its final
output weight and bias are exactly zero. Unigram also initializes its final
target weight and bias exactly to zero. Both score output weights retain
std .001 and score bias log(.05/.95).
Successor hidden projections and the enabled direct scalar start at zero.
Routing projections use their declared fresh defaults and both b_null scalars
start at -1; the new readouts do not construct gamma parameters. The caller
supplies a newly constructed calibrated `V75SourceFeatures` for a fresh run;
the addon constructor does not reset caller-owned pooling parameters.
Frozen backbone weights, native T0 and native readout are reused.

The method contract is v6 and records the variant, residual parameterization,
fresh initialization and gamma-free null routing. Old v5 readout states are
rejected before parameter mutation, including non-strict raw state loading.
Completed-boundary resume remains explicit and requires matching manifests
and tensor/optimizer signatures. An old wide or D1 checkpoint is not silently
converted into the new main configuration. The writer's semantic identity
also guards raw parameter loading, including non-strict loading; a missing
or mismatched identity cannot reinterpret old complete-target parameters as f.

## Query null slot for the single formal run

The four logits are `[cos_mixed + bias_mixed, cos_old + bias_occurrence,
cos_new + bias_occurrence, b_null]`, with unavailable occurrence slots masked.
Values remain `[mixed, occ_old, occ_new, 0]`, each real candidate already
containing the current budget mask once. Null introduces only one FP32 scalar
per bank. The output uses hard argmax in the forward and softmax straight-through
gradients; there is no separate gamma multiplier.

At initialization, `bias_mixed=1` and clipped cosine is at least -1, so the
mixed logit is at least zero and `b_null=-1` cannot win. The forward is bitwise
equal to the three-way reader with gamma open. Setting b_null to negative
infinity disables null for an inference ablation and restores that three-way
forward without training another model. Gradients need not match between a
four-way softmax and the three-way control even when their hard forward agrees.
With nonzero candidate values and a nonzero read-loss signal, b_null receives
a gradient; the initial all-zero memory state can legitimately give zero
routing gradients until written values begin to learn.

Trial and formal training share the unified `StepSummary.memory_diagnostics`
contract in [the training guide](qwen38_training.md): per-block raw budget z,
native target/radius quantiles by updated count, per-bank mixed/occurrence
projection rates, four-slot routing by actual read-address count, null by
question kind, actual masked-read norm quantiles and parameter snapshots.
All are numeric observations with no threshold, automatic cutoff or new
training decision. Sources, padding and backward replay do not contribute to
query statistics; expert reads use donor counts and the final receiver-capped
contribution. Kind metadata is never a routing input. Full-model trial and
generation integration remain pending.
The [unified-log review](validation/qwen38_unified_logs_review_20261114.json)
supersedes the earlier log-field contract without changing the v6 method.

For native, the score still sees the complete-row error
`(T0 + f) - (T0 + delta)`, and the mixed update remains
`delta_next = .99 * delta + .01 * (mean(T0 + f) - T0)` before the state cap.
Occurrence values remain `mean(T0 + f) - T0` before their state cap. Thus an
empty native bank stays exactly at zero residual through first and repeated
writes while f is zero, including the pending and public occurrence slots.
The unigram target and its direct scalar now also start at zero, so both banks
have zero initial memory contribution after writing. Both final target layers
can learn from the first update; the unigram scalar has gradient equal to the
inner product of the target cotangent and the selected E/U vector. A nonzero
feature alone does not guarantee that inner product is nonzero: unread rows,
masking, orthogonality and cancellation can all yield zero gradients. Upstream
target and value-dependent routing/score paths open after outputs move from
zero. Real-model arithmetic still needs independent validation.

## Required native read precision

The main source/query reader owns a scoped split-precision path: frozen T0
keeps its native BF16 projections, while the actual mixed or selected native
delta is projected separately in FP32 with autocast/TF32 disabled for its
forward and input-gradient GEMMs. The contextual delta never enters the BF16
base embedding sum. Native state capture still observes unchanged T0.

Simply nesting the historical split wrapper with the previous contextual
overlay was unsafe: that wrapper captured a static mixed delta, while the
overlay returned a base already modified by a possibly different occurrence.
The integrated path supplies the selected delta exactly once to the split
packet and its observers, and rejects conflicting external split wrappers.

The PLE norm/gate/convolution also use the existing FP32 split implementation;
the final output still casts to the hidden-state dtype. H200 preflight must
measure projection and final-cast signal visibility separately. Zero bank
values establish zero memory contribution relative to the same numerical
reader; they do not prove bitwise equality to the historical all-BF16 model.
The empty reference and attention/drift calibration must use the declared
reader precision path.

`backend.readout_contract` exposes the actual precision protocol and source
hashes for the real runtime to include in its persistent manifest. This
snapshot is not automatically added to every generic session checkpoint.
The separate expert-code forward deliberately keeps the original no-memory
native PLE path outside this scope; its provider identity says so and rejects
external split wrappers. It does not claim the two branches share precision.
Keep the addon computation in FP32 when assembling the real launcher: wrapping
the entire update in global BF16 autocast can fail the existing successor
hidden-state dtype checks, rather than silently losing a target residual.

An enabled expert provider also binds its code/capture/calibration identity to
the backend/session contract and carries its active-row index in long-stream
boundary state. It does not alter the writer parameter census. The compact
and wide variants remain implementation options; the [current budget](qwen38_scaling_plan.md)
does not schedule separate training runs for them.

The main method requires a hard radial projection after native event
averaging and EMA. `StateCapConfig("native_relative", c)` enforces
`norm(delta) <= c * norm(effective frozen T0)`. The zero-base unigram instead
uses its target cap and bias-corrected convex update, without a state cap.
The unchanged 8B method has that same zero-base reasoning. This is distinct
from capping a native target: the native first update is still .01 of the
target offset before the state projection. The native target is now uncapped,
so it can learn an offset large enough for a strong single write while
accumulated state remains bounded. This does not automatically set a large
initial target or replace alpha=.99. The coefficient c and fixed per-row
unigram target caps require calibration.

The same native state bound also projects the slots' stored occurrence
residuals after block averaging. Otherwise routing could select an unbounded
occurrence despite a bounded mixed row. The unigram path preserves its capped
raw-occurrence arithmetic. Counts, exposures, masks and routing codes are not
rescaled by this projection. These row bounds do not establish downstream
representation-drift acceptance.

## Long streams and kappa=1024

The chosen new training behavior is **persistent numerical memory with
truncated backpropagation at completed optimizer-update boundaries**. Kappa
stays 1024; it is not reduced to fit one graph.

[`FrozenLongStreamPlan` and `LongStreamTrainingSession`](../src/looped_delta_ngram/train/qwen38/long_stream.py)
keep the 4-QA/1-raw update schedule and explicit per-owner write-window cap.
The same owner resumes its numerical state across windows; paused owners
retain state. Different owners never implicitly merge. A plan must explicitly
provide source tokens, task order and old-task questions. `split_trajectory`
preserves operation order and does not invent a question at a cut. The frozen
training plan requires at least one scored target per update window. A
source-only chunk from the low-level splitter must be supplied with a genuine
intermediate objective before it can enter that plan. Real training plans need
these objectives as well as delayed old-task questions; merely cutting a huge
source-only trajectory is not proof that its early writes received training
signal.

At each successful boundary the session copies and detaches values, scores,
masks, counts, pending/public occurrences and routing codes. Independent
exposure ledgers, block clocks, previous q and source history continue. Later
losses can use old numerical memories but cannot differentiate through writes
from earlier windows. Streaming reader backward still preserves every writer
path inside the current window.

An atomic completed-boundary checkpoint includes add-on parameters, optimizer,
RNG, cursor, frozen plan identity and all persistent numerical state. Loading
validates policy, owner set/identity, exposure clock, slot metadata and framing
history before modifying parameters. Old empty-memory `TrainingSession`
checkpoints retain their original schema. No mid-window autograd graph is
serialized. Distributed/native-cache and full-model CUDA recovery still need
their own validation.

## Scaling changes and measured boundaries

Three repeated Python growth costs have been removed from the production
path. Independent exposure counts live in immutable binary-leveled sorted
arrays, merging only the necessary levels on a write. Online rows cache their
FP64 p0; only newly created rows use a batch prior lookup, including rebirth.
Corpus priors use [bounded external merging and four mmap arrays](qwen38_array_priors.md),
with no corpus-sized dictionary or JSON list. Legacy dictionary artifacts
remain limited to 100,000 addresses for compatibility fixtures.

Sorted `(owner,row)` lookups use exact int64 binary search, without flattening
two integers into a lossy key or sorting the active table at every read.
Active-state and occurrence pruning share the same mask. Long-stream steps
validate only the current window; restoring a checkpoint validates prior
windows once. Typed exposure snapshots replace per-count Python records,
and checkpoint tensor hashing feeds bounded memoryview slices instead of one
large temporary byte string. These changes preserve independent block DF,
prune/rebirth history and completed-boundary continuation semantics.

Routing code projects shared token features before gathering native-head
events. Native E/U-next projections similarly operate once per token for each
choice, then select using each physical row's pre-block count. This retains
the same target/routing computation and gradients without saving sixteen
copies of the wide token input. EBAP attention already accumulates layers
into one running sum; it does not retain all layers' probability tensors.

The historical wide-writer CPU scale checks record these concrete quantities
(the parameter and optimizer-byte rows below do not describe today's compact default):

| Measurement | Result | Scope |
| --- | --- | --- |
| Wider add-on parameters | 47,707,596 total, +39,101,440 over hidden 128 | Counts both MLP layers and E/U-next projections |
| FP32 parameters, gradients and two Adam tensors | 727.96 MiB total, +596.64 MiB | Excludes backbone, activation/optimizer temporaries and allocator overhead |
| Native code plus successor saved input/storage reduction | 92.47 MiB per 128-token, 16-head block | CPU autograd saved-tensor probe; not a GPU peak reduction measurement |
| Exposure history, 1,023 blocks of 1,024 fresh addresses | 1,047,552 addresses, 16,760,832 typed bytes; 9,438,208 cumulative record materializations | Old whole-history rebuild lower bound 536,346,624 records; this is metadata work, not end-to-end throughput |
| External prior, 1,114,112 distinct addresses | 17,825,792 array bytes; 23.91 s build; about 904,000 lookup queries/s; exact synthetic counts | 65,536 synthetic tokens, no native model; fixed 4,096-event buffer; traced construction peak 3,130,261 bytes |

The prior benchmark's process RSS grew from 441.1 MB to 449.7 MB after build
and 467.7 MB after touching mmap pages in lookup. Bounded construction buffers
do not promise constant resident memory. Disk space and merge I/O grow with
the artifact. Neither this test nor the exposure benchmark processes the
actual 40M-token corpus or measures CUDA transfers.

Reader streaming backward releases each query's backbone graph, while
preserving writer graphs and dense cotangents until the current window's final
VJP. TBPTT bounds the number of write blocks per graph, not active-row bytes.
Current persistent tensors cost 3,412 bytes per native row and 41,812 per
unigram row, including K=2 slots/codes and the cached prior. Thus 100,000 active
unigram rows alone occupy 3.894 GiB before reader payloads, cotangents, state
copies or the backbone. The implementation still stores a dense zero base for
unigram. Functional updates, reader snapshots and checkpoint preparation can
temporarily hold additional copies of the active tensors.

The weighted budget B constrains weighted occupancy, not a hard count or byte
limit. Each q solve and frequency refresh still scans active rows; exposure
lookup moves current IDs/counts between CPU and the scoring device. Without
native GPU profiling, it is not established that these costs are always small
relative to a full forward. Query token lengths, write-window length and
active-state size need explicit limits before full-model training. The
[validation receipt](validation/qwen38_native_widths_scaling_review.json)
retains benchmark details and regression results; no full-model peak-memory,
throughput or quality acceptance is claimed.

## Separate 8B diagnostic

[`v75_long_stream_diagnostic.py`](../scripts/v75_long_stream_diagnostic.py)
prepares and executes a post-training paired baseline/kappa diagnostic over
one real continuous source stream longer than 1024 blocks. It uses the original
8B source encoder/writer/readout and maintains each condition's memory across
task boundaries. Questions remain read-only. Full instructions, dataset
identity checks and limits are in
[the diagnostic guide](v75_long_stream_diagnostic.md).

The script is separate from the 84 published V7.5 files and the live training
source. Preparation is not execution, and a prepared plan supplies no accuracy
or retention result. A 1536-block plan has N/kappa=1.5, not N much greater than
kappa. Reborn exact keys are current occupancy, not evidence of uninterrupted
retention.
