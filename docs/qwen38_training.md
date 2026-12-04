# Qwen3.8 training implementation

This work belongs to **looped-delta-ngram**, on `master`. The original
`delta-ngram` repository is a pinned reference implementation for the native
backbone interface.

## Qwen3.8-Flash-Next V8 clean

Use `V8CleanQwen38Addons` and `make_v8_clean_backend` from
[`train.qwen38.v8_clean`](../src/looped_delta_ngram/train/qwen38/v8_clean.py).
The 16 native heads retain the model's physical bigram/trigram addresses.
Within each source block, all events at the same owner and row contribute one mean target.
Each native row takes a fixed 0.02 step towards that target, followed by the
calibrated projection about its frozen base. Each unigram takes a 1/n step,
where n counts blocks writing that row. Both writers use the detached next
input embedding. A block boundary or masked successor contributes zero.
The unigram target also has the compact scalar embedding bypass.

Budget scores use one observation per block that writes a given owner and row.
Let `s_n` be the mean of that block's event scores and `n` the row's write-block
count including this block. The first write sets `z_1 = s_1`. Subsequent writes
set `z_n = (1 - w_n) * z_(n-1) + w_n * s_n`. Unigram uses `w_n = 1/n`.
Native uses the bias-corrected weight `w_n = 0.02 / (1 - 0.98**n)`, evaluated
with `-expm1(n * log(0.98))` in the denominator. The score of each earlier
native block therefore has weight proportional to `0.98**age`, where age counts
later blocks that wrote this row. An untouched row keeps its score.
Pruning a zero-mask row removes its score and write count, so the next write
starts at `n = 1`. Both banks retain the gradient through earlier block scores.
The historical `v75_slots` and `mixed` readouts keep the latest writing block's mean score.

Source encoding, QA and continuation use the same budget mask and single
value per row. Native PLE reads the base plus the masked delta with split
FP32 delta projection. The unigram bank adds its masked zero-base value.
On both source and query forwards, the reference adapter runs in its
`evidence` mode with `state=None` to capture T0 and physical addresses.
The split reader gathers the native residual from the bound main-card
snapshot, including during expert-enabled queries. Use the same split reader
with empty memory for the zero point in drift measurements.
The training policy uses kappa 1024. Provide budget and cap values calibrated
on the native model. The add-ons contain the native source pools and writers.

```python
from looped_delta_ngram.train.qwen38.online import OnlinePolicy
from looped_delta_ngram.train.qwen38.model_binding import discover_qwen38_modules
from looped_delta_ngram.train.qwen38.v8_clean import V8CleanQwen38Addons, make_v8_clean_backend

language_model, _, _ = discover_qwen38_modules(frozen_model)
device = language_model.embedding.word_embeddings.weight.device
addons = V8CleanQwen38Addons(features, vocab_size=vocab_size, accumulation="float32").to(device=device)
policy = OnlinePolicy(prior_sha256, populations, readout="v8_clean", state_caps=calibrated_state_caps)
backend = make_v8_clean_backend(
    addons, frozen_model, adapter, attention_capture=capture, tokenizer=tokenizer,
    policy=policy, prior_probabilities=priors, prior_contract_sha256=prior_sha256,
    caps_provider=calibrated_target_caps,
)
```

Pass `policy=policy` to `TrainingSession` or `LongStreamTrainingSession` and record the frozen model, tokenizer
and unigram cap calibration identities in its manifest. For validation, load the
clean checkpoint, call `addons.eval()`, construct the backend with
`inference_only=True`, and run the full validation episode inside `with torch.no_grad()`.
To measure borrowing, also supply `expert_provider`
bound to native router-logit means and native DEV threshold evidence. Source
encoding always reads exact rows. During writes, the latest source code is
registered on each active row for later QA and continuation queries. Only
those queries may borrow on an exact miss. Wrap the expert-enabled queries
in `with backend.read_scope.observe_expert_reads(callback)` to receive one
`ExpertReadEvent` per eligible address. For each bank, the borrowing rate
is `borrowed / (borrowed + miss)`. Compare each
borrowed row against independent support labels to measure incorrect borrowing.
Measure quality and drift in each validation mode. CPU fixtures exercise the loaded-model
binding, optimizer update and checkpoint continuation. Full-model calibration,
quality, drift and throughput require the native model.

## Historical V7.5 counterpart

The [V7.5 contract](qwen38_v75_correspondence.md) and its explicit
`make_v75_backend` entry reproduce the previous multi-slot experiments and
their checkpoints. The implementation history below refers to those runs.

The Paper 2 reference code supplies a reusable native adapter; the mcore
calling convention was taken from the reviewed cached
`mcore_bridge.model.gpt_model.GPTModel.forward` and reference runtime-preflight
sources. The [loaded-model binding](../src/looped_delta_ngram/train/qwen38/model_binding.py)
follows that public keyword/label interface. The
[native integration receipt](validation/qwen38_native_fusion_retention_review.json)
records the reference revision and source hashes, including the adapter/native
modules, runtime preflight/staged schedule and cached mcore GPT/Qwen sources.
Reusing the adapter and checking that interface does not import the
old global lazy decay or patch-target writer: this package retains its declared
complete-row native EMA, zero-base unigram EMA and independent kappa exposure
logic. Copying the old trainer would change those training semantics.

## Implementation status

The training implementation is the package
[`looped_delta_ngram.train.qwen38`](../src/looped_delta_ngram/train/qwen38).
It contains executable training components with CPU forward/backward and
optimizer comparisons. It is **not yet a complete Qwen3.8 training launcher**.
No full-model training, H200 benchmark, quality result or speedup is claimed.
The [remaining implementation checklist](#remaining-full-model-integration)
covers actual weights loading, the formal fusion and training recipe,
distributed runtime, real corpus/prior calibration, frozen data and retention
curriculum, generation, expert codes and full-model evaluation. Writer/budget
integration, physical-bucket prior artifacts, candidate unigram fusion,
loaded-model callbacks, bounded reader backward, deterministic QA/raw and
long-retention streams, completed-update resume and drift-gated selection have
executable components; their CPU evidence is not full-model acceptance.

| Component | Implemented behavior |
| --- | --- |
| [Causal update scheduler](../src/looped_delta_ngram/train/qwen38/schedule.py) | One logical update at a time; independent trajectory owners; parallel ready waves; source encoding without gradients; differentiable writes and query loss |
| [Active-row banks](../src/looped_delta_ngram/train/qwen38/state.py) | Functional FP32 tensors indexed by `(owner,row)`; separate widths; same-block event means; complete-row EMA and explicitly separate zero-base corrected EMA |
| [Second-layer bank state](../src/looped_delta_ngram/train/qwen38/memory.py) | Native 160-dimensional rows retain their frozen base; the new 2560-dimensional unigram bank has an enforced zero base and zero empty read; explicit candidate fusion is a separate module |
| [Two-bank writer](../src/looped_delta_ngram/train/qwen38/writer.py) | Complete native targets, zero-base unigram targets and trainable scores; explicit feature/hidden widths, initialization and cap policy; optional source-context feature producer |
| [Online integration](../src/looped_delta_ngram/train/qwen38/online.py) | Per-owner writer events through EMA, score aggregation, exposure correction, full-population budget, masks and physical pruning; query payload carries both deltas and both masks |
| [Multi-tensor adjoint](../src/looped_delta_ngram/train/qwen38/adjoint.py) | Direct, retained-graph adjoint and bounded-query streaming recipes; query leaves/cotangents for all supplied fields; one final writer-history backward with direct reader gradients retained |
| [Native base-row capture](../src/looped_delta_ngram/train/qwen38/native_capture.py) | Scoped observation at the native lookup boundary for complete effective T0 rows; explicit source write mask; unchanged delegated overlay result |
| [Native source/read bridge](../src/looped_delta_ngram/train/qwen38/native_bridge.py) | Genuine reference `BatchMemoryState` snapshots of native m*delta, explicit owner translation and detached source capture at the pre-LM-head boundary; no unigram model fusion |
| [Native training backend](../src/looped_delta_ngram/train/qwen38/backend.py) | Single-process serial lanes; separate framing masks, new-token writes and read-only history; preserves lazy prior lookup and validates artifact identity, native layout, vocabulary, framing and 128-token write-block contract |
| [Corpus frequency priors](../src/looped_delta_ngram/train/qwen38/array_priors.py) | Per-real-block physical-row/token DF unions; bounded external merge, four sorted mmap arrays, batch lookup and content-bound identity; legacy dictionary/JSON fixtures capped at 100,000 addresses |
| [Candidate unigram fusion](../src/looped_delta_ngram/train/qwen38/fusion.py) | Independent zero-base branch at second-layer PLE output after its convolution; explicit broadcast or bias-free 2560-to-10240 projection, four stream gates, initialization and accumulation precision; no formal default |
| [Loaded-model binding](../src/looped_delta_ngram/train/qwen38/model_binding.py) | Audited mcore keyword/label calls on an already loaded frozen eval model; exact global layer-number-2 PLE discovery, scoped fusion and native unreduced CE; rejects distributed, packed and recomputed execution |
| [Frozen tokenized stream](../src/looped_delta_ngram/train/qwen38/data.py) | Content/order and recipe identities; four QA updates with four independent owners each, then one single-article raw update; deterministic order/shuffle, stop/cycle and peek/commit cursor |
| [Long retention stream](../src/looped_delta_ngram/train/qwen38/retention.py) | Explicit multi-task writes and current/old-task queries in one owner within one update; reference/observation alignment, content-bound curriculum and deterministic resumable plan order; memory resets between updates |
| [Local training session](../src/looped_delta_ngram/train/qwen38/runner.py) | Fresh backend and owner memory per update, explicit backward mode, detached step summaries, cursor commit after success and restore required after failure |
| [Completed-update checkpoints](../src/looped_delta_ngram/train/qwen38/checkpoint.py) | Immutable atomic module/optimizer/RNG/cursor/manifest bundles; validate before restore and roll back application failure; no active trajectory graphs, scheduler, AMP scaler or custom native cache state |
| [Block budget controller](../src/looped_delta_ngram/train/qwen38/controller.py) | Independent exposure history, kappa-corrected frequencies and differentiable per-block masks; verified warm active-set solve with cold fallback; one shared train/inference API |
| [Representation drift](../src/looped_delta_ngram/train/qwen38/drift.py) | Explicit layer/head hooks, last non-padding prompt position, fixed cohort references, pooled relative RMS and preregistered complete hard-bound checks |
| [Evaluation handoff](../src/looped_delta_ngram/train/qwen38/evaluation.py) | Immutable checkpoint/results and numerical repeat records; persistent required-drift mode validates evidence before result publication and again before selection; concrete native evaluation data/executor still pending |

CPU tests compare serial versus wave execution, full autograd versus the
multi-tensor adjoint, and continuation versus checkpoint restoration of a
small interface model. These tests validate the training components; they do
not validate the distributed Qwen3.8 forward or full-model unigram fusion.
The original adjoint tests use toy masks, codes and occurrence tensors. The
integrated writer/state tests now produce scores and differentiable masks and
carry their gradients through queries. Native bridge tests use the optional
reference adapter/state classes. Native occurrence-slot retrieval is now
connected; frozen MoE router-code extraction is implemented, with real-model capture sites and native calibration still pending. Local continuation covers the frozen tokenized
cursor and complete module/optimizer/CPU-RNG boundary through the actual
writer/EMA/budget components. It does not establish full-model or per-rank
native runtime continuation, concrete data preparation, or CUDA RNG parity.

The [combined native training test](../tests/test_qwen38_native_training_stack.py)
now joins prior collection and reload, the real optional reference adapter,
the loaded-model binding, candidate fusion, both writer banks, the retention
stream and session checkpoint/resume. Its frozen `TinyMcore` fixture preserves
the audited interfaces, not the full model. Both native/unigram target and
score branches, feature pooling and fusion gates learn while the frozen base
stays unchanged. Resuming a completed long update reproduces the next update's
summary, add-on parameters, Adam state and CPU RNG exactly in this fixture.
Only add-ons are stored in that checkpoint; actual pretrained weights remain
an external, identity-bound dependency. This is component integration evidence,
not measured full-model training, a formal prior/curriculum or GPU validation.

Initial verification on 2026-11-12, before the 8B V7.5 publication:
`python -m pytest -q` passed **496 tests**,
including all four optional native adapter/split-precision CPU boundary checks.
Those four tests skip when the separate `delta_ngram` reference package is
not installed. At that initial revision, the Looped training package itself
did not import or require that reference package. The later native bridge
loads it lazily when used; pure training components remain independent.
No full Qwen3.8 model was loaded or GPU run launched.
The later combined repository check is recorded in the
[V7.5 publication receipt](validation/v75_publication.json).
After the optimizer/queue review below, the combined offline CPU suite passed
**900 tests**, with one optional local 0.6B tokenizer test skipped. Managed
direct/adjoint parity includes gradients, clipping and Adam state for QA/raw
updates; queue coverage includes concurrent first publication, numeric repeats
and restart. The 160/2560-width lookup microbenchmark also passed a CPU harness
check. See the [review receipt](validation/qwen38_training_review.json).

After the block-budget and isolated 8B diagnostic additions, the combined
offline CPU suite passed **1096 tests**, with the same optional tokenizer
test skipped. All 84 frozen V7.5 imported source hashes still match. The
[budget/diagnostic receipt](validation/qwen38_budget_v75_kappa_review.json)
records this later component check; no GPU or full-model evaluation was run.

The subsequent writer/online, native-bridge, streaming-backward and drift-gate
work passed the combined offline CPU suite: **1211 tests passed, 1 skipped**.
All 84 frozen V7.5 imported source hashes still match. The
[training-path receipt](validation/qwen38_training_path_review.json) records
the exact source hashes, checks and remaining limitations. The historical
receipts above describe their original revisions. No GPU training or
evaluation run was launched.

The later local native backend, tokenized stream and checkpoint/session work
passed **1359 tests, 1 skipped** in the combined offline CPU suite. In the
tiny reference-adapter fixture, saving after four four-owner QA updates and
restoring into the next raw/QA updates reproduces the continuous run exactly
through summaries, module parameters, Adam state, cursor and CPU RNG. All 84
frozen V7.5 imported source hashes still match. See the
[backend/resume receipt](validation/qwen38_backend_resume_review.json) for
source identities and limits; full-model and CUDA continuation remain untested.

The native model binding, candidate unigram fusion, sparse prior artifact and
retention curriculum integration then passed **1566 tests, 1 skipped** in the
combined offline CPU suite. A tiny frozen mcore-shaped model with the actual
optional native adapter connects all four additions through writer learning
and exact completed-update resume. All 84 frozen V7.5 source hashes still match.
The [native integration receipt](validation/qwen38_native_fusion_retention_review.json)
records the tested source hashes and the Paper 2/native source references.
No complete model, actual corpus pass or GPU run was performed.

The preceding native-width and scaling revision is recorded separately in the
[width/scaling review](validation/qwen38_native_widths_scaling_review.json).
It covers full-width 256/2560 direct/streaming and resume parity, native state
caps, factorized head projections, batch/cached priors, immutable exposure
arrays, typed checkpoints and external corpus-prior construction. Its CPU
parameter/row census and synthetic million-address checks are described in
[the scaling contract](qwen38_v75_correspondence.md#scaling-changes-and-measured-boundaries).
Earlier receipts retain their historical source identities and results.

The earlier fresh compact-bypass revision passed **1893 tests, 1 skipped**
in the complete offline CPU suite. The skip is the optional unavailable local
Qwen tokenizer. The [compact-bypass receipt](validation/qwen38_compact_bypass_review.json)
records zero-scalar parity, trainable scalar and MLP gradients, shared capped
score/EMA/occurrence targets, direct/streaming parity, exact checkpoint
continuation, cross-variant rejection and the 10,269,389-parameter census.
All 84 frozen V7.5 source hashes still match. This is CPU component and
tiny-backbone integration evidence; no full-model GPU training was started.

## Training semantics that must remain explicit

The [v6 null-readout review](validation/qwen38_v6_null_readout_review.json)
records 564 distinct passing targeted CPU tests for the current method,
including native-shaped integration, metadata-only null statistics, source
read preservation, exact resume and budget-boundary checks. The separate
[QA postprocessing review](validation/memory_qa_policy_review_20261114.json)
records 101 tests and the 27,520-row V7.5 scoring audit. Neither is a completed
full-model trial or formal training run.

### Logical update and causal boundaries

- A QA update contains the same four independently initialized question
  trajectories as the frozen input stream. Two questions about one `world_id`
  still receive different logical owners and fresh initial state. The current
  reference scheduler executes their writes separately. World identity alone
  does not authorize sharing a stateful trajectory.
- Sum the actual target-token losses, then divide once by the total target
  count of that optimizer update. Do not average per-world means.
- The existing four-QA/one-raw ratio is a ratio of optimizer updates. It does
  not combine those five updates into one gradient step or change their weights.
- Within a trajectory, source blocks remain causal. The memory-aware encoder
  reads the pre-write state. Its observation is detached, but the original
  writer history is not detached or truncated.
- `make_raw_trajectory` handles one article. With 2,048 tokens it produces
  1,536 supervised targets and twelve 128-token writes: first-block warmup,
  score before subsequent writes, and no write after the final scored block.
  A dataset adapter must preserve article boundaries rather than concatenate
  articles through this helper.

Identical source prefixes can share an immutable writer graph in principle.
For deterministic `S = F_theta(source, initial_state)`, differentiating
`L1(S) + L2(S)` gives the same writer gradient as two identical executions of
`F_theta`; the two query cotangents add before the writer VJP. Preserve both
questions and their target-token denominator. This is computation reuse, not
combining their losses into one question or carrying one question's writes into
another. Fork state before any question-dependent mutation, pruning or write.

Such reuse requires equal initial state, tokenized/framed source blocks,
context, source masks, model/writer parameters and precision, plus matching
stochastic execution. Even identical text can produce different MoE features
under a different batch layout. Reusing one realization changes the realized
update and gradient correlations if the reference sampled independent
realizations. With unchanged marginals, the expected sum of losses can still
agree; that does not make the sampled optimizer trajectories identical.
The reference scheduler therefore has no implicit `world_id` cache. A future
shared-prefix backend must bind these conditions and validate losses, writer
and reader gradients, optimizer state and owner isolation before enabling reuse.

Memory-aware source encoding still serializes the writes of each trajectory.
The four-question QA update exposes at most four trajectory lanes; a one-article
raw update exposes one. This limits available inter-trajectory parallelism,
not a measured end-to-end speedup. Kernel utilization, reader batching, source
reuse and serial costs also affect elapsed time. Never batch across optimizer
boundaries merely to fill more lanes.

The plan carries **unframed new source tokens**. A model adapter must explicitly
bind source framing, readable context, write masks and feature cropping.
V7.5 adds a fixed encoding template that is not addressed or written. The old
native trainer instead uses a readable historical prefix and a different new
block size. Changing between them is a protocol change, not batching alone.
The 128-token raw query prefix is another, separate context.

`QueryBlock` uses ordinary causal LM labels aligned to the input, with
`labels[0] = -100`. It counts unmasked labels after position zero. The native
runtime's pre-shifted-label interface must convert exactly once; a double
shift would train on a different target. `QueryBlock.pre_shifted()` returns
`input_ids[:-1]` and `labels[1:]`, removing the final unscored input token.
Padding and zero-work collective lanes still belong to the native adapter.

### Row widths, priors and the update rule

The actual Qwen3.8 token input/output embedding matrices are `[248320,2560]`.
Direct embedding compatibility therefore fixes the new unigram row width at
**2560**. Native bigram/trigram lookup remains sixteen **160**-dimensional heads.
These are separate banks and read interfaces; a unigram cannot become a
seventeenth head of the frozen native concatenation.

At the second-layer memory boundary the pretrained model has only the native
bigram/trigram tables. The newly added unigram branch starts from **zero**;
neither input embedding E nor output embedding U is its base table. They may
be writer features, which does not authorize reinjecting E into the model.
`Qwen38TrainingMemory` enforces these distinct priors: native deltas start at
zero, and an empty unigram read is exactly zero. A nonzero unigram base is
rejected. Width compatibility alone does not select its fusion point or reader.

For a pretrained complete-row target, the explicit update is

\[
\Delta_j^+ = .99\Delta_j + .01(\overline{\widehat T}_j-T_j^0),
\qquad T_j=T_j^0+\Delta_j.
\]

The main V7.5 counterpart parameterizes the complete target as
`T_hat = T0 + f`, with the final native output weight and bias initialized
exactly to zero. The score's complete-row error is still
`T_hat - (T0 + delta)`, and the EMA above is unchanged. Starting with empty
native memory, f=0 gives zero mixed and occurrence residuals on first and
repeated writes. In the v5 main method the unigram target output layer also
starts exactly at zero, as does its direct scalar, so its first-write weight
one does not introduce random memory. Zero memory contribution does not prove
bitwise identity to a different full-model numerical path.
See the [v4 native initialization review](validation/qwen38_native_zero_init_review.json)
and the [v5 two-bank/precision review](validation/qwen38_read_precision_zero_init_review.json)
for their respective component, gradient and checkpoint validation.

Events addressing the same `(owner,row)` within the current block are averaged
before one update and one count increment. Untouched rows stay unchanged in
this row-local implementation. It does not also apply the old native global
lazy decay. The latter followed by learned-beta D1 is a different recurrence.

The zero-base bias-corrected update remains an explicitly different mode:

\[
w_n=\frac{1-\alpha}{1-\alpha^n},\qquad
\Delta_n=(1-w_n)\Delta_{n-1}+w_n\overline v_n.
\]

It rejects nonzero base rows. In particular, its first-write weight one must
not silently replace the .01 first update of a pretrained full row. A stored
T0 snapshot validates consistency for active rows; it is not a copy of the
entire native table. Physical pruning removes online state and counts only.

The unigram bank uses the zero-base bias-corrected mode; the native bank uses
the complete-row mode. These rules preserve the declared empty-state priors,
but a full-model empty-memory identity check must also cover the reader and
precision path. In particular, changing native PLE arithmetic to FP32 is not
automatically identical to the original empty-memory forward.

Both rules can be expressed as a normalized, exponentially discounted sum:

\[
Z_n=\alpha Z_{n-1}+1,\qquad
A_n=\alpha A_{n-1}+\overline{\widehat T}_n,\qquad T_n=A_n/Z_n.
\]

For the native bank, set `Z_0 = 1/(1-alpha) = 100` and `A_0 = Z_0*T0`.
Then `Z_n = 100` and the new target always has weight .01. The old prior's
remaining mass is `100*alpha**n`: this is a *discounted* prior, not 100
undiscounted observations in an ordinary running mean. For the zero-base
unigram bank, `Z_0 = A_0 = 0`, giving the corrected weights above and a first
write weight of one. Actual row counts still count arrived write blocks only;
the native prior does not add 100 to stored counts.

The drift claim depends on what is held fixed. For a constant native target
offset `d = target - T0`,

\[
\Delta_n=(1-\alpha^n)d,\qquad
\frac{\|\Delta_n\|}{\|\Delta_1\|}
=\frac{1-\alpha^n}{1-\alpha}\quad(d\ne0).
\]

At alpha .99 this ratio is about 63.4 after 100 writes, 95.1 after 300, and
approaches 100. It is a ratio to the *first patch*, not to the target offset;
the patch remains bounded by that constant target offset. Producing a specified
first patch requires a 100-times-larger target offset, but the update rule does
not itself require every target to have that scale. Varying directions or
state-dependent targets need a separate bound.

If every native target offset has norm at most C, the recurrence guarantees
`norm(delta_n) <= (1-alpha**n)*C`; the first patch is at most .01*C. Bounding
the absolute complete target instead gives a bound involving `norm(T0)` too.
For bounded zero-base targets, the unigram state is a convex combination and
has norm at most C. A raw-state cap is another policy and changes the recurrence.
A mask in [0,1] alone does not establish an absolute drift bound for unbounded
rows. A budget solver must explicitly constrain a quantity such as the weighted
norm of `m*delta` if that is the intended read-drift guarantee. Cap placement and
budget units remain choices to fix before full-model integration. A bound on
row/read perturbations alone does not bound downstream hidden states or NLL;
that also needs the readout mapping and model-sensitivity assumptions or data.

Before a full-model run, specify cap placement, writer output initialization,
and per-bank writer feature/width choices. The main method now explicitly
zeros both final target output layers and the enabled unigram direct scalar,
while retaining initialized hidden and score layers. Output layers and the
scalar can learn from the first update when their loss gradients are nonzero;
upstream target layers acquire value-path gradients after their output layer
moves. See [the capacity analysis](writer_design/README.md).
Parameterizations and checkpoint identities must match; an old writer cannot
be reinterpreted merely by changing a flag.

### Implemented writer, online state and native bridge

[`TwoBankWriter`](../src/looped_delta_ngram/train/qwen38/writer.py) now emits
native complete-row targets (main method: `T0 + f`), zero-base unigram targets and one raw score per
event. It has no learned EMA/beta output. `BankWriterConfig` requires target
and score hidden widths, output initialization scales, score bias and cap
mode; the writer also requires feature width, native head-embedding width
and vocabulary size. This makes the architecture reviewable without silently
selecting a final 3.8 recipe or migrating a patch-target checkpoint.

The native output width is 160 and the unigram output width is 2560. Shared
token feature projections are computed before gathering native head events.
The score receives the detached old complete row, the differentiable
target-minus-old difference and log1p of the EMA write count. The target path
therefore still receives score-to-q-to-mask gradients. A selected cap requires
fixed positive per-event cap values. Native targets support `none`,
`complete_target` or `residual_target`; the zero-base unigram supports `none`
or `complete_target`. These target policies do not establish a downstream
representation bound. The separate `StateCapPolicy` now optionally projects
post-EMA state and stored occurrence residuals; it does not replace a target
cap. See the correspondence contract for the exact per-bank bounds.

`SourceContextFeatures` is an optional historical native feature recipe:
detached current H, a masked right-window mean and a learned block-attention
pool, concatenated to 3D. Pool parameters remain trainable. Its readable mask
must contain arrived source positions only. This remains a historical fixture
helper. The main `V75SourceFeatures` path supplies H/R4/p_forward/p_backward
using actual source attention and a native calibration; `V75SourceObserver`
also supplies frozen E/U-next observations to the two-bank writer.

[`OnlineMemory.apply_block`](../src/looped_delta_ngram/train/qwen38/online.py)
connects writer events to both EMA rules, averages same-block scores by
`(owner,row)`, updates independent exposures, solves over the full current
candidate population and prunes zero-mask rows. Delta, EMA counts, scores and
masks remain aligned; statistical exposures survive deletion. `OnlinePolicy`
requires an explicit partition of the native and unigram banks into named
budget populations with explicit B values. A shared budget and separate bank
budgets are supported choices, not a selected allocation. Each owner's
populations share that owner's actual block clock. Prior maps must match the
bound frequency identity and cover all candidates; the real corpus artifact
still has to be constructed and verified.

For queries, `reader_payload()` supplies native delta/mask and unigram
delta/mask tensors to the adjoint bridge. `reader_view(ticket.reader_payload)` binds
query leaves without replacing source/writer history; direct views use the
original tensors. Scores affect reads through m. In `v75_slots` mode, both
banks' mixed codes, pending/public occurrence values and codes join this
payload. Query hidden and gate parameters retain their direct reader paths.

[`build_native_read_batch`](../src/looped_delta_ngram/train/qwen38/native_bridge.py)
packs only requested owners into the reference implementation's genuine
`SparseMemoryState`/`BatchMemoryState`. It exports native m*delta and preserves
the external-to-local owner mapping, including reordered/repeated query lanes.
Native physical IDs come from the observed lookup (`global ID + 1`, zero is
padding); the bridge does not rehash tokens or copy T0 into its patch values.
A differentiable query snapshot preserves delta and mask gradients. A detached
source snapshot is a separate read copy and never replaces writer state.

`NativeSourceEncoder.encode` runs the existing native adapter under no_grad
against the pre-write native state, collects complete T0 and stops at the
actual output layer's `[T,B,2560]` input before computing vocabulary logits.
It returns source hidden features, read/write masks, physical rows and both
owner namespaces; `writer_base()` restores external owner labels for the
writer. The model callback still owns actual framing, padding and collective
participation. This bridge covers the native bank only: it neither injects
the unigram branch nor supplies a complete distributed model/data backend.
The reference package is imported lazily for these native snapshots; pure
writer, state, scheduling and drift components do not require it.

An integrated CPU path test uses the actual reference adapter's host/device
lookup variants with a small PLE-boundary fixture: source capture feeds the
feature producer and writer, a binding budget produces masks, and the next
source block reads the previous native state. A native query plus a separate unigram
read returns nonzero gradients to earlier write history, both target/score
branches and the learned pool. The source LM-head body is not executed. This
connects the component interfaces; the fixture is not the full Qwen3.8 model,
and its separate unigram read does not implement model-side fusion.

### Concrete single-process native backend

[`NativeTrainingBackend`](../src/looped_delta_ngram/train/qwen38/backend.py)
connects the adapter, source capture, feature producer, two-bank writer,
online budgets and query loss to the scheduler. It requires
`execution_topology="single_process"` and executes each source/query lane
serially. Ready waves describe independent work; this backend does not provide
native batched kernels, EP/TP/PP/SP collectives or distributed loss reduction.

`SourceFraming` explicitly supplies template prefix/suffix tokens, a bounded
history length and whether features may use history. A source frame is
`prefix + previous source history + new tokens + suffix`. Its masks have
different jobs:

| Frame field | Source behavior |
| --- | --- |
| `attention_mask` | All positions in the unpadded lane, including templates, are visible to the model under its causal attention rules. |
| `address_mask` | Memory reads address history and new source tokens; templates are excluded from both native and unigram addressing. |
| `write_mask` | Only new source tokens produce write events and exposures. History and templates are never rewritten. |
| `feature_mask` | New tokens only, or history plus new tokens when `features_include_history=True`; templates remain excluded. This does not enlarge the write mask. |

`attention_mask` uses token validity (`True` means present). The callback must
translate this to the native model's causal or blocked-mask convention; it
must not assume that a native boolean attention mask uses the same meaning.

History contains only already-arrived source tokens from that owner, with the
declared bounded suffix retained after a write. Query prompts and targets do
not enter source history. Source encoding reads both pre-write banks under
`no_grad` and stops at the bound LM-head input. Feature production and writer
updates then run with gradients, preserving earlier writer history. Template
tokens, history and the raw query prefix are separate protocol choices; these
interfaces do not select their real token IDs or lengths.

The required callbacks are `source_forward(frame, unigram_read)` and
`query_forward(frame, unigram_read)`. They run inside the native adapter and
must not recursively call it. The source callback must reach the bound output
layer so the encoder can capture its input without executing the head body.
Both receive a token-addressed, masked, zero-base unigram contribution of
shape `[1,T,2560]`; the binding must consume it at an explicitly chosen fusion
point, identified by `fusion_identity`. `Qwen38ModelBinding` and the candidate
fusion module now provide one explicit binding path described below. The
backend does not select its configuration or load model weights. Callbacks must honor
the frame masks and cannot mutate inputs, write memory, backward, normalize
by the update or retain reader graphs/caches for later calls.

Queries are read-only. The backend calls `QueryBlock.pre_shifted()` once and
passes aligned prediction inputs and target labels to the query callback.
The callback returns finite, unreduced `[1,T]` token cross-entropies with no
further shift. The backend sums unmasked targets; the optimizer helper divides
once by the complete update target count. `pre_shifted_token_losses` provides
this CE conversion for full-vocabulary logits with an explicit batch/sequence
layout. Vocabulary-sharded logits require a native CE callback; the helper
does not implement tensor-parallel loss accounting.

### Candidate PLE-output fusion and loaded-model binding

[`UnigramResidualFusion`](../src/looped_delta_ngram/train/qwen38/fusion.py)
implements an independent branch at the native second-layer PLE output. The
original PLE has already completed its projection, gates and convolution.
The new branch bypasses that convolution and is added before the outer
four-stream residual addition and attention HC. The native PLE, T0 lookup
tables and convolution remain unchanged; no embedding table is reinjected as
a unigram prior.

`UnigramFusionConfig` requires every choice. `projection="broadcast"` expands
the zero-base 2560-dimensional read into four streams without a projection
matrix; `projection="linear"` uses a full 2560-to-10240 projection with no bias
and a required positive initialization standard deviation. Four explicit
initial gate values select either fixed gates or trainable sigmoid gates.
Sigmoid initialization must lie strictly between zero and one; fixed zero
gates intentionally suppress their streams' writer gradients. The projection
and learned gates remain FP32. `accumulation="native"` casts the branch before
the final add, while `"float32"` adds in FP32 and casts back to the native output
dtype. Outer autocast does not silently replace this declared branch precision.
The generic configurations differ in capacity, computation and arithmetic.
The v6 counterpart explicitly selects broadcast with fixed unit fusion
gates and gamma-free slot/null routing; full-model empty-memory
identity still requires measurement.

`ScopedUnigramFusion` installs a temporary hook after the reference adapter's
existing PLE exit hook, preserving its native boundary checks. The bound PLE
must execute exactly once. Source head-stop exceptions and other failures
remove the hook; nested/concurrent calls and activation replay after the scope
are unsupported. Source reads use the branch under `no_grad`; query execution
retains the add-on gradients.

[`discover_qwen38_modules`](../src/looped_delta_ngram/train/qwen38/model_binding.py)
locates the transparent wrapped language model, its output layer and the
single PLE whose global, one-based `layer_number` is exactly 2. It does not
assume a decoder list index. `Qwen38ModelBinding` requires the supplied complete
model and all submodules to already be frozen and in evaluation mode, checks
these conditions on calls, and owns no checkpointed backbone wrapper. Keep the
trainable writer, feature producer and fusion in a separate add-on module;
their optimizer/checkpoint ownership stays explicit.

The binding invokes the reviewed public mcore `forward` keywords
`input_ids`, `position_ids`, `attention_mask` and `labels`. It accepts one
unpadded, unpacked lane, starts positions at zero and constructs a causal
boolean `[1,1,T,T]` mask where true means blocked. Source calls pass
`labels=None` and stop before the LM-head body through the source encoder.
Queries pass the backend's already-shifted labels, including `-100`, unchanged
to native per-token CE. Ignored positions are zeroed afterward; the binding
neither shifts labels again nor reduces/renormalizes the scored token losses.

The supported configuration is TP1/PP1/CP1/EP1 with sequence parallelism
disabled and complete pre/post-processing. Distributed configurations,
pipeline model lists, activation recomputation/checkpointing, packed or
padding-free sequences, CUDA graphs and MTP are rejected. No inference/KV
cache is passed. This provides callbacks for an already loaded compatible
model; weight loading, runtime initialization, adapter construction, actual
full-model precision/calibration and a distributed launcher remain outside
the binding. The cached interface review and CPU fixture do not prove that an
arbitrary installed mcore revision or real checkpoint has been validated.

### Frozen tokenized stream and completed-update resume

[`FrozenTokenizedData`](../src/looped_delta_ngram/train/qwen38/data.py) copies
QA records and raw articles into immutable token tuples. Its SHA256 binds
record contents, identities and order. It neither tokenizes text nor chooses
framing, splits or a corpus. `StreamRecipe` separately binds the seed, order,
exhaustion policy and raw query prefix. The actual tokenizer revision, dataset
artifacts, framing, priors, probes and calibration still need to be frozen in
the run contract.

`TokenizedUpdateStream` emits four QA optimizer updates, each with four
independent owners, followed by one raw update from one article. Repeated
world IDs and repeated records never share owners or online memory. Source
block and article boundaries are preserved. `order="fixed"` preserves input
order; `order="shuffle_each_epoch"` uses a dataset/seed/pool/epoch-bound SHA256
permutation, without consuming Python, NumPy or Torch global RNG. QA and raw
have independent epoch clocks. `exhaustion="stop"` stops before the first
prescribed update lacking a complete batch; it does not emit a partial QA
batch or skip to the other kind. `exhaustion="cycle"` wraps each pool, including
within a QA batch, while assigning fresh owners to repeated records.

Repeated `peek()` returns the same pending immutable plan without advancing
the cursor. `commit()` consumes exactly that plan after successful execution.
`state_dict()` records the committed `completed_updates` boundary, dataset and
recipe identities, and both pool cursors. Restoring validates these identities
and cursor consistency; an uncommitted peek is recreated as the same next
plan. A successful zero-gradient update advances the stream even though Adam
does not step.

[`TrainingSession`](../src/looped_delta_ngram/train/qwen38/runner.py) combines
the stream and optimizer helper. It calls `backend_factory(bridge)` for a fresh
backend on every update; direct mode supplies `None`, while adjoint/streaming
modes supply their one registered bridge. All trainable parameters must belong
to the supplied module and appear exactly once in its optimizer. The module
must include every trainable writer, feature and reader/fusion component.
The caller also supplies a nonempty model/runtime/recipe manifest; the session
adds dataset, stream, backward, clipping, topology and CUDA-RNG identities.
Construction requires a fresh stream; resume uses the complete checkpoint.

The trial and formal run use the same unified numeric log contract below.
`StepSummary.memory_diagnostics` replaces the earlier separate parameter/null
log fields. `dataclasses.asdict(summary)` serializes it once. The old
`writer_parameter_diagnostics` and `null_routing_statistics` attributes remain
read-only compatibility views, not additional serialized fields. These
observations define no acceptance thresholds, automatic stops or training
decisions. They do not change the checkpoint method or training recipe.

| Observation | Scope and definition |
| --- | --- |
| Budget scores | `budget_scores`: every source block, owner and budget population; mean, population standard deviation (`correction=0`), minimum and maximum of raw z entering the actual solve. Includes retained old rows and new row-averaged scores before pruning. This is z, not shifted z-prime, raw per-event scores or surviving-only scores. |
| Native write scale | `native_write`: median, linear-interpolated p95 and maximum of the same-address/block mean complete target minus T0, divided by `c * norm(T0)`, before EMA/projection. Split by updated row count 1 and >=2. Counts are row write-block counts; pruning and recreation starts at 1. Zero-radius samples are counted separately and never divided by an epsilon. |
| State projection | `projection`: native/unigram, mixed/occurrence separately; strict pre-projection `norm > radius` numerator and update denominator. The occurrence denominator counts each new aggregate once, not both stored slots. Unigram's disabled state cap records zero triggers for actual writes; its smooth target cap is a different operation. |
| Four-slot routing | `routing[bank]`: mixed/old/new/null counts and ratios, overall and by selected address write count 1, 2-5 and >5. Count 0 has its own bucket. Expert fallback uses the donor address's count. Null also has explicit memory/unknown/common question groups, plus raw/unclassified groups. |
| Read contribution | `routing[bank]["read_contribution"]`: median and p95 of every valid query read's norm of the selected masked residual. Includes null/miss zeros and existing native receiver-cap effects after expert fallback, before frozen native projection or unigram fusion. No T0 and no second mask multiplication. Native counts each 160-wide head separately; unigram counts each 2560-wide row. |
| Parameters | `parameters`: native/unigram successor-projection full-weight L2/Frobenius norms, signed `unigram_direct_g`, and native/unigram b_null. Unavailable paths are omitted. |

All rates and quantiles pool the actual observations within one successful
optimizer update; they do not average block-level quantiles. Budget score
summaries retain each block separately. Statistics retain no autograd graph
or GPU tensors. Empty groups keep numeric counts and omit undefined derived
statistics in the serialized log. Valid address-masked query positions include
prompt and teacher-forced target-prefix positions. Sources, padding and
backward replay are excluded from routing/contribution observations. Each
update has a fresh accumulator, including persistent-memory TBPTT sessions;
TBPTT still preserves the underlying row write counts. Failed updates return
no successful summary.

`session.initial_diagnostics` is a frozen construction-time parameter snapshot
for the startup record. Parameters in each StepSummary are post-update.
`writer_parameter_diagnostics(addons)` remains available for an explicit
parameter snapshot, including after restoring a checkpoint. Set
`TokenizedQA.question_kind` or the retention/query equivalent explicitly to
memory, unknown (absent is normalized), or common. These annotations only
group observations; they never enter routing or prediction. Instrumentation
being available does not imply that a full-model trial has been run.
The [unified-log validation receipt](validation/qwen38_unified_logs_review_20261114.json)
records regression coverage and the precise collection contract.

The following composition assumes the caller has already bound the model,
optimizer, immutable token records and every required native callback. It is
an API sketch, not a model-loading entrypoint or a selected training recipe:

```python
from looped_delta_ngram.train.qwen38.backend import NativeTrainingBackend
from looped_delta_ngram.train.qwen38.data import FrozenTokenizedData, TokenizedUpdateStream
from looped_delta_ngram.train.qwen38.runner import TrainingSession

data = FrozenTokenizedData(qa=qa_records, raw=raw_articles)
stream = TokenizedUpdateStream(data, frozen_stream_recipe)
session = TrainingSession(
    module, optimizer, stream,
    backend_factory=lambda bridge: NativeTrainingBackend(
        **native_bindings, execution_topology="single_process", bridge=bridge),
    manifest=run_manifest,
    backward_mode="streaming", query_batch_size=1,
    clip_norm=declared_clip_norm, include_cuda_rng=False,
)
# Startup numeric record: session.initial_diagnostics
summary = session.step()
# Per-update record: dataclasses.asdict(summary)["memory_diagnostics"]
session.save("checkpoints/update-1.pt")  # The destination must be new.
# A new session with matching bindings starts with a fresh stream, then:
# resumed_session.restore("checkpoints/update-1.pt")
```

Here `native_bindings` supplies the adapter/output layer, writer, feature
producer, online policy, prior probabilities and identity, `SourceFraming`,
both forward callbacks, fusion identity and any required caps provider.
Keep their declared identities in `run_manifest`; a matching hash does not
create or validate the actual model/data/calibration artifacts.

[`save_checkpoint` and `restore_checkpoint`](../src/looped_delta_ngram/train/qwen38/checkpoint.py)
operate only at idle, successful completed-update boundaries. The immutable,
atomically published bundle stores module parameters/persistent buffers,
optimizer state, each submodule's train/eval flag, Python/NumPy/Torch CPU RNG,
committed data cursor, manifest and structural identities. Loading uses
`weights_only=True` and validates module topology, optimizer membership/order/
options structure and cursor before applying state. Adam/AdamW slots and SGD
momentum receive shape, dtype, finite-value and applicable step validation;
other optimizers have structural checks without slot-semantic validation.
Canonical metadata and tensor-byte SHA256 detects accidental content damage;
it is not an authenticated signature. A failed application rolls back module,
optimizer, gradients, train/eval modes and RNG; successful restore clears
gradients. Existing checkpoint paths are never overwritten. Callers must
serialize save/restore against other module/optimizer access, and any custom
cursor validator must be pure.

This original `TrainingSession` keeps no active trajectory, reader ticket,
writer graph or pending operation in checkpoints. Each update starts with empty owner memory;
there is no mid-trajectory resume. CUDA RNG capture/restore is explicit opt-in
and has not been validated on CUDA. Scheduler state, AMP scalers and custom
native/runtime caches are unsupported; restoring an optimizer's saved learning
rate does not restore a scheduler. Bindings must use stateless forwards with
respect to such external caches.

A failed update leaves the session unusable for another step or save until a
successful checkpoint restore. It may already have consumed RNG or partially
changed optimizer/runtime state, so leaving the data cursor uncommitted alone
does not make a retry equivalent. Data exhaustion before execution leaves a
clean boundary. CPU continuation checks cover the supported module/Adam/RNG/
cursor contract, not full-model execution or arbitrary external state.

### Multi-task retention within one update

[`build_retention_update`](../src/looped_delta_ngram/train/qwen38/retention.py)
builds an independent long plan from `RetentionTask`, `RetentionQuery` and
`RetentionObservation` records. Tasks write their already-tokenized source
blocks sequentially into one owner's memory. Blocks longer than 128 tokens
are split without merging source boundaries. An observation names an
`after_task_id` and an ordered list of query IDs; it can ask about that task or
earlier tasks only. The builder rejects future-task references and observation
orders that move backward through the task list. Each query input is its own
prompt plus causal targets, with no later source appended. Queries do not write
memory. Explicit repetitions each contribute their real target count to the
single update denominator.

`RetentionUpdate` returns the plan, write/query alignment and each task's own
post-write reference boundary. Query metadata identifies its task, observation,
reference and cumulative write count. These are locations for a caller's
measurement logic, not captured reference tensors or passed drift evidence.
Its manifest SHA256 binds source tokens/boundaries, queries, IDs and exact
task/observation/query order. Token provenance and the semantic task assignment
remain the dataset producer's responsibility.

`RetentionCurriculum` freezes a sequence of these independent updates and
checks each plan/alignment against its manifest. `RetentionUpdateStream`
implements the same peek/commit and committed-cursor interface as the default
tokenized stream. Its explicit `RetentionStreamRecipe(seed, order, exhaustion)`
provides fixed or SHA256-per-epoch shuffle order and stop/cycle behavior, with
no QA/raw ratio field and no global RNG consumption. The default four-QA/one-raw
stream remains separate. To select this stream for `TrainingSession`:

```python
from looped_delta_ngram.train.qwen38.retention import (
    RetentionCurriculum, RetentionStreamRecipe, RetentionUpdateStream,
)

stream = RetentionUpdateStream(
    RetentionCurriculum(tuple(frozen_retention_updates)),
    RetentionStreamRecipe(seed=declared_seed, order=declared_order,
                          exhaustion=declared_exhaustion),
)
# Pass this stream to TrainingSession with the same explicit backend contract.
```

Each selected plan is one optimizer update: earlier task writes remain in its
autograd history while later tasks arrive and old-task queries execute.
Streaming backward releases query graphs, not that writer history. The session
still creates a fresh backend and empty online memory for the next plan. A
completed-update checkpoint restores which plan comes next, together with the
supported add-on/optimizer/RNG state; it does not carry online memory between
updates or resume in the middle of a long plan. The separate
`LongStreamTrainingSession` now carries detached numerical memories across
explicit windows, with its own checkpoint schema and 4-QA/1-raw schedule.
Stream recipe schemas and data identities prevent substituting these cursors.

CPU checks cover delayed old-task gradients, direct/streaming parity, exact
session continuation and a 1,028-write-block plan/ledger with one uninterrupted
exposure clock. The last check is plan/ledger semantics without full-width
long-stream model training. Actual task content, lengths, old-task probes,
sampling curriculum and acceptance thresholds remain to be frozen and tested
on the real model; no formal retention result follows from the builder alone.

### Gradient and distributed accounting

The local `run_optimizer_update` requires an explicit backward recipe from
`qwen38.adjoint`; omitting it is an error:

1. `backward=DirectBackward()` uses the complete loss graph and forbids adjoint
   query tickets inside that update.
2. `backward=AdjointBackward(bridge)` owns a fresh `MultiTensorAdjointBridge`
   that the backend must also use. It backpropagates the normalized query
   objective, returns all registered cotangents to writer history once, and
   only then clips and steps the optimizer. The helper reports both phases.
3. `backward=StreamingAdjointBackward(bridge, query_batch_size=1)` consumes
   bounded query chunks immediately. It uses the complete update's pre-counted
   target denominator, backpropagates each chunk, accumulates its cotangents
   and releases its reader copies/graph before the next chunk or source write.
   One writer-history backward still occurs before clipping and optimizer step.

The managed scope rejects a private/wrong bridge, a pre-used bridge, cached
reader leaves from a different bridge, or a backend flushing history early.
A failed forward/backward clears this update's optimizer-parameter gradients
and releases its owned tickets without stepping. Empty targets and zero total
gradient still leave Adam momentum, weight decay and step counters unchanged.
This protects the supported bridge API; arbitrary manual `detach()` operations
inside a custom backend remain outside that contract.

Distributed callers still use the low-level `execute_update` interface and
explicitly order query backward, `backward_to_history()`, their declared
distributed reduction, clipping and optimizer step. The local helper performs
no distributed reduction.

`execute_update`, `DirectBackward` and the original `AdjointBackward` retain
query graphs until their managed backward. The explicit streaming recipe now
bounds the supported reader work to `query_batch_size` queries, default one,
and returns detached losses for reporting. It retains writer history and
accumulated source cotangents until the update finishes; it does not truncate
writer backpropagation or bound the entire training graph. A backend must not
keep its own references to released query graphs. CPU checks cover gradient,
clipping/optimizer parity and reader-object release. Actual native MoE/RNG
realizations can change with query chunking, so those checks do not establish
GPU equivalence, peak-memory savings or throughput.

The bridge treats all differentiable snapshot tensors equally. Supplying only
row values while omitting masks, codes or occurrence slots would miss trained
paths. Readout gate parameters used directly by the reader retain their query
gradients. Reader leaves must never replace the original state of later writes.
Its first-order equivalence is to the declared training graph, including the
detached source-encoder observations; it does not restore derivatives through
an encoder execution deliberately performed under `no_grad`.

The existing native EP4 runtime uses a global target-token denominator and
writer-gradient **SUM** across its data-parallel ranks. The local helper has no
distributed reduction and does not establish EP4 correctness. Empty ranks must
still participate in matching MoE collectives. Before deployment, verify this
scaling, native dummy lanes, owner isolation and the new token-bank gradient on
the actual topology; do not reuse an old TP2 proof for a different interface.

GPU acceptance must separate exact accounting from numerical MoE behavior.
Owner isolation, source/query boundaries, target counts, masks, gradient
connectivity and distributed SUM/denominator rules remain strict requirements.
Deterministic CPU fixtures still require tight forward/gradient/optimizer
parity. For the actual MoE runtime, first repeat the same schedule and compare
near-identical states with fixed checkpoint, data, precision, RNG, topology and
batch layout. Then compare serial versus batched execution on matched cases.
Measure loss/NLL, leaf cotangents, writer gradients and routing changes
separately; do not infer one gradient metric from another.

The earlier paper reports roughly 31.6% gradient sensitivity. The
[historical provenance record](validation/qwen38_routing_noise_reference.json)
identifies the exact 0.3155838 relative difference in the original control as a
**reader leaf cotangent** measurement under last-bit patch changes, using the
old `alpha100_rmsnorm` setup at step 47 and the next query wave. It is not a
measurement of these new EMA banks or a universal acceptable writer-gradient
error. Neither the former 10% cutoff nor 31.6% is a new fixed acceptance
threshold. Establish a repeated, workload-matched noise distribution and
predeclare the comparison rule before judging the new schedule; investigate
systematic shifts even when individual differences resemble the old noise.

### Evaluation and measured cost

The memory-QA endpoint now uses the [shared reporting and selection policy](memory_qa_evaluation_policy.md):
memory questions are the headline, unknown/common are separate, and all groups
show strict and completed lenient scores. `MemoryQAEvaluationQueue` selects
only the ten-stratum `lenient_macro` from frozen per-question raw evidence;
it retains checkpoint identities, the first-result rule and required drift
acceptance. The offline worker does not implement native generation.

The evaluation queue is bound persistently to one training-contract SHA256.
A changed contract must use a new queue. Publish only a fully saved checkpoint;
the queue copies and hashes it before exposing a job. The job also binds the
validation data, evaluator, decoding/selection protocol and condition. A result
for an old step selects that immutable old checkpoint. Identical retries are
idempotent. Different finite metrics for the same valid job are retained as
observations with per-metric differences from the first valid result, including
added/missing auxiliary metrics. Checkpoint/evaluation identity conflicts still
fail. The atomically published first result remains the checkpoint-selection
baseline across retries, concurrent workers and restarts; a lucky reevaluation
does not replace it. `observations(job_id)` returns the baseline followed by
distinct result contents. Content-based deduplication means its length is not
the number of independent evaluation attempts. A fixed-repeat mean would need
a separately declared evaluation protocol. Diagnostic results never select
the training checkpoint, and held-out test evaluation is excluded.

Formal 3.8 evaluation queues must be created with
`EvaluationQueue(..., require_drift=True)`. This setting is persisted: reopening
that directory with the legacy ungated mode fails. Each `publish` supplies a
checkpoint-bound `drift_protocol`; `record_result` supplies its complete
`drift_report`. The queue checks required coverage, identities, frozen upper
bounds and ratios recomputed from recorded squared energies before publishing
benefit metrics. `best()` revalidates the saved protocol, report and run policy.
Across checkpoints, probes, capture/precision identities and numeric limits
remain fixed; each checkpoint binds its own empty/task reference states.
Changing the acceptance policy requires a new queue. The default ungated API
remains for older generic component uses and is not the formal 3.8 protocol.

This is a handoff API, not a launched evaluator service. Delayed early-stopping
decisions and queue resource limits still need a run-specific policy. Extra
evaluation GPUs can reduce elapsed time while increasing billed GPU-hours.
The concrete Qwen3.8 evaluation manifest and executor are also missing: passing
a dataset/evaluator hash to the queue does not create either artifact. The
remaining suite must specify data IDs and splits, baselines and memory/read
conditions, QA scoring and decoding, raw held-out NLL, retention/overwrite and
missing-evidence cases, natural-text behavior, expert-code false acceptance,
repeat controls and cost reporting. These are coverage requirements, not an
already frozen sample list. Select checkpoints and calibrate thresholds on
validation only; keep test/diagnostic results out of selection. Existing 8B
evaluation scripts do not establish that this suite works on the native model.
The existing [cost calculator](writer_design/README.md#6-measure-cost-before-choosing-a-configuration)
accounts for measured main-pool wall time and separately billed evaluation
GPU-seconds without charging checkpoint/evaluation pauses twice.

On H200, measure completed target tokens, source/padding load, active rows,
forward/backward/optimizer time, peak memory, checkpoint time and evaluation
charges. The current CPU checks and linear MAC counts are not throughput data.
Plain warmup, reduced raw-text exposure and early stopping remain separate
recipe decisions; none is enabled as an alleged equivalent speed optimization.

The current row index concatenates all active `(owner,row)` pairs with each
query and performs a two-dimensional unique/sort. A full `read` also groups
query bases and invokes the index for both consistency validation and lookup.
This can be costly; its share of H200 update time has not been measured. Use
the [lookup microbenchmark](../scripts/benchmark_qwen38_row_lookup.py) to
separate index, lookup and complete-read wall latency at observed bank sizes:

```bash
python scripts/benchmark_qwen38_row_lookup.py --device cuda:0 \
  --owners 4 --rows-per-owner 256 1024 4096 --widths 160 2560 \
  --queries 512 --warmup 5 --repeats 20 \
  --out tmp/qwen38_row_lookup_h200.json
```

The output records the actual device, synchronized timing samples and extra
CUDA allocated-memory peaks. It validates repeated/missing-address results
before timing and refuses to overwrite a report. CPU mode is a harness check;
the benchmark loads no model and measures no training backward. Follow it with
full-update profiling, including validation-induced host/device synchronization,
before changing the index or claiming an end-to-end gain.

## Per-block budget mask m and remaining inference integration

`m` means the per-row budget mask. The implemented controller uses the same
path in training and inference:

1. Count every distinct exposed address once in the arriving source block,
   including addresses that collision handling or pruning subsequently removes.
2. Update its frequency from the frozen prior and independent exposure history.
3. Recompute q over the entire post-write candidate population and return m.
4. Use m for reads and physically remove zero-mask online rows. The online
   integration removes delta, EMA count, score, mask, routing codes and
   pending/public occurrence slots together; exposure history persists.

For each independent stream, N is its actual number of arrived source blocks
(including empty exposure blocks), and c_j counts blocks exposing address j.
The [exposure ledger](../src/looped_delta_ngram/train/qwen38/frequency.py) computes

\[
p_j^{post}=\frac{1024\hat p_j+c_j}{1024+N},\qquad
p_j^{eff}=\max(\hat p_j,p_j^{post}).
\]

The prior still has half the weight at N=1024. For N>0, the effective cost is
`p_hat + N/(1024+N) * max(c/N - p_hat, 0)`: user exposures can raise costs above
the prior, but cannot lower them. This constrains the prior and posterior cost
proxies; it is not a bound on raw c/N, future frequencies or representation
drift. Cumulative history adapts slowly after long distribution shifts.

The frequency/address contract must bind offline and online block semantics,
including source framing, tails, padding and actual write masks. A block is
not inferred by dividing token totals by 128. Existing 8B priors count whether
an exact key appears in a nonoverlapping 128-token natural-text segment. Native
3.8 physical-bucket block frequencies require the union of colliding-key
occurrences in each segment, not the sum of their document frequencies. Native
row IDs must include their head. The native bridge now preserves the adapter's
observed physical addresses.

[`ExternalBlockFrequencyBuilder`](../src/looped_delta_ngram/train/qwen38/array_priors.py)
accumulates those block frequencies from `NativeBaseObservation` and its
matching input IDs. It uses the observed physical rows and `write_mask`; it
never rehashes source tokens into supposed native addresses. Each explicitly
real lane is one source block even if owner labels repeat. Repeated hits or
colliding keys contribute one DF count per physical row in that block. The
native namespace preserves all sixteen head regions, with physical row zero
reserved for padding; unigram DF uses the corresponding writable token IDs.
Templates, readable history and query-only calls add no write exposures.

`PriorContract` requires model/tokenizer/corpus/framing/address-layout/write-mask
identities, the full native head layout and unigram vocabulary, block size,
padding convention, independent tail/empty policies and smoothing parameters.
Full blocks have exactly the declared number of writable tokens; shorter or
empty real blocks follow explicit `include`, `drop` or `reject` policies.
`real_lanes` distinguishes a genuine empty block from a dummy/padding lane;
dummy lanes may not write and never enter the denominator. The artifact checks
full/tail/empty statistics and per-head coverage against the included-block
count N. Token zero stays a legal unigram when padding is identified by masks
only; a separately declared padding token is excluded from its namespace.

`ArrayPriorArtifact` stores only positive DF counts and evaluates the
full-namespace prior lazily as `p_hat = (DF + alpha) / (N + alpha + beta)`.
Alpha and beta are explicit finite nonnegative values, with no selected
smoothing default; an empty unsmoothed corpus is rejected. Unseen legal rows
use DF zero without allocating a dense table. `ArrayPriorMapping` is immutable
and supports vectorized batch lookup, while enumeration intentionally fails
to prevent a dictionary expansion across the full native namespace.

The offline `contract.sha256` identifies how counts are collected. The final
`artifact.sha256` additionally binds actual DF counts, N and block statistics;
use the latter for both `OnlinePolicy.frequency_contract_sha256` and the
backend's `prior_contract_sha256`. Atomic manifest-last publication refuses overwrite;
load requires external expected contract and artifact identities and checks
content integrity. A manifest alone does not attest that the declared corpus
was actually processed.

`NativeTrainingBackend` preserves a supplied `ArrayPriorMapping` without
calling `dict()` or enumerating unseen rows. It checks artifact identity,
native capacity/head regions, writer vocabulary, `SourceFraming.sha256`, its
write-mask hash and the 128-new-token block contract. This backend counts every
written block, so it rejects `tail_policy="drop"`; `"reject"` also rejects a
partial source block at execution, while `"include"` permits one. General
offline support for dropped tails does not authorize a mismatched online
denominator. The prior collection/storage path and its tiny CPU integration
are implemented; a real 3.8 corpus pass, resulting artifact and calibration
have not been completed. The [array-prior guide](qwen38_array_priors.md)
documents bounded spill/merge construction, file integrity and batch lookup.
The previous `BlockFrequencyBuilder`, `FrequencyPriorArtifact` and
`SparsePriorMapping` remain small-fixture compatibility APIs, limited to
100,000 observed addresses. They are not the production corpus path.

Online exposure counts use immutable binary-leveled sorted arrays, so a
block does not copy and sort the complete past ledger. New rows obtain p0
in one batch and retain its FP64 value alongside the active state; existing
rows do not repeat prior lookup. Pruned/reborn rows keep their independent
exposure history and rebind the same artifact prior. Completed long-stream
checkpoints use typed count arrays and save that cache. Active score/budget
evaluation still scans current rows and transfers current query IDs/counts
between the scoring device and CPU exposure index. It is not constant work.

The [solver](../src/looped_delta_ngram/train/qwen38/budget.py) preserves the
shifted-score V7 objective and conservative numerical feasibility:

\[
T=\operatorname{sg}(\max(\operatorname{std}_{pop}(z),1)),\quad
z'=z-\operatorname{sg}(\min z)+T,\quad
m_j=\operatorname{clip}((z'_j-qp_j^{eff})/T,0,1),\quad
\sum_jp_j^{eff}m_j\le B.
\]

When `sum(p_eff) <= B`, q=0. Otherwise, the previous detached scalar q starts
a bounded active-set search. A candidate must pass classification checks;
unstable or numerically ambiguous cases fall back to the V7 cold solve. On a
stable nonsaturated set A, with fully open set U, q is reconstructed as
`(sum_A(p*z_prime) + T*(sum_U(p)-B)) / sum_A(p*p)` inside the score graph.
Gradients therefore pass through the current q; the warm cache is neither a
learned parameter nor a frozen multiplier. It need not increase with N.
In the cold locator, an empty active set accepts its saturated mass only when
`abs(mass - B) <= 32 * eps64 * max(1, B)`; larger residuals still fail.
A one-sided empty/full plateau retains the finite q that established its
classification. The finite two-sided midpoint and all nondegenerate solution
and gradient calculations remain unchanged.
Diagnostics report search iterations, fallback and rounding deficit, not a
measured speedup. The controller requires an explicit B and a declared budget
population; it does not silently choose B=10 or shared versus per-bank budgets.

Controller checkpoints preserve the ledger, contract identity, kappa, budget
and detached q. Restore verifies expected identities. CPU tests compare cold
and warm masks/gradients, independent owners, pruning/rebirth, and continuation
of a synthetic 2053-block stream across JSON and tensor checkpoints. These are
component checks, not a long-stream benefit experiment. The original local
session resets memory. The separate long-stream session checkpoints detached
values, scores, masks, counts, codes/slots, exposures, q and source history
at update boundaries. Mid-window graph/pending-operation resume is unsupported.

Training must include long write streams spanning and exceeding kappa, with
queries about older tasks interleaved after later writes. This is needed to
test retention and penalize simply deleting memory. The actual tokenized
curriculum, lengths and old-task probe schedule are still to be frozen. The
retention builder/stream now supplies this within-update ordering and its
update-boundary cursor, not the real curriculum or a measured retention gain. Before
benefit assessment, the registered big-K and small-k_i bounds below must pass;
a feasible frequency budget does not replace them.

With a pretrained base, the intended read algebra remains

\[
T_{\rm source}=T^0+m\Delta,\qquad
T_{\rm query}=T^0+m\Delta_{\rm selected},\qquad
\Delta_{\rm null}=0.
\]

Do not multiply the frozen base by m, or repeatedly store `m*Delta` back into
the raw row. Recompute after every committed source block through the same
controller; queries and generation do not update the exposure ledger by
themselves. No separate hardening rule is enabled. The native bridge exports
the integrated masks for native source/query reads. The V7.5 counterpart now
selects broadcast unigram fusion with unit fusion gates and contextual
four-way slot/null routing, with no rho_a or tau;
complete generation, cache behavior, native precision/empty-identity checks
and full-model acceptance remain unfinished.
Independent streams own independent controllers. An immutable
shared source prefix may share a ledger value only under the matching-state
conditions above; later writes fork it.

The running 8B V7.5 uses frozen p_hat and no independent exposure correction.
Its per-block solve and shared train/inference path already exist. Adding kappa
only at inference is a separate diagnostic condition, with a changed trained
forward and potentially different budget binding even for short streams. It
must not replace default inference or select the training checkpoint. See the
[separate 8B diagnostic](v75_kappa_diagnostic.md).

The main training backend now requires expert fallback under the 2026-11-15
user decision; exact-only runs are explicit disabled controls. The
interface binds model/code/threshold identities, uses only
the current world's live candidates, and distinguish an **online-memory miss**
from the always-available native T0 lookup. The dense-model MLP-neuron code used
in earlier probes is not automatically a MoE router-expert code. Layer count,
code width, static-code construction, drift threshold and extra inference work
must be established on 3.8 rather than copied from 8B. Explicit unregistered
execution is allowed while scientific limits are absent; missing evidence
never produces a passed gate. Native measurement is still pending.

### Drift measurement and hard acceptance

The primary metrics follow **Paper 2's Qwen3.8 representation drift** protocol.
When numerical bounds have been registered, they are **hard upper-bound
acceptance criteria**, evaluated before an accepted benefit claim. The
2026-11-15 user direction permits execution without those numbers; such
measurements remain unregistered/not_assessed rather than passed. The
[`drift` module](../src/looped_delta_ngram/train/qwen38/drift.py) now implements
scoped module capture, frozen references, the measurements and the gate. Actual
full-model hook bindings, concrete probe/token artifacts, numerical thresholds
and full-model measurements remain to be supplied and validated.

| Primary metric | Fixed probes | Reference state |
| --- | --- | --- |
| **big-K** | 128 general math probes and 64 general code probes; report the two domains separately | The same model's empty online-memory state: native T0 retained, native patches empty and new unigram contribution zero, through the same reader/precision path |
| **small-k_i** | The fixed probe set of each previously written task i | The saved state immediately after task i's own writing finishes; keep this reference fixed while later tasks are written |

At the **last non-padding prompt token**, capture every one of the **48 layers'**
representations (the four residual streams concatenated, **10,240 dimensions**)
and the **LM-head input** (**2,560 dimensions**). Measure relative RMS change
at each location, pooled over the aligned probes within each domain/task as
in the paper's measurement implementation:

\[
D_{\ell,P}(S;S_{\rm ref})
=\frac{\operatorname{RMS}\!\left(H_{\ell,P}(S)-H_{\ell,P}(S_{\rm ref})\right)}
       {\operatorname{RMS}\!\left(H_{\ell,P}(S_{\rm ref})\right)}.
\]

Here P identifies the registered probe set and ell a layer or the head input;
the numerator and denominator use the same aligned probe positions and
representation coordinates. Equivalently, this is
`sqrt(sum((H-H_ref)^2) / sum(H_ref^2))` over that probe tensor, not the mean of
per-probe relative ratios. Compute math-128, code-64 and each old task's probes
separately; a combined 192-probe pool is not the paper's two-domain summary.
A zero reference energy makes the metric invalid, not a zero-drift pass.
Big-K uses the empty-state reference for both
domains. Small-k_i uses task i's own post-write reference, not the empty state
and not a rolling reference updated after each later task. Probe forwards are
read-only and must not write their prompts into memory. Preserve the native
base and precision path in every comparison; switching to a different empty
reader implementation would confound representation drift with numerical
changes. Layer/head results must remain visible, since a small head-input
change does not imply small drift inside the network.

Before evaluating candidate benefits, register the exact probe IDs/prompts and
tokenization, checkpoint/reference identities, layer hooks, aggregation and
zero-denominator policy, observation points, numerical/repeat handling and the
upper bound for every required big-K and small-k_i comparison. Each registered
quantity must satisfy its bound, such as `big-K <= tau_K` and
`small-k_i <= tau_i`, at its registered layer/head and observation point.
**First check these limits; only passing candidates are eligible for benefit
comparison or selection.** A violation cannot be offset by better accuracy or
NLL, or hidden by averaging other layers, tasks or probe domains. Missing or
invalid measurements do not establish a pass. Do not choose or loosen bounds
after seeing the candidate's gains. The evaluator and selection path still
need to supply the registered native measurements; the required-drift queue
now enforces the gate on result publication and checkpoint selection.

`DriftProtocol` binds checkpoint, training, precision, capture and tokenization
identities, ordered probe IDs, reference states and an explicit bound for each
required cohort/location/observation. The native layout requires all 49
locations and separate math-128/code-64 cohorts. Every registered observation
must cover both general domains and every location for its included old tasks.
Publishing the manifest is atomic and refuses a conflicting replacement.
The explicit small fixture layout is for component testing, not the native
acceptance protocol; it must not replace the formal 49-location layout.

`LastTokenCollector` installs hooks on the supplied layer-output modules and
LM-head input module. Batch-major and native sequence-major layouts are
explicit; trailing residual streams are concatenated. It selects the last
true position in each prompt mask, requires eval-mode hook modules, invokes
the probe under no_grad, and returns detached CPU copies. Missing or repeated
locations fail. An optional memory-identity callback detects source-state
mutation; the native evaluator must bind and verify read-only probing. The
collector does not discover the full model or certify caller-supplied token
and checkpoint identities on its own.

`RepresentationSnapshot` checks complete probe order, widths and dtype, hashes
tensor content and returns copies through its public accessor. `ReferenceBank`
freezes the registered empty and per-task post-write snapshots. Candidates at
one observation must use the same state across cohorts. `evaluate_drift`
reports every required quantity separately; zero reference energy, nonfinite
values, missing measurements, changed identities or precision mismatch fail.
FP64 scaled squared energies avoid avoidable norm overflow. Report acceptance
recomputes the relative-RMS ratio from those energies and checks the complete
registered bound table; it does not trust a stored pass flag.

Use `assess_benefit` to invoke a benefit-measurement callback only after these
checks pass. The required-drift evaluation queue additionally freezes the run's
acceptance policy, saves the checkpoint-specific protocol and passed report,
and revalidates all three when selecting a checkpoint. New checkpoints bind
their own reference states without changing probes, bounds, capture or
precision rules. Neither this component gate nor its CPU tests establish that
the still-unrun full-model probes satisfy any numerical limit.

**KL, argmax changes and NLL changes are supplementary metrics.** Row norms,
budget use, lookup hits and routing changes are additional diagnostics; none
replaces the primary representation-drift criteria. Measure the actual MoE
repeat/noise baseline and register its treatment in advance, without turning
the historical 31.6% leaf-cotangent difference into a representation-drift
allowance. Expert-code matching thresholds remain a separate calibration.
These hard limits govern acceptance on the registered probes; they are not a
proof of a global bound over every possible model input.

If a runtime breach additionally triggers read gating, state pruning or a
pause, define that intervention and its checkpointed state explicitly. Such
runtime actions are not yet selected or enabled. This does not weaken the
required rejection of an over-bound candidate before benefit assessment.

## Remaining full-model integration

The initial optional expert-address implementation has a separate
[CPU verification receipt](validation/qwen38_expert_code_review.json): 1912
offline tests passed, one tokenizer test skipped. It includes real-adapter
CPU fixtures and exact expert-index/Adam continuation, not GPU acceptance.

The later [compact-storage/search review](validation/qwen38_expert_efficiency_review.json)
records 1968 offline tests passed. It adds uint16 code storage, validated old
checkpoint conversion, exact grouped inverted lookup and scoped cost probes.
Its CPU timings include cold and post-write rebuilds; paired real-model
expert-off/on timing remains a pending native pretraining measurement; the
training recipe already includes the path by user decision.

The table separates implemented training components from remaining native
runtime, recipe and evidence requirements. Component gaps have closed; a
complete model/data launcher and formal evaluation are still unfinished.

| Open work | What exists now | What is still required |
| --- | --- | --- |
| 1. Qwen3.8 writer | Main V7.5 counterpart fixes H/R4/p_forward/p_backward, head embeddings and E/U-next; fresh target hidden widths 256/128 plus zero-initialized unigram scalar bypass, native state cap and unigram target cap | Produce native attention calibration and cap values; load actual weights/data and validate the full-model path. Native complete-row EMA and physical collisions remain declared adaptations. |
| 2. Training budget m and caps | Connected EMA/exposure/budget/mask/pruning chain; array-based physical-bucket DF priors, cached p0, leveled exposure counts and typed boundary snapshots | Run the real frozen corpus through the actual model to build and verify the prior artifact; select B, bank allocation, smoothing and cap values, then validate full-stream feasibility and behavior. Tiny fixture frequencies are not the real corpus prior. |
| 3. Unigram readout and fusion | Main counterpart uses K=2 occurrences, code-64 routing plus one learned null logit per bank; no gamma parameters; zero-base unigram broadcast with unit fusion gates after native PLE convolution; source mixed reads and query contextual reads are wired | Validate the native mean-stream query representation, null-use traces, accumulation precision, full-model empty identity and learning. Generic alternative fusion modules remain available but are not the selected counterpart. |
| 4. Real native forward and multiple GPUs | Single-process backend plus audited public-mcore `Qwen38ModelBinding` for an already loaded frozen eval model; exact layer-number-2 PLE binding, one label shift, native token CE and bounded reader backward; combined CPU stack test | Implement actual weights/runtime loading and acceptance on the real checkpoint; add EP/TP/PP/CP/SP schedules, dummy collectives, global denominator and gradient SUM. Recompute/packing/CUDA graphs are unsupported. Validate native precision and measure H200 memory/throughput. |
| 5. Data stream and checkpoint/resume | Four-QA/one-raw flow; within-update retention and explicit cross-update long-stream windows. LongStreamTrainingSession keeps numerical memory and kappa clocks, cuts old graphs, and atomically saves the complete boundary state | Freeze actual native tokenizer/data/splits, long-task content and intermediate/old-task query curriculum. Prove full-model/CUDA continuation and add required per-rank/scheduler/scaler/cache state. Mid-window graphs are not checkpointed. |
| 6. Inference-time m | Same integrated per-block score/budget/state chain; native T0 retained, K=2/code-64 plus null contextual reads and the selected broadcast unigram path support scoped loaded-model forwards; b_null=-inf disables null for inference | Validate real-model precision and empty identity, complete generation/cache integration, bind actual priors and evaluate the frozen native inference protocol. |
| 7. Qwen3.8 expert codes | Required frozen router-code branch in the main backend; exact-first same-owner/head active-row fallback; donor value gradients, receiver-native cap and boundary index recovery. [Contract and limits](qwen38_expert_codes.md). Explicit exact-only control available | Bind and validate actual router-logit sites/means and native identity; retain observed 8B evidence and freeze native thresholds and measure benefit, false acceptance, drift and overhead. No native quality result or generation-cache implementation is implied. |
| 8. Concrete evaluation suite | Immutable handoff, repeat records and persistent required-drift selection with protocol/report revalidation | Freeze real data/condition/metric/decoding manifests and implement the full native executor, including retention, natural-text behavior, expert-code controls and noise repeats. Formal 3.8 queues must enable require_drift; validate the complete measurement-to-selection path. |
| 9. Drift detection | Explicit 49-location capture, fixed references, pooled relative RMS, immutable bound manifests and fail-closed benefit/selection gate | Bind actual native hook sites and frozen probes/tokenization/reference/threshold artifacts; run all registered measurements and repeats. Define any separately selected runtime response. KL/argmax/NLL remain supplementary. |

For item 5, both session types enforce successful idle update boundaries and
discard old graphs. `TrainingSession` starts empty; `LongStreamTrainingSession`
preserves detached rows, counts, scores, masks, codes/slots, exposures, q and
source history. Its atomic checkpoint also binds the complete window plan.
Neither saves a live autograd graph or pending operation. Failed sessions
require restore. This local contract does not establish native CUDA or
distributed recovery.

Shared-prefix reuse remains optional performance work. Bounded reader backward
is implemented, with native numerical and full-update resource measurements
still required. The complete training launcher depends on the remaining parts
of items 1-5 and a native validation subset from item 8; formal claims also
require the actual drift protocol measurements. Record expert-code reads and their actual threshold provenance from the
required provider contract; exact-only controls must be explicitly declared, and distinguish the implemented masks, native bridge and candidate
unigram fusion from unvalidated formal fusion and unfinished generation. The new branch has not inherited
old PLE precision acceptance by sharing a vector width. CPU preparation
remains component-level evidence.

### 2026-11-15 execution decision

Expert codes are included during training. `make_v75_backend` defaults to
`expert_mode="required"`; `disabled_control` is explicit and rejects a provider.
Threshold evidence binds native model/means/sites/trigger and records whether
it came from measured DEV or an explicit unregistered native code-fraction
rule. Neither mode invents a registered FPR/drift limit. The conservative DEV
rule, its coverage and failure cases are described in the
[expert-code contract](qwen38_expert_codes.md#native-threshold-evidence-and-unregistered-execution).
Provider/session identity rejects changed provenance on continuation.

H200 hardware is not yet rented, as confirmed by the user. Actual native DEV,
expert-on drift and paired runtime costs remain pending, as does the complete
four-GPU training launcher. CPU component tests are not these measurements.

The [2026-11-15 enablement receipt](validation/qwen38_expert_training_review_20261115.json)
records 65 targeted CPU tests passed, with no failures or skips. The
[independent review](validation/qwen38_expert_training_independent_review_20261115.json)
verified source/test identities and the scope above. Native model/DEV SHA
fields are caller-supplied identities: the future loader must verify actual
weight and data artifacts. These checks do not establish native DEV quality,
H200 timing, representation drift or a distributed runtime.
