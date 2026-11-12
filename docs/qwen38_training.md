# Qwen3.8 training implementation

This work belongs to **looped-delta-ngram**, on `master`. The original
`delta-ngram` repository is a pinned reference implementation for the native
backbone interface. The running 8B V7.5 experiment is separate.

## Implementation status

The first training implementation is the package
[`looped_delta_ngram.train.qwen38`](../src/looped_delta_ngram/train/qwen38).
It contains executable training components with CPU forward/backward and
optimizer comparisons. It is **not yet a complete Qwen3.8 training launcher**.
No full-model training, H200 benchmark, quality result or speedup is claimed.
The [remaining implementation checklist](#remaining-full-model-integration)
covers the model writer, budget/caps, unigram fusion, native/distributed runtime,
data/resume, inference masks, expert codes, evaluation suite and drift detection.
Passing the component tests below does not complete any of those integrations.

| Component | Implemented behavior |
| --- | --- |
| [Causal update scheduler](../src/looped_delta_ngram/train/qwen38/schedule.py) | One logical update at a time; independent trajectory owners; parallel ready waves; source encoding without gradients; differentiable writes and query loss |
| [Active-row banks](../src/looped_delta_ngram/train/qwen38/state.py) | Functional FP32 tensors indexed by `(owner,row)`; separate widths; same-block event means; complete-row EMA and explicitly separate zero-base corrected EMA |
| [Second-layer bank state](../src/looped_delta_ngram/train/qwen38/memory.py) | Native 160-dimensional rows retain their frozen base; the new 2560-dimensional unigram bank has an enforced zero base and zero empty read; model-side lookup/fusion is pending |
| [Multi-tensor adjoint](../src/looped_delta_ngram/train/qwen38/adjoint.py) | Query leaves for values, masks, codes and occurrence slots; joint cotangent return to original writer history; direct reader-parameter gradients retained |
| [Native base-row capture](../src/looped_delta_ngram/train/qwen38/native_capture.py) | Scoped observation at the native lookup boundary for complete effective T0 rows; explicit source write mask; unchanged delegated overlay result |
| [Block budget controller](../src/looped_delta_ngram/train/qwen38/controller.py) | Independent exposure history, kappa-corrected frequencies and differentiable per-block masks; verified warm active-set solve with cold fallback; one shared train/inference API |
| [Evaluation handoff](../src/looped_delta_ngram/train/qwen38/evaluation.py) | Immutable checkpoint copies/jobs/results with identity checks and numerical repeat records; no concrete Qwen3.8 evaluation suite or evaluator |

CPU tests compare serial versus wave execution, full autograd versus the
multi-tensor adjoint, and continuation versus checkpoint restoration of a
small interface model. These tests validate the training components; they do
not validate the distributed Qwen3.8 forward or the new unigram read path.
The original adjoint tests use toy masks, codes and occurrence tensors.
The budget components below now produce differentiable masks, but still do
not implement the native score/features path, MoE expert-code extraction or
native slot retrieval. The continuation test restores a toy model at a completed
update boundary, not the native data sampler or per-rank runtime state.

Initial verification on 2026-11-12, before the 8B V7.5 publication:
`python -m pytest -q` passed **496 tests**,
including all four optional native adapter/split-precision CPU boundary checks.
Those four tests skip when the separate `delta_ngram` reference package is
not installed. The Looped training package itself does not import or require
that reference package. No full Qwen3.8 model was loaded or GPU run launched.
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

## Training semantics that must remain explicit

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
and per-bank writer feature/width choices. A zero initial memory does not by
itself imply that the writer's output weights should all be zero. See
[the capacity analysis](writer_design/README.md). An old patch-target writer
cannot become a complete-row-target writer merely by changing a flag.

### Gradient and distributed accounting

The local `run_optimizer_update` requires an explicit backward recipe from
`qwen38.adjoint`; omitting it is an error:

1. `backward=DirectBackward()` uses the complete loss graph and forbids adjoint
   query tickets inside that update.
2. `backward=AdjointBackward(bridge)` owns a fresh `MultiTensorAdjointBridge`
   that the backend must also use. It backpropagates the normalized query
   objective, returns all registered cotangents to writer history once, and
   only then clips and steps the optimizer. The helper reports both phases.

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

`execute_update` currently retains each query loss graph until the caller's
backward. The adjoint parity test validates cotangents, not bounded reader
activation memory. A production backend must add and verify per-query backward
and release before claiming memory or throughput savings. The direct optimizer
and adjoint optimizer recipes both currently retain the query graphs until
the managed backward; automatic history flushing is not reader-graph streaming.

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
4. Use m for reads and physically remove zero-mask online rows. The adapter
   removes their EMA counts, codes and slots together; exposure history persists.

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
row IDs must include their head. The actual 3.8 prior artifact and address/block
adapter remain to be built and verified; supplying a hash does not create them.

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
Diagnostics report search iterations, fallback and rounding deficit, not a
measured speedup. The controller requires an explicit B and a declared budget
population; it does not silently choose B=10 or shared versus per-bank budgets.

Controller checkpoints preserve the ledger, contract identity, kappa, budget
and detached q. Restore verifies expected identities. CPU tests compare cold
and warm masks/gradients, independent owners, pruning/rebirth, and continuation
of a synthetic 2053-block stream across JSON and tensor checkpoints. These are
component checks, not a completed native checkpoint or a long-stream benefit
experiment. The native adapter must also preserve active values, scores, masks,
codes/slots and pending operations when saving within a trajectory.

Training must include long write streams spanning and exceeding kappa, with
queries about older tasks interleaved after later writes. This is needed to
test retention and penalize simply deleting memory. The actual tokenized
curriculum, lengths and old-task probe schedule are still to be frozen. Before
benefit assessment, the registered big-K and small-k_i bounds below must pass;
a feasible frequency budget does not replace them.

With a pretrained base, the intended read algebra remains

\[
T_{\rm source}=T^0+m\Delta,\qquad
T_{\rm query}=T^0+\gamma m\Delta_{\rm selected}.
\]

Do not multiply the frozen base by m, or repeatedly store `m*Delta` back into
the raw row. Recompute after every committed source block through the same
controller; queries and generation do not update the exposure ledger by
themselves. No separate hardening rule is enabled. Native source/query,
generation and cache paths still need to apply these masks and deletion rules
consistently. Independent streams own independent controllers. An immutable
shared source prefix may share a ledger value only under the matching-state
conditions above; later writes fork it.

The running 8B V7.5 uses frozen p_hat and no independent exposure correction.
Its per-block solve and shared train/inference path already exist. Adding kappa
only at inference is a separate diagnostic condition, with a changed trained
forward and potentially different budget binding even for short streams. It
must not replace default inference or select the training checkpoint. See the
[separate 8B diagnostic](v75_kappa_diagnostic.md).

Expert-code soft reads remain disabled in this training implementation. The
future interface must bind model/tokenizer/code/threshold identities, use only
the current world's live candidates, and distinguish an **online-memory miss**
from the always-available native T0 lookup. The dense-model MLP-neuron code used
in earlier probes is not automatically a MoE router-expert code. Layer count,
code width, static-code construction, drift threshold and extra inference work
must be established on 3.8 rather than copied from 8B. These items are tracked
without changing the training objective or enabling unvalidated soft reads.

### Drift measurement and detection (not implemented)

The primary metrics follow **Paper 2's Qwen3.8 representation drift** protocol.
For this implementation they are preregistered **hard upper-bound acceptance
criteria**, evaluated before benefit assessment. The metric families and
reference states are fixed below; the native measurement implementation,
concrete threshold values and
frozen probe/threshold artifacts are still missing.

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
need to implement this gate; the existing result queue does not enforce it.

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

All nine items below remain open. They distinguish an available primitive from
the full-model implementation and evidence still required. This is a scope
checklist, not a claim that architecture choices or launch inputs are frozen.

| Open work | What exists now | What is still required |
| --- | --- | --- |
| 1. Qwen3.8 writer | Complete-row update algebra, T0 capture and toy writers in tests | Implement native/unigram writer features, widths and output initialization; emit targets in each bank's declared coordinates; verify real source features and gradients. An old patch-target checkpoint is not automatically a complete-row-target writer. |
| 2. Training budget m and caps | Independent exposure ledger, kappa/max correction, differentiable solver/controller and CPU feasibility/gradient/prune/rebirth tests | Bind the native prior/address/block artifact, explicit B and bank allocation, actual writer score path, and whether/how targets, raw states or reads are bounded. Verify the integrated native path. |
| 3. Unigram readout and fusion | Zero-base 2560-dimensional bank and algebraic row reads | Define addressing/collision rules, selected rows/slots, gate and exact native injection point; implement the model path and verify empty-memory identity, precision and nonzero learning. No embedding-before-HC injection is implemented or selected here. |
| 4. Real native forward and multiple GPUs | Native boundary observer, generic backend protocol and local scheduling/adjoint tests | Integrate real source capture, reader forward/generation and the actual distributed topology, including padding/dummy collectives, global denominator, gradient SUM and precision. Run matched gradient checks and H200 memory/throughput measurements. |
| 5. Data stream and checkpoint/resume | QA/raw trajectory constructors, toy save/restore and exposure/controller continuation tests | Bind actual 3.8 tokenization, framing, splits, sampling/cursor and four-QA/one-raw updates, including long streams with old-task queries. Implement the complete native checkpoint and prove continuation parity. |
| 6. Inference-time m | Same per-block controller for train/inference; detached q warm cache; T0 + m*delta read algebra | Integrate actual score/frequency inputs, complete candidate populations, deletion/rebirth and source/query/generation/cache consistency; evaluate the frozen native protocol. |
| 7. Qwen3.8 expert codes | Generic tensor-gradient support; no enabled expert-code read path | Define model-specific code capture/construction, layers/width, live candidate scope, fallback and matching threshold; freeze identities and compare retrieval benefit, false acceptance and cost against explicit baselines. |
| 8. Concrete evaluation suite | Immutable queue, result provenance and checkpoint selection | Freeze sample/condition/metric/decoding manifests and implement the actual native evaluator, including retention, natural-text behavior, expert-code controls and noise repeats; enforce the registered representation-drift gate before benefit comparison/selection and validate the queue-to-evaluator path. |
| 9. Drift detection | Big-K/small-k_i representation metrics and reference states specified above; mathematical row bounds and historical routing-noise evidence only | Implement all-layer/head relative-RMS measurement, freeze probe/reference and numerical-bound artifacts, and enforce those hard upper bounds before benefit assessment. Validate repeats, logging and any separately selected runtime response; KL/argmax/NLL are supplementary, and budget limits or expert-code thresholds do not replace this detector. |

For item 5, the checkpoint boundary must itself be explicit. Saving inside a
trajectory additionally needs its active rows, counts, masks, codes/slots and
pending operations; saving only at completed update/episode boundaries can
avoid that requirement if the runtime enforces those boundaries. A queue's
copy of checkpoint bytes does not implement native serialization or restore.

Shared-prefix reuse and bounded per-query backward remain performance work
with separate equivalence checks. They do not substitute for the nine missing
functional integrations. The first runnable training path depends on items
1-5 and a working validation subset from item 8; formal claims also require
the stated evaluation and drift protocol. Inference masks and expert codes
must be recorded as absent until their own integration and validation finish.
The new unigram branch has not inherited the old PLE precision acceptance by
sharing a vector width. CPU preparation remains component-level evidence.
