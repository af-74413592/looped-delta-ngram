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

| Component | Implemented behavior |
| --- | --- |
| [Causal update scheduler](../src/looped_delta_ngram/train/qwen38/schedule.py) | One logical update at a time; independent trajectory owners; parallel ready waves; source encoding without gradients; differentiable writes and query loss |
| [Active-row banks](../src/looped_delta_ngram/train/qwen38/state.py) | Functional FP32 tensors indexed by `(owner,row)`; separate widths; same-block event means; complete-row EMA and explicitly separate zero-base corrected EMA |
| [Second-layer memory](../src/looped_delta_ngram/train/qwen38/memory.py) | Native 160-dimensional rows retain their frozen base; the new 2560-dimensional unigram bank has an enforced zero base and zero empty read |
| [Multi-tensor adjoint](../src/looped_delta_ngram/train/qwen38/adjoint.py) | Query leaves for values, masks, codes and occurrence slots; joint cotangent return to original writer history; direct reader-parameter gradients retained |
| [Native base-row capture](../src/looped_delta_ngram/train/qwen38/native_capture.py) | Scoped observation at the native lookup boundary for complete effective T0 rows; explicit source write mask; unchanged delegated overlay result |
| [Evaluation handoff](../src/looped_delta_ngram/train/qwen38/evaluation.py) | Immutable checkpoint copies and evaluation jobs, bound to one training contract; hash-checked results; delayed results select their own checkpoint |

CPU tests compare serial versus wave execution, full autograd versus the
multi-tensor adjoint, and continuation versus checkpoint restoration of a
small interface model. These tests validate the training components; they do
not validate the distributed Qwen3.8 forward or the new unigram read path.

Initial verification on 2026-11-12, before the 8B V7.5 publication:
`python -m pytest -q` passed **496 tests**,
including all four optional native adapter/split-precision CPU boundary checks.
Those four tests skip when the separate `delta_ngram` reference package is
not installed. The Looped training package itself does not import or require
that reference package. No full Qwen3.8 model was loaded or GPU run launched.
The later combined repository check is recorded in the
[V7.5 publication receipt](validation/v75_publication.json).

## Training semantics that must remain explicit

### Logical update and causal boundaries

- A QA update contains the same four independently initialized question
  trajectories as the frozen input stream. Two questions about one `world_id`
  still receive different owners and fresh state. Batching must not merge them.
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

Before a full-model run, specify cap placement, writer output initialization,
and per-bank writer feature/width choices. A zero initial memory does not by
itself imply that the writer's output weights should all be zero. See
[the capacity analysis](writer_design/README.md). An old patch-target writer
cannot become a complete-row-target writer merely by changing a flag.

### Gradient and distributed accounting

Use two different execution paths deliberately:

1. `run_optimizer_update` is the local **direct full-graph** reference. It
   performs one normalization, backward, clipping and optimizer step. Empty
   targets or zero total gradient do not advance Adam state or weight decay.
2. An adjoint backend uses `execute_update`, creates immutable query tickets,
   backpropagates the intended query objective, calls
   `MultiTensorAdjointBridge.backward_to_history()`, and only then performs
   the declared distributed reduction, clipping and optimizer step.

`execute_update` currently retains each query loss graph until the caller's
backward. The adjoint parity test validates cotangents, not bounded reader
activation memory. A production backend must add and verify per-query backward
and release before claiming memory or throughput savings. The direct optimizer
helper does not detect an adjoint backend or flush its bridge automatically;
using it for an adjoint backend would omit the writer-history backward.

The bridge treats all differentiable snapshot tensors equally. Supplying only
row values while omitting masks, codes or occurrence slots would miss trained
paths. Readout gate parameters used directly by the reader retain their query
gradients. Reader leaves must never replace the original state of later writes.

The existing native EP4 runtime uses a global target-token denominator and
writer-gradient **SUM** across its data-parallel ranks. The local helper has no
distributed reduction and does not establish EP4 correctness. Empty ranks must
still participate in matching MoE collectives. Before deployment, verify this
scaling, native dummy lanes, owner isolation and the new token-bank gradient on
the actual topology; do not reuse an old TP2 proof for a different interface.

### Evaluation and measured cost

The evaluation queue is bound persistently to one training-contract SHA256.
A changed contract must use a new queue. Publish only a fully saved checkpoint;
the queue copies and hashes it before exposing a job. The job also binds the
validation data, evaluator, decoding/selection protocol and condition. A result
for an old step selects that immutable old checkpoint. Identical retries are
idempotent; conflicting results or identities fail. Diagnostic results never
select the training checkpoint, and held-out test evaluation is excluded.

This is a handoff API, not a launched evaluator service. Delayed early-stopping
decisions and queue resource limits still need a run-specific policy. Extra
evaluation GPUs can reduce elapsed time while increasing billed GPU-hours.
The existing [cost calculator](writer_design/README.md#6-measure-cost-before-choosing-a-configuration)
accounts for measured main-pool wall time and separately billed evaluation
GPU-seconds without charging checkpoint/evaluation pauses twice.

On H200, measure completed target tokens, source/padding load, active rows,
forward/backward/optimizer time, peak memory, checkpoint time and evaluation
charges. The current CPU checks and linear MAC counts are not throughput data.
Plain warmup, reduced raw-text exposure and early stopping remain separate
recipe decisions; none is enabled as an alleged equivalent speed optimization.

## Deferred inference work: budget mask m and expert codes

The user confirmed that `m` means the per-row budget mask. Training preserves
its gradient and separates it from raw stored rows. With a pretrained base,

\[
T_{\rm source}=T^0+m\Delta,\qquad
T_{\rm query}=T^0+\gamma m\Delta_{\rm selected}.
\]

Do not multiply the frozen base by m, or repeatedly store `m*Delta` back into
the raw row. The inference review must fix when m is recomputed, whether any
hardening changes the trained forward, the frequency/address units used by the
budget, and which online keys/counts/codes/slots disappear at m=0. Native hash
row frequencies cannot silently reuse 8B exact-string-key frequencies.

Expert-code soft reads remain disabled in this training implementation. The
future interface must bind model/tokenizer/code/threshold identities, use only
the current world's live candidates, and distinguish an **online-memory miss**
from the always-available native T0 lookup. The dense-model MLP-neuron code used
in earlier probes is not automatically a MoE router-expert code. Layer count,
code width, static-code construction, drift threshold and extra inference work
must be established on 3.8 rather than copied from 8B. These items are tracked
without changing the training objective or enabling unvalidated soft reads.

## Remaining full-model integration

The next integration must supply a real native backend with the two memory
banks, the effective T0 observations, an explicit second-layer unigram reader
and fusion interface, source feature capture, reader masks/slots/gates, and
consistent precision. There is no implementation of an embedding-before-HC
injection in this package. The new unigram branch has not inherited the old PLE split-precision
acceptance merely by sharing a vector width. Bind the retokenized QA/raw input
stream, checkpoint/resume contract and distributed schedule before a GPU run.
CPU preparation is not a full-model gradient or generation acceptance result.
