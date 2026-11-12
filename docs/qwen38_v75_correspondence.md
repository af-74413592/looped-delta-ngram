# Qwen3.8 counterpart of the running V7.5 method

This is the method contract selected on 2026-11-12. It supersedes the earlier
three-feature, mixed-only candidate as the main training implementation.
The native model still requires its own weights, tokenizer, attention
calibration, corpus priors and calibrated cap values. CPU fixtures establish
component behavior; they are not full-model training or quality evidence.

The [validation receipt](validation/qwen38_v75_long_stream_review.json) records
1761 passing full-suite tests and one optional historical-tokenizer skip,
plus a subsequently added passing test of the complete V7.5 backend inside
the persistent long-stream session. That CPU test restores the next update's
parameters, AdamW, all five owners' memory fields and RNG exactly. All 84
published V7.5 source hashes remain unchanged.

## V7.5 correspondence and native adaptations

| Part | Implemented method | Explicit Qwen3.8 adaptation |
| --- | --- | --- |
| Source features | `[H, R4, p_forward, p_backward]` plus a learned 32-wide head embedding; two trainable attention-pool scalars | H is 2560 wide. Capture actual normalized, post-RoPE Q/K at softmax attention sites; exclude GDN layers explicitly. Bind a native full-position baseline to the capture identity. |
| Target | 128-wide SiLU hidden layer, small output initialization, smooth tanh target cap | 160-wide complete native target, 2560-wide zero-base unigram target. Native cap coordinates and per-event radii are explicit. |
| Next token | `first_input_then_output`: E[next] on first active-row write, U[next] thereafter; first-write bit; zero-initialized projection into target hidden layer | Native counts belong to physical PLE buckets, unigram counts to token IDs. Same-block events use pre-block counts. No query/answer lookup or next-block lookahead. |
| Score | Four source features + head embedding + detached old row + target-minus-old + log1p count | Native old row is T0+delta; unigram old row is zero-base state. The score's target path remains differentiable. |
| Online update | One averaged update per touched row/block, fixed alpha=.99; independent budget m | Native uses complete-row EMA around frozen T0, without zero-base bias correction. Unigram uses the V7.5 bias-corrected rule. Native physical collisions are averaged; there is no exact-key collision replacement. |
| Occurrences | K=2 unweighted recent occurrence values and codes; first occurrence is pending until recurrence | Native occurrence residual is mean complete target minus T0. Each bank has its own row namespace. |
| Routing and gamma | 64-wide codes, hard-forward/soft-backward selection among mixed/oldest/newest; gamma uses the mixed code | Query hidden is the mean of the four pre-PLE 2560-wide streams, with gradient preserved. Codes are routing codes, not expert codes. |
| Reads | Source encoding reads masked mixed memory; query reads route slots and apply gamma and current m once | Native T0 is retained. Unigram is broadcast after native PLE convolution to the four residual streams; there is no extra trainable fusion gate. |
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

## Optional extensions, not the original V7.5 baseline

`successor_mode="v75_hidden"` is the correspondence baseline. The separate
`wide_residual` variant maps the 2561-wide next-token feature directly into
the 2560-wide unigram target before its cap, bypassing the 128-wide hidden
layer. It starts at zero and has its own contract identity. This option
addresses the proposed rank bottleneck; no quality improvement is claimed.

`StateCapPolicy` independently enables a hard radial projection after event
averaging and EMA. Native `StateCapConfig("native_relative", c)` enforces
`norm(delta) <= c * norm(effective frozen T0)`. A zero-base unigram instead
needs an explicit absolute radius. This is distinct from capping a target:
the native first update is still .01 of the target offset before the state
projection. Enabling state caps does not automatically increase target scale
or replace the alpha=.99 recurrence.

When slots are enabled, the same optional state bound also projects their
stored occurrence residuals after block averaging. Otherwise routing could
select an unbounded occurrence despite a bounded mixed row. The default
`none` policy preserves the original raw-occurrence arithmetic. Counts,
exposures, masks and routing codes are not rescaled by this projection.
These row bounds do not establish downstream representation-drift acceptance.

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
