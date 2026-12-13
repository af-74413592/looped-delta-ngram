# Native Mean-Slot

The native model has **8,626,501 trainable parameters** at seed 17. The backbone,
native tables, token embeddings, attention observations and frequency priors stay frozen.
`MeanSlotAddons` owns only the calibrated source pools and two writers.

The native bank addresses the original sixteen physical PLE heads, each 160
dimensions. Every block first averages events landing on the same owner/row,
then updates the residual using `.98 * old + .02 * (target - T0)`. The residual
is projected to the supplied `c * ||T0||` radius. The block score uses
`w = .02 / -expm1(n * log(.98))`, explicitly `w=1` at the first write.
The 2560-dimensional unigram bank has a 128-wide hidden layer, a signed
zero-initialized scalar bypass `g * E[next]`, and arithmetic `1/n` updates
for both values and block scores. Both banks use only the next input embedding;
source-mask gaps and block ends contribute zero.

Budget populations are supplied by `OnlinePolicy`. The native frequency
correction is fixed at `kappa=1024`; the shared FP64 solver computes masks.
Zero-mask rows are physically removed together with their counts, scores,
values and masks. Reborn rows start at count one. Exposure histories remain
independent of row lifetime. Native physical bucket collisions follow the
frozen model's own addressing; there is no new collision rehash or exact-key
identity added to that bank. Unigram addresses are token IDs.

`NativePLEAdapter` observes the frozen native hash/table boundary. `make_backend`
binds a loaded model, calibrated `SourceFeatures`, `NativeAttentionSumCapture`,
the adapter, frozen prior mapping and caps provider. The split reader keeps
the native base projection and FP32 residual computation separate through the
PLE norm, gate and convolution. The base values are never rounded together
with the residual before projection.

The split-precision context temporarily binds only the selected PLE instance's
compute method and its adapter's delta callback. It restores their original
instance attributes on normal exit or an exception. This binding does not
rewrite function globals or modify other model instances.

Expert inference is enabled by supplying a calibrated
`FrozenRouterCodeProvider` and `inference_only=True` to `make_backend` while
the add-ons are in eval mode. Source reads use exact rows; codes are collected
and attached to each row at its last write. Only query misses may borrow.
Training rejects an expert provider. Threshold evidence, owner namespace,
head compatibility and donor masks are validated before accepting a read.
VAL ablations may enable or disable inference-time borrowing independently of
8B outcomes. `ExpertCodeConfig` binds the native model and calibration hashes
and the exact-hit trigger policy.

## Parallel interface

The caller loads the frozen expert backbone and creates its process groups.
`DistributedTopology(expert_parallel_size=4, expert_group=..., owner_group=...)`
supports four native expert ranks. The expert group must match the backbone's
dispatch group. The owner group identifies replicas of the same trainable
memory writer; all members must expose the same ordered parameters. Sparse
memory state stays owner-local and is never averaged across worlds.

Pass the same topology to `make_backend(..., topology=topology)` and
`TrainingSession(..., topology=topology)`. The backend retains the actual
process groups. Each session step verifies that binding and calls
`run_distributed_update`, which validates matching source/query operation
histories, policies and backward schedules before entering native expert
collectives. Direct use of `run_distributed_update(..., topology=topology,
backward=...)` follows the same checks. An expert-parallel backend cannot run
the local optimizer helper without an explicit gradient reducer.

Before each native query, the backend also checks that every expert rank will
participate in backward. Empty, pruned or detached reader states cannot silently
leave another rank alone in an expert backward collective. Native expert calls
may have different token counts. Empty expert
query lanes require a native zero-work schedule and are rejected before
dispatch. TP, PP and context parallelism remain one; expert parallelism may be
one or four. The supplied native model performs the actual expert collectives.

The session checkpoint manifest records the expert-parallel size, global rank,
world size, ordered expert/owner group memberships and gradient-reduction
contract. Steps, saves and restores verify this identity. Restoring a checkpoint
under a different rank or topology fails before changing parameters or the
data cursor.

After direct backward or the complete adjoint flush, the reducer converts each
local mean gradient to a sum using its local target count, sums across owners,
and divides by the global target count. Reduction precedes clipping and AdamW.
The reducer itself accepts zero-target owners, and parameters unused everywhere
keep `grad=None` so AdamW does not change them. Owner gradient collectives do
not replace the native backbone's expert forward/backward collectives.

## Validation

`test_native_mean_slot_parity.py` compares a read-only reference through
`NATIVE_REFERENCE_ADAPTER`. It checks every initial state tensor, strict loading,
three consecutive AdamW updates, all parameter gradients including `None`,
scores, masks, row metadata, residuals and losses. It also exercises the actual
native adapter and split PLE against a frozen CPU fixture using both direct
and streaming adjoint backward. Expert readout tests cover source exclusion,
query-only borrowing, mask gradients, receiver-relative projection and traces.

`test_native_owner_reduction.py` executes four actual Gloo processes with unequal
target counts, a zero-target owner and globally unused parameters.
`test_native_training_session.py` enters through the public `TrainingSession`
with four Gloo processes, real forward/backward collectives and unequal local
target counts. It compares the reduced gradient and Adam state against the
global objective, checks identical parameters across ranks, restores the saved
boundary, and rejects mismatched topology or schedules before model dispatch.
`test_native_topology.py` additionally checks collective rejection of mismatched
owner write histories and reader backward participation.

The three files passed all **13 Linux CPU tests**, including three four-process
tests, against immutable snapshot `source_4182aad9b39127db` on 2026-12-04.
`CUDA_VISIBLE_DEVICES` was empty. This validates the distributed execution
interface; no four-H200 backbone was loaded, and no full-model throughput,
memory or numerical acceptance is claimed.

## Native command workflow

The public entry point is `python -m looped_delta_ngram.qwen38.mean_slot`.
It exposes `prepare`, `prepare-expert-dev`, `calibrate`, `calibrate-expert`,
`train`, `evaluate` and `evaluate-drift`.
Importing these commands on CPU or Windows does not import the native training
framework. `prepare` and `prepare-expert-dev` only need the local native tokenizer
and frozen inputs; the remaining commands use Linux `torchrun --nproc_per_node=4`.

Copy [the native example configuration](../configs/native_mean_slot.example.json).
Replace every path before running. The planned endpoint is an explicit positive
integer, frozen after the bounded trial; the library does not prescribe a
training duration. The template fixes the shared measurement constants at
`cap_quantile=0.5`, `cap_epsilon_ratio=0.01`, `prior_alpha=1.0` and `prior_beta=0.0`.
Measurement calibration binds only these constants, `calibration_samples` and
`seed=17`; without expert DEV it accepts absent or null `budget` and
`native_state_cap`. Before training, use `budget_pressure_report.json` to set
explicit positive `budget` and `native_state_cap`, and supply a legal
`accumulation` (`float32` or `native`). The online policy, runtime identity and
every training checkpoint bind these three online settings. Changing them
before starting a new run can reuse measurement calibration; changing them
after training starts is rejected on restore. `max_length` is an even
integer, defaults to 4096, and must accommodate the prompt plus all 256 generated
tokens. All CLI paths, including values in `raw_sources` and `raw_text_sources`, resolve relative to
the configuration JSON. `reference_config` names a frozen JSON file.
Use `--stop-after-step` to bound a trial within its prepared endpoint. If the
trial leads to a different endpoint or prepared inputs, create new prepared
and calibration directories before freezing the formal run. Changed measurement
settings also require a new calibration directory. Online budget and state-cap
changes alone do not require measurement recalibration.

```bash
python -m looped_delta_ngram.qwen38.mean_slot prepare --config native.json --out prepared
torchrun --standalone --nproc_per_node=4 -m looped_delta_ngram.qwen38.mean_slot calibrate --config native.json --out calibration
torchrun --standalone --nproc_per_node=4 -m looped_delta_ngram.qwen38.mean_slot train --config native.json --out run --stop-after-step 3
torchrun --standalone --nproc_per_node=4 -m looped_delta_ngram.qwen38.mean_slot train --out run --resume run/step_000003.pt
```

The preparation bridge verifies the admitted worlds, all 38,657 QA batches,
raw-document receipts and entity exclusions. It never downloads a new dataset.
For the existing 3,095-question frozen membership sample, supply `test_sample`
alongside its original `test_plan` and `test_worlds`. The bridge selects the
original plan records in frozen sample order and verifies their world/question
identities; it never resamples TEST. An already enriched, hash-bound complete
3,095-question plan may omit `test_sample`.
`drift_fixture` accepts the existing frozen compressed container with its
sixteen validation worlds and drift plan. Separate `drift_plan` and optional
`drift_worlds` paths are also supported. Only world source text and the frozen
world membership are reused; natural probe IDs are rebuilt with the native
tokenizer and never copied from the archived tokenizer.
The existing `selected_texts.jsonl.gz` archives retain original characters lost
by the old tokenizer's Unicode normalization. `raw_text_sources` can relocate
these source-keyed archives; each recovered document must match both original
text hashes from the frozen admission source before native retokenization.
Copy all three existing text archives along with the frozen token-source files
when staging inputs on another machine; each archive is discovered only beside
its corresponding source file unless an explicit relocation is provided.
Archived raw documents stored only as old tokenizer IDs require the explicit
`raw_text_reconstruction="verified_archived_tokenizer"` option and a local
`archived_tokenizer` JSON file. Reconstruction verifies the original and normalized text
hashes plus exact old-tokenizer round-trip before native retokenization.

QA records are bucketed by the exact number of 128-token source blocks, seated
four at a time, and deterministically interleaved by family. Each rank receives
one QA per QA update. Partial source-count buckets are dropped with exact counts.
An exact family proportion at every finite prefix is generally impossible with
indivisible four-question groups. Preparation therefore minimizes prefix family
deficits deterministically and records actual prefix counts and deviations.
Every planned update is checked against the scheduler's full ready-wave
signature across all four rank streams. No padding or empty native lane is used.

Raw articles are natively retokenized into strict 2048-token windows, with the
admitted document limit and train/validation isolation retained. A raw update
uses four distinct windows, one per rank, after every four QA updates. Cyclic
reuse records complete passes and the exact partial-pass ratio. The 24 held-out
articles yield the native `validation.npy` pool and the frozen sixteen-world
drift plan. Prepared files and their SHA-256 manifest are immutable.

The runtime checks the pinned model revision, 131-shard receipt and native
framework versions. It loads TP1/PP1/EP4/ETP1/DP4/CP1 with an unfused host PLE
lookup, sorted router replay and unwrapped hyper-connection helpers. These three
bindings are restored in `finally`; frozen backbone pointers and tensor versions
are checked on entry and exit. Native forwards remain unpadded `[1,T]` calls.

Calibration observes TRAIN source positions only. It builds array-backed block
frequency priors, performs full-position bidirectional attention calibration,
initializes the two learned pooling scalars, and records target-cap statistics.
Its TRAIN reader verifies only the prepared manifest and requested training
rank files; ordinary measurement calibration never opens VAL or TEST contents.
The prior builder verifies its first address-only observation against a complete
source forward, including actual base rows. It then caches deterministic CPU
address and mask metadata by block contents, without retaining base vectors,
and transfers batches of 2048 block steps. Rank zero observes each batch in
exact step-major, rank-major order, preserving all prior bytes and hashes.
`cap_quantile` uses the linear quantile of observed PLE-input residual-stream
norms to set `c_max`; `cap_epsilon_ratio * c_max` sets epsilon. Unigram targets
are capped at `min(c_max, epsilon / prior_probability)`, with zero prior using
`c_max`. These are explicit engineering settings, not accepted native-model
hyperparameters inferred from another model.
After prior construction, rank zero replays all four prepared TRAIN rank streams
without pruning (`m=1`, fixed `kappa=1024`) and reports terminal effective
frequency cost `F=sum(p_eff)`, native and unigram contributions, and unique
active physical rows. QA statistics are grouped by family and the world ID's
pressure suffix, including `F_le_5`, `F_gt_5_le_10`, `F_gt_10_le_20`, `F_gt_20`
and the natural multi-document group without a suffix. Raw statistics use its
twelve write blocks. The atomic `budget_pressure_report.json` also records
per-head and global valid native `||T0||_2` quantiles from the calibration source
blocks (256 by default); its SHA-256 is listed in `calibration.json`.
This diagnostic reads no VAL or TEST artifacts. Compare the measured
`F_gt_5_le_10` and `F_gt_10_le_20` distributions when fixing the formal budget,
and inspect the native base norms when fixing the state cap.
`--expert-dev dev.json` optionally adds native router threshold evidence; set
`expert_top_k` and all three online policy settings explicitly before this
calibration. Expert evidence binds that policy because its donors depend on
pruning; changed online settings require new expert evidence. DEV records bind the native tokenizer, group identity,
actual source/query IDs and independent supported source positions. Precomputed
overlap scores are not accepted as native evidence. Calibration directories are
immutable, and expert inference requires the resulting bound evidence.

## Fixed endpoint and synchronous evaluation

`val_steps` or `--val-steps` accepts an explicit list such as
`1000,2000,6000,10000,14000,18000`, within the configured endpoint. Optional
`val_every` or `--val-every` adds periodic observations; the endpoint is always
included. Before formal training, explicitly fill in sparse intermediate
`val_steps` in the configuration: the template's empty list with no periodic
interval observes only the endpoint. Each observation runs all VAL320 questions and 24 raw episodes
(36,864 supervised tokens). It preserves each rank's Python, NumPy, CPU/CUDA RNG,
module modes, parameters, gradients and optimizer state.

Training publishes immutable `initial.pt` and `step_XXXXXX.pt` bundles containing
all four owner states, topology, AdamW, stream cursors, RNG and the committed
training-log offset/hash plus validation ledger. `latest.json`, `final.pt` and
`summary.json` use atomic replacement. Resume checks all ranks before applying
any state, rejects changed committed evidence, and archives uncommitted tails
under `recovery/`. SIGINT/SIGTERM request a stop at a complete update boundary.
`--stop-after-step` is an absolute boundary in `1..planned_endpoint_updates`.
Only the planned endpoint sets `evaluation_checkpoint="final.pt"`; a partial
run records `null`. There is no score-based checkpoint selection and training
never creates `best.pt` or `selection.json`.

```bash
torchrun --standalone --nproc_per_node=4 -m looped_delta_ngram.qwen38.mean_slot evaluate --run run --split val --out answers
torchrun --standalone --nproc_per_node=4 -m looped_delta_ngram.qwen38.mean_slot evaluate --run run --checkpoint run/step_000003.pt --split val --out intermediate_answers
python -m looped_delta_ngram.qwen38.mean_slot prepare-expert-dev --config native.json --prepared prepared --out expert_dev.json
torchrun --standalone --nproc_per_node=4 -m looped_delta_ngram.qwen38.mean_slot calibrate-expert --run run --expert-dev expert_dev.json --expert-top-k 16 --out expert_sidecar
torchrun --standalone --nproc_per_node=4 -m looped_delta_ngram.qwen38.mean_slot evaluate --run run --split val --expert-fallback --expert-spec expert_sidecar --out expert_val_answers
torchrun --standalone --nproc_per_node=4 -m looped_delta_ngram.qwen38.mean_slot evaluate-drift --run run --expert-fallback --expert-spec expert_sidecar --out expert_drift
```

When initial measurement calibration ran without `--expert-dev`, `calibrate-expert`
publishes a standalone sidecar `expert.pt` and `expert_calibration.json` in a new
directory without modifying `calibration.json` or invalidating existing checkpoints.
Passing `--run` or `--checkpoint` evaluates DEV post-prune candidate rows under the
committed trained writer; `--expert-spec` binds that sidecar artifact during
`evaluate` or `evaluate-drift` while leaving `runtime.identity` unchanged.

Independent `evaluate --split val` may read a committed `initial.pt` or
`step_XXXXXX.pt` from the same training directory after checking its payload,
committed ledger, runtime identity, prepared-input hash and four-rank topology.
Its `summary.json` and `protocol.json` explicitly record `selects_checkpoint=false`,
`completed_updates` and `is_planned_endpoint`. TEST and drift evaluation still
require `completed_updates == planned_endpoint_updates` and collectively reject
an intermediate checkpoint. This independent observational entry point does
not change the synchronous VAL320 plus Raw24 flow inside training.
For the API, pass `split='val'` explicitly to `load_evaluation_checkpoint`, then
pass its returned receipt as `checkpoint_receipt` to `evaluate`; the loader's
default split remains endpoint-only TEST.

Both evaluators stay in the native expert stack. Seats are bucketed by source
block count; a short group copies its current rank-zero question/world into
independent empty memories and discards the copied outputs. All real IDs must
appear exactly once. Free generation is greedy with a fixed 256-token limit.
An early-EOS rank continues feeding its actual subsequent autoregressive tokens
until every rank has encountered EOS or the limit is reached; its recorded answer
ends at its own first EOS. The primary score is `normalized_em_macro`.

Drift compares written memory with empty memory on 16 worlds times 16 native
128-token segments, without writing those probe segments. The common FP32
log-softmax/FP64 reduction computes token-weighted KL and top-one flips; limits
are 0.01 nats/token and 0.05. Expert fallback is an independent inference switch.

The lightweight native collective fixture uses the actual adapter, model
binding, source encoder, backend, two-bank writer, online memory and training
session, with smaller writer dimensions and a simple PLE residual. Source,
query, generation and backward paths enter real Gloo collectives. This is a CPU
schedule, resume and CLI acceptance fixture; it does not establish full-model
BF16 precision, memory consumption or throughput on four H200 devices.

## Cached vLLM serving and live writing

`vllm_fork.py` copies an installed `0.30.0` vLLM distribution into an isolated
directory and patches only `models/qwen4_exp/nvidia/ple_layer.py` and
`models/qwen4_exp/nvidia/model.py` behind `LOOPED_DELTA_NGRAM_VLLM_BINDING`:

```bash
python -m looped_delta_ngram.qwen38.mean_slot prepare-vllm-fork --source-package /path/to/site-packages/vllm --out vllm_fork
python -m looped_delta_ngram.qwen38.mean_slot export-vllm-snapshot --calibration calibration --empty --allow-idle-replace --out empty_binding
```

Two serving modes share the same split-precision reader (`vllm_ple.py`), which
casts the FP32 PLE body to BF16, fuses the FP32 four-stream broadcast Unigram
branch before casting back to BF16, and adds the BF16 outer residual last:

- `mode="fixed_snapshot"` binds an immutable two-bank `FrozenMeanSlotVLLMSnapshot`
  (`vllm_snapshot.py`) containing pre-masked FP32 native and unigram residuals.
  When `allow_idle_replace=true`, `MeanSlotVLLMWorkerExtension.mean_slot_vllm_replace_snapshot`
  hot-swaps world snapshots while the vLLM scheduler is quiescent (`enable_prefix_caching=False`).
- `mode="live"` binds `MeanSlotLiveStore` (`vllm_live.py`) and
  `MeanSlotVLLMWorkerExtension` (`vllm_worker.py`) across `TP=1..8` workers.
  Support blocks prepend the calibrated three-token source prefix with
  `address_mask=False` on prefix positions, capture post-RoPE `Qwen4ExpQSAAttention`
  probabilities dynamically without modifying `qsa.py`, collectively look up
  `E[next]` through `VocabParallelEmbedding`, solve `OnlineMemory` budget/cap updates
  on Rank 0, and broadcast the four effective snapshot tensors to all TP workers.
