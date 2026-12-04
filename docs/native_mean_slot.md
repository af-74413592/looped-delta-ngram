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
