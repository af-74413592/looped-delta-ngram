# Loading and validation

Install the library with `python -m pip install -e '.[test]'`. Model weights,
calibration artifacts, frequency tables, datasets and endpoint checkpoints
remain external inputs. Importing the library never starts a training job.

## Mean-Slot on the 8B backbone

The run directory supplies `config.json`. Its arm must agree with the stored
checkpoint. The public loader restores every writer tensor with strict matching
and checks its tensor digest. Calibration artifacts retain their own integrity
checks. The loader also binds non-tensor settings such as the cap, epsilon,
budget and input artifact digests before applying weights. New snapshots capture
these settings from the actual runner automatically. Loading does not require
the original script files.

```python
import torch
from looped_delta_ngram.qwen8b.mean_slot.checkpoint import load_checkpoint

runner, config, contract, receipt = load_checkpoint(
    run_directory, checkpoint_path, device="cuda:0"
)
try:
    with torch.no_grad():
        state = runner.write_world(world)
        output = runner.generate_question(state, question["question"], limit=256)
finally:
    runner.close()
```

`world` uses the existing source-world data envelope. A new world starts from
empty memory. `output` contains generated `tokens` and `completed`, which records
EOS termination. The arm determines the question-only R or X prompt.

To enable calibrated neuron expert codes, wrap both source writing and question
generation in the following context after loading the runner:

```python
from looped_delta_ngram.qwen8b.mean_slot.expert import ExpertCodes, attach_expert

with torch.no_grad(), attach_expert(runner, ExpertCodes.load(runner, center_path)):
    state = runner.write_world(world)
    output = runner.generate_question(state, question["question"], limit=256)
```

The context registers source-row codes and permits borrowing only at query
time. It requires an evaluation-mode writer. Training uses
`mean_slot.training.train_cycle(runner, optimizer, qa_batches, raw_episodes)`;
`qa_batches` contains exactly four batches, followed by one raw-text update.
All answer target tokens and EOS receive ordinary cross entropy.

The complete curriculum is available through the public module entry point:

Start from [the example configuration](../configs/mean_slot.example.json) and
replace its paths with the registered frozen inputs and calibration artifacts.
Relative paths resolve against the configuration file's directory. Set `arm`
to `R` or `X`; supplying a conflicting `readout_arm` is an error.

```bash
python -m looped_delta_ngram.qwen8b.mean_slot prepare --config inputs.json --out run
python -m looped_delta_ngram.qwen8b.mean_slot train --config inputs.json --out run
```

`prepare` checks the protocol, calibrated inputs, QA manifest, 48,322-entry
schedule and fixed VAL plan without loading the frozen backbone weights. It
publishes an immutable `prepared.json`. Training starts from seed 17 and follows
38,657 QA updates plus 9,665 raw-text updates in a four-QA/one-raw cycle. The
default validation interval is 1,024 updates; the final update also runs
validation. The first training invocation can set any positive `--val-every`
and `--checkpoint-every`; resumed runs retain their committed settings.

For a bounded run followed by resume:

```bash
python -m looped_delta_ngram.qwen8b.mean_slot train --config inputs.json --out run --checkpoint-every 3 --stop-after-step 3
python -m looped_delta_ngram.qwen8b.mean_slot train --out run --resume run/step_000003.pt --stop-after-step 5
```

The stopping step is absolute and must be in 1..48,322. Resume may omit
`--config` to read `run/config.json`; it verifies the committed log prefix and
QA and raw observation ledgers before restoring writer, optimizer and RNG state.
Resume requires the fixed-endpoint method contract. Older selection-based runs
retain their standalone checkpoint loading support but cannot resume under the
new training contract.
Uncommitted log tails and later artifacts are preserved under `recovery/`.
`initial.pt` and numbered checkpoints are immutable. `final.pt`, `latest.json`
and `summary.json` are published by atomic replacement. Periodic VAL320 and
held-out raw validation are side-effect-free observations; they do not select
checkpoints. The primary answer metric is normalized EM (`normalized_em_macro`,
equal weight across the ten registered strata), alongside strict and lenient
diagnostics. Both passes preserve RNG, writer mode, parameters and gradients.
Training never creates `best.pt` or `selection.json`. Only the fixed curriculum
endpoint sets `summary.json`'s `evaluation_checkpoint` to `final.pt`; a partial
run retains a resumable `final.pt` alias but has no formal evaluation checkpoint.
SIGINT and SIGTERM finish the active update and publish a resumable checkpoint;
they do not interrupt a partially applied optimizer step. Checkpoints bind the
input and numerical contracts without requiring training-script fingerprints.

Independent answer and natural-text drift evaluation use the same run settings:

```bash
python -m looped_delta_ngram.qwen8b.mean_slot evaluate --run run --checkpoint run/final.pt --data worlds.jsonl --plan validation_plan.json --out answers
python -m looped_delta_ngram.qwen8b.mean_slot evaluate-drift --run run --checkpoint run/final.pt --plan drift_plan.json --worlds worlds.jsonl --pool validation.npy --pool-manifest pool_manifest.json --out drift
```

Answer evaluation supports `--expert-fallback --expert-mu center.pt`. Its
standalone `python -m looped_delta_ngram.qwen8b.mean_slot.evaluation` entry point
remains available with the same flags. Drift requires the frozen 16-world,
256-segment validation plan and its original pool manifest, covering 32,768
natural-text tokens. It writes only source-world text into memory and probes
natural text without updating that memory. Both evaluators require a new output
directory and accept `--device`.

## Bucket-Delta on the 8B backbone

The run configuration points to the frozen backbone, calibration and data.
The restore flag avoids recalculating the hidden-state center. The checkpoint
loader restores that center as the `reader.mu` buffer along with all parameters.

```python
import torch
from looped_delta_ngram.qwen8b.bucket_delta.training import load_run_config, build_runner
from looped_delta_ngram.qwen8b.bucket_delta.checkpoint import load_checkpoint

config = load_run_config(config_path)
runner = build_runner(config, restore_center=True)
receipt = load_checkpoint(
    checkpoint_path, runner.memory, restore_rng=False, strict=True,
    expected_readout_arm=runner.readout_arm
)
runner.memory.eval()
with torch.no_grad():
    state = runner.write_sources(source_blocks)
    output = runner.generate(state, question, max_new_tokens=256)
```

`source_blocks` is a list of source strings; `question` is a resolved question
record. The expected arm is checked against the checkpoint before applying any
weights, so an R checkpoint cannot silently use X prompts. The CLI exposes
`prepare`, `train`, `evaluate` and `evaluate-drift`:
`python -m looped_delta_ngram.qwen8b.bucket_delta --help`. Training uses the
explicit prepared curriculum and a fresh output directory. A finite
`--stop-after-step` bounds a training invocation.

## Native Mean-Slot

See [the native model interface](native_mean_slot.md) for backbone binding,
router expert codes, target-weighted owner gradient reduction and the public
training session. The public CLI now loads the pinned native runtime itself:

```bash
python -m looped_delta_ngram.qwen38.mean_slot prepare --config native.json --out prepared
torchrun --standalone --nproc_per_node=4 -m looped_delta_ngram.qwen38.mean_slot calibrate --config native.json --out calibration
torchrun --standalone --nproc_per_node=4 -m looped_delta_ngram.qwen38.mean_slot train --config native.json --out run --stop-after-step 3
torchrun --standalone --nproc_per_node=4 -m looped_delta_ngram.qwen38.mean_slot train --out run --resume run/step_000003.pt
torchrun --standalone --nproc_per_node=4 -m looped_delta_ngram.qwen38.mean_slot evaluate --run run --split val --out answers
torchrun --standalone --nproc_per_node=4 -m looped_delta_ngram.qwen38.mean_slot evaluate-drift --run run --out drift
```

Start with [the native configuration](../configs/native_mean_slot.example.json)
and fill every path and required numerical value. `planned_endpoint_updates`
is explicit and configurable; sparse `--val-steps` and optional `--val-every`
observe the complete QA/raw validation sets without selecting weights. Only the
fixed endpoint is a formal evaluation checkpoint. `--expert-fallback` requires native DEV evidence either from `calibrate --expert-dev`
or from a post-training sidecar produced by `prepare-expert-dev` and
`calibrate-expert` and attached via `--expert-spec`. Generation and drift use
source-count buckets, rank-zero copies for tail seats, exact output-ID accounting
and synchronous EOS handling. See the native interface document for artifact,
runtime, continuation and validation contracts.

## Differential checks

Run `python tools/audit_tree.py` to check source, names and documentation.
Reference comparisons use immutable external inputs:

The Git tag `archive/pre-unification-20261204` contains the complete original
source and small comparison dependencies on the separate `dev` lineage.
In a checkout of that tag, `legacy_reference/parity_refs/configure.py` generates
portable reference paths and prints the command to regenerate the CPU fixture.
Its output directory must be outside the archive checkout.

| Environment variable | Input |
| --- | --- |
| `UNIFIED_REFERENCE_MANIFEST` | JSON mapping shared component names to reference Python files |
| `LDN_BUCKET_REFERENCE` | Read-only Bucket-Delta repository root |
| `MEAN_SLOT_REFERENCE_FIXTURE` | Frozen Mean-Slot initialization and three-update CPU tensors |
| `NATIVE_REFERENCE_ADAPTER` | Read-only native comparison adapter |

With those variables set, run `python -m pytest`. Gloo process-group tests
require a functioning local Gloo transport; the acceptance run uses Linux for
these tests. A reference comparison reported as skipped is not acceptance.
The actual four-process tests cover owner reduction, collective scheduling and
the public training session. They do not load the full H200 backbone.

GPU reproduction uses fresh output directories and the same checkpoints,
question plans and natural-text segments as their archives. Compare every
generated token and EOS status, every drift segment, and losses, gradients and
parameters for a complete four-QA-plus-raw cycle. Agreement of aggregate answer
scores alone is insufficient.

For exact GPU comparisons, use the same deterministic execution
settings in both reference and candidate processes. Set
`CUBLAS_WORKSPACE_CONFIG=:4096:8` before CUDA initializes and call
`torch.use_deterministic_algorithms(True)` before constructing either model.
Keep cuDNN deterministic and disable its benchmark mode. Default GPU execution
can produce different gradients when the unchanged reference is repeated;
that behavior must be recorded separately from the deterministic comparison.
