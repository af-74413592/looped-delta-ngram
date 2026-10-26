# Looped Delta N-gram

Sparse, per-episode delta memory around a frozen language model. Facts and questions share one conversational execution path; memory reads and writes carry information between turns.

The package preserves the existing P1 mechanism and checkpoints. **Looped** describes the feedback from memory to the model and back into memory. The current implementation performs one association read per eligible turn; the name does not imply repeated internal reasoning iterations.

## Quick start

```bash
python -m pip install -e '.[test]'
ldn --help
ldn train --config configs/p1_controlled80anneal.yaml --print-config
python -m pytest -q
```

For an already provisioned experiment environment, install with `python -m pip install -e . --no-deps` to keep its existing Torch and Transformers versions.

Training requires the locally cached **Qwen/Qwen3-0.6B** model at revision `c1899de289a04d12100db370d81485cdf75e47ca` and the checksum-pinned M1 release bundle. Model weights, generated datasets, and run artifacts live outside this repository.

The example configurations use the sibling `looped-delta-ngram-p1` artifact directory. Override it when working elsewhere:

```bash
export LDN_EXPERIMENT_ROOT=/path/to/experiment-artifacts
ldn train --config configs/p1_controlled80anneal.yaml
ldn eval --config configs/checkpoint528_eval.yaml
ldn diagnose --config configs/gate_path.yaml
ldn data --config configs/mixed_data.yaml
```

In PowerShell, set `$env:LDN_EXPERIMENT_ROOT = 'C:\path\to\experiment-artifacts'`. Paths are resolved relative to the YAML file, or its `experiment_root`; they do not depend on the shell's current directory. Every run uses a new output directory.

## One package, four commands

| Command | Responsibility |
| --- | --- |
| `ldn train --config ...` | One optimizer loop; stage configuration controls initialization, sampling, and scheduling. |
| `ldn eval --config ...` | Shared teacher-forced and free-generation evaluation, including full-context baselines. |
| `ldn diagnose --config ...` | Gate, retrieval, provenance, readout, rollout, and distribution diagnostics. |
| `ldn data --config ...` | Deterministic world, hop, curriculum, and mixed-task generation. |

`python -m looped_delta_ngram` is equivalent to `ldn`. Add `--print-config` to validate a configuration and inspect resolved paths without running it.

## Layout

```text
src/looped_delta_ngram/
  cli.py, config.py
  memory/       state, sparse table, writers, retrieval, strict M1 loading
  model/        frozen backbone, recall gate, one episode loop
  data/         common schema and deterministic task generators
  train/        one update loop, stage plans, schedules, checkpoint compatibility
  eval/         shared conditions, scoring, evaluation, full-context baselines
  diagnostics/  focused mechanism and trajectory probes
  utils/        artifact I/O and reproducible RNG handling
configs/        declarative experiments
tests/          CPU contracts and isolated GPU regression harness
docs/           protocol, compatibility, and validation receipts
scripts/        offline plotting, report analysis, and source archiving
```

## Experiment stages

| Configuration | Stage | Historical protocol |
| --- | --- | --- |
| `p1_controlled80anneal.yaml` | Fresh | 80 updates, controlled worlds, dense-to-hard retrieval, question-only gate. |
| `continue400.yaml` | Continue | Resume weights, AdamW, RNG, and sampler to global step 400. |
| `curriculum32to528.yaml` | Curriculum | Retain checkpoint state; start a declared sampler for 128 additional updates. |
| `mixed_m1_train.yaml` | Mixed | Start from the trained delta-ngram M1/D1 writer, with fresh association modules and AdamW; learned G from the first update. |
| `hops_eval.yaml` | Evaluation | Evaluate independent relational episodes with the saved gate policy. |

Evaluation inherits the checkpoint's gate policy unless the YAML explicitly overrides it. Add-on keys retain their original `mem.*` and `recall_projection.*` names; no conversion is necessary.

Mixed stages accept `initialization: m1` or `initialization: checkpoint`. The current mixed-task run uses `mixed_m1_train.yaml`: 160 updates from the trained M1 writer, without the fitted color-task weights. `mixed_train.yaml` retains the earlier step-528 continuation recipe as a reference. Initialization receipts verify the actual writer tensors and empty optimizer state before the first update.

## Verification

The deterministic GPU comparison passed for both the original controlled task and the mixed-task adapter: two updates have **bit-identical losses, every trainable gradient, add-on weights, and AdamW state**. The saved step-528 checkpoint also produced identical token IDs, text, and EOS completion on four fixed six-turn episodes. See [the regression receipt](docs/validation/gpu_refactor_comparison.json).

The unified CLI also passed an end-to-end comparison against the old training script, and a three-step run exactly matched a two-step run followed by one resumed step. See [the CLI and resume receipt](docs/validation/cli_gpu_comparison.json) and [the audit of 18 historical checkpoints](docs/validation/historical_checkpoint_audit.json).

All six evaluation conditions also reproduced the historical metrics and predictions exactly on that four-episode subset; see [the condition regression](docs/validation/evaluation_conditions_comparison.json).

All **189 CPU tests passed**, covering memory parity, data and scoring parity, checkpoint loading, optimizer migration, sampler restoration, conditions, and diagnostic boundaries. The frozen legacy code exists only as a hashed test fixture; it is excluded from the installed package.

Read [the architecture and experiment contract](docs/architecture.md), [checkpoint compatibility](docs/checkpoints.md), and [known research limitations](docs/known_limitations.md) before interpreting results.
