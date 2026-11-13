# Looped Delta N-gram

Sparse, per-episode delta memory around a frozen language model. Facts and questions share one conversational execution path; memory reads and writes carry information between turns.

The P1 implementation supports historical checkpoints and a full-table association reader. New P1 runs default to all **2 × 16,384 = 32,768 physical slots**, including never-written and zero-valued slots. Historical P1 v1/v2 runs searched only registered rows; their results do not establish full-space retrieval. **Looped** describes feedback from memory to the model and back into memory. P1 has one association read per eligible turn, not repeated internal reasoning iterations.

## Current model versions

| Version | Entry and status |
| --- | --- |
| **Qwen3-8B V7.5** | [Training and data guide](docs/v75_8b.md), with the explicit `scripts/train_v75.py` entry. Fixed .99 bias-corrected EMA, first-input-then-output successor features, paired R/X readouts and the slim QA/raw recipe. Separate [post-training kappa inference diagnostic](docs/v75_kappa_diagnostic.md); default inference stays fixed-prior. |
| **Qwen3-0.6B V7.5 (planned)** | [Reserved adaptation](docs/v75_06b.md). Implementation and training follow completion of the current 8B V7.5 run; no 0.6B V7.5 run is launched. |
| **Qwen3.8 (partial native integration)** | [V7.5 counterpart](docs/qwen38_v75_correspondence.md): four features, E/U-next, fresh native/unigram target hidden widths 256/128 plus a zero-initialized unigram scalar bypass, native post-write state cap, K=2 slots, code-64/gamma, memory-aware callbacks and 4-QA/1-raw flow. Persistent-memory TBPTT keeps kappa=1024. [Training components](docs/qwen38_training.md) include array priors/exposures, budgets, resume and drift-gated evaluation. Real weights/data/calibration, distributed runtime, generation and native drift measurements remain open. |

The `ldn` commands and P1 configurations below retain the historical 0.6B P1 workflow;
the planned 0.6B V7.5 adaptation has not been implemented or validated yet.
Use the 8B guide for V7.5; its frozen input/calibration contracts and 4096-dimensional
memory are distinct from the Qwen3.8 native interface.

## Quick start

```bash
python -m pip install -e '.[test,plots]'
ldn --help
ldn train --config configs/p1_controlled80anneal.yaml --print-config
python -m pytest -q
```

For an already provisioned experiment environment, install with `python -m pip install -e . --no-deps` to keep its existing Torch and Transformers versions.

The P1 configurations require the locally cached **Qwen/Qwen3-0.6B** model at revision `c1899de289a04d12100db370d81485cdf75e47ca` and the checksum-pinned M1 release bundle. Model weights, generated datasets, and run artifacts live outside this repository.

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

## Writer design and training cost

See [the capacity and cost analysis](docs/writer_design/README.md) for the historical native writer baseline, token-embedding compatibility constraints, and the CPU-only cost calculator.

The [Qwen3.8 training implementation](docs/qwen38_training.md) connects two-bank writer events, EMA, differentiable budgets, sparse observed-bucket priors and native reads. An explicit candidate unigram branch joins the second-layer PLE output; `Qwen38ModelBinding` supplies the audited mcore forward/label interface for an already loaded, frozen evaluation-mode model. The backend executes lanes serially with separate attention, memory-read, write and feature masks. A combined CPU fixture exercises prior capture, fusion, both writer banks and exact update-boundary continuation.

The default tokenized stream keeps four QA updates (four independent owners each) followed by one single-article raw update. A separate retention stream keeps multiple tasks and old-task queries in one owner's memory within a single optimizer update. `TrainingSession` creates empty memory per update and checkpoints module/optimizer/RNG/cursor state. The new `LongStreamTrainingSession` preserves detached numerical memory, exposures, slots and q across explicit supervised windows and saves them in the same atomic checkpoint; old graphs stop at each update boundary. Actual weights/data/prior/curriculum calibration, EP/TP/PP/SP, generation and full-model validation remain unfinished. Scheduler, AMP scaler and custom cache restoration are unsupported; CUDA RNG is opt-in and has not been tested on CUDA.

The optional [frozen expert-code path](docs/qwen38_expert_codes.md) keeps active exact addresses first and permits same-owner/head fallback to a donor residual on a miss. It preserves receiving native T0 and caps the borrowed result against that receiving row. Separate no-memory router-code capture and index recovery are explicit; the path is disabled by default. Its [initial verification receipt](docs/validation/qwen38_expert_code_review.json) records 1912 offline tests passed and one optional tokenizer skip. The [single-run plan](docs/qwen38_scaling_plan.md) allows one formal 3.8 training trajectory, with fallback only after positive 8B zero-shot evidence and native calibration. Extra code forwards and final-checkpoint interventions count toward the compute budget.

The subsequent [compact-storage and exact-lookup review](docs/validation/qwen38_expert_efficiency_review.json) records 1968 offline tests passed. Persistent expert IDs use uint16 where their vocabulary fits, with validated v1 checkpoint migration; large owner/head groups use exact inverted postings. Code payload is four times smaller, while postings, cold rebuilds and temporary peaks are counted separately. The [preflight tool](scripts/benchmark_qwen38_expert.py) measures production address functions and can profile an explicit native backend. Actual GPU forward overhead and long-stream limits still require paired expert-off/on measurement before training.

The main writer uses freshly initialized two-layer MLPs with native hidden width 256 and unigram hidden width 128. Native returns the complete target T0 + f, with the final weight and bias of f exactly zero initially; complete-row score errors and alpha=.99 EMA remain unchanged. In method v5 the unigram final target layer also starts at zero, and native source/query reads require split precision: BF16 base projections plus a separate FP32 projection of the actual selected delta. The [v4 native initialization review](docs/validation/qwen38_native_zero_init_review.json) covers the earlier native-only change; the [v5 precision and initialization review](docs/validation/qwen38_read_precision_zero_init_review.json) records the two-bank zero state and required split reader. E/U-next still enters each hidden layer; unigram also adds `g * E/U[next]` before its target cap, with a shared linear scalar initialized to zero. The complete add-ons have 10,269,389 parameters. Explicit `compact` and `wide` controls omit the bypass; no Paper 2 D1 weights are imported. The [compact-bypass baseline receipt](docs/validation/qwen38_compact_bypass_review.json) records 1893 CPU tests passed and one optional tokenizer skip. Native EMA has an uncapped target and a required calibrated state bound, while zero-base unigram EMA uses capped targets. [Array corpus priors](docs/qwen38_array_priors.md), immutable leveled exposure arrays and cached per-row priors remove repeated Python whole-history rebuilds. Streaming reader backward and factorized head projections reduce saved activations; active-row state, budget scans and writer history still require explicit memory and window budgets. The [historical scaling review](docs/validation/qwen38_native_widths_scaling_review.json) records the preceding wide configuration's CPU evidence and limits.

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
scripts/        V7.5 training/data/evaluation entrypoints and their required helpers;
                offline plotting, report analysis, and source archiving
```

## Experiment stages

| Configuration | Stage | Purpose and status |
| --- | --- | --- |
| `p1_controlled80anneal.yaml` | Fresh | 80-update controlled-world recipe with dense-to-hard retrieval and a question-only gate. New runs use the full-table default. |
| `continue400.yaml` | Continue | Resume weights, AdamW, RNG, and sampler to global step 400. |
| `curriculum32to528.yaml` | Curriculum | Retain checkpoint state; start a declared sampler for 128 additional updates. |
| `mixed_m1_train.yaml` / `mixed_m1_h1_train.yaml` | Mixed | Historical-reference 160-update registered-row recipes: hard retrieval, learned G, no forced-open warmup. |
| `hotpot_m1_train.yaml` / `hotpot_m1_h1_train.yaml` | Mixed | Launched the 3,200-update full-table recompose/H1 pair from trained M1/D1, with retrieval annealing and forced-open gate warmup. |
| `hops_eval.yaml` | Evaluation | Evaluate independent relational episodes with the saved gate policy. |

Evaluation inherits the checkpoint's retrieval space and gate policy unless explicitly overridden. Checkpoints without a retrieval-space field use historical `registered` semantics. An exact continuation cannot change that space. To reproduce the historical fresh P1 candidate domain, explicitly set `retrieval_space: registered`; omitting it in a new run selects `full_table`. Add-on keys retain their original `mem.*` and `recall_projection.*` names.

Mixed stages accept `initialization: m1` or `initialization: checkpoint`. New M1 association modules default to retrieval annealing and gate warmup; new stages initialized from a trained checkpoint default to hard retrieval without warmup. Explicit settings take precedence. Initialization receipts verify the actual writer tensors and empty optimizer state before the first update.

The Hotpot pair uses `data/hotpot_bridge_v1_train1600_val64_test256.json`: 1,600 bridge examples from official training data, plus 64 validation and 256 internal test examples from official dev, excluding the earlier 16-example feasibility probe. Every example retains all source paragraphs in order: 1,594 training examples and all validation/test examples have ten; six training examples retain their original shorter contexts (four with five paragraphs, one with seven, one with two). IDs are not replaced and paragraphs are not fabricated. Each paragraph is followed by a short acknowledgement of its public title; the final question receives half of the episode loss and the mean paragraph-reply loss receives the other half. Both modes use the same data, initialization, sampling, and loss protocol. Both runs launched on 2026-10-27 (Asia/Shanghai) from immutable source revision `1d6fef9`, after full-table forward/backward checks on the first training sample and the longest training inputs. The observed preflight allocation peak was 18.60 GB; both saved initial states matched all 39 original add-on tensors exactly.

The completed `mixed_m1_v1_160` reference used registered rows and hard retrieval from the start; it reached 15/40 final-answer accuracy on its validation questions with the learned gate open on all evaluated turns. The restored `mixed_m1*` files describe that reference protocol rather than the Hotpot plan. `mixed_train.yaml` retains the older step-528 continuation recipe.

## Verification

The historical registered-row protocol passed the deterministic GPU refactor comparison for both the controlled task and the mixed-task adapter: two updates have **bit-identical losses, every trainable gradient, add-on weights, and AdamW state**. The saved step-528 checkpoint also produced identical token IDs, text, and EOS completion on four fixed six-turn episodes. These receipts establish packaging parity, not equivalence between registered-row and full-table retrieval. See [the regression receipt](docs/validation/gpu_refactor_comparison.json).

The unified CLI also passed an end-to-end comparison against the old training script, and a three-step run exactly matched a two-step run followed by one resumed step. See [the CLI and resume receipt](docs/validation/cli_gpu_comparison.json) and [the audit of 18 historical checkpoints](docs/validation/historical_checkpoint_audit.json).

All six evaluation conditions also reproduced the historical metrics and predictions exactly on that four-episode subset; see [the condition regression](docs/validation/evaluation_conditions_comparison.json).

At V7.5 publication, the local CPU suite passed **869 tests**, with one optional 0.6B tokenizer test skipped because its local model cache was absent. The suite includes V7.5 runtime/training/data checks, Qwen3.8 training-component tests and four optional checks against the installed native adapter/precision package. A separate V7.5 CPU comparison against the frozen experiment source matched both R/X arms exactly through four QA updates and one raw update, including all writer gradients/weights, AdamW state, RNG and memory fingerprints. See the [publication receipt](docs/validation/v75_publication.json). These CPU results do not establish full-model Qwen3.8 training or throughput.

The subsequent Qwen3.8 optimizer/queue review passed **900 CPU tests, 1 skipped**. The optimizer now requires an explicit direct or managed-adjoint backward recipe; numerical evaluation repeats are retained without replacing the first checkpoint-selection result. See the [review receipt](docs/validation/qwen38_training_review.json) and [training guide](docs/qwen38_training.md) for scope, shared-prefix reuse conditions and the pending H200 profiling.

The later writer/online, native-bridge, streaming-backward and drift-gate integration passed **1211 CPU tests, 1 skipped**. In matched CPU fixtures, direct, retained-graph adjoint and streaming updates agree through losses, gradients, clipping, Adam state and RNG. All 84 frozen V7.5 source hashes still match. See the [training-path receipt](docs/validation/qwen38_training_path_review.json); no full-model or GPU result is claimed.

The native callback backend, deterministic data stream and completed-update resume then passed **1359 CPU tests, 1 skipped**. The tiny native-adapter fixture resumes from the fourth QA update into raw and QA with exact module, Adam, cursor and CPU-RNG agreement. All 84 frozen V7.5 source hashes still match. See the [backend/resume receipt](docs/validation/qwen38_backend_resume_review.json); full-model fusion, distributed execution and CUDA continuation remain unvalidated.

Native model callbacks, candidate unigram fusion, sparse bucket-frequency priors and within-update retention curricula subsequently passed **1566 CPU tests, 1 skipped**. The joined tiny native stack learns both banks and the fusion gates while preserving the frozen model, and resumes exactly at update boundaries. The [native integration receipt](docs/validation/qwen38_native_fusion_retention_review.json) includes reference-source hashes. All 84 frozen V7.5 source files still match; no full-model, actual corpus or GPU run was performed.

Historical coverage also includes full-table candidate and gradient contracts, memory parity, canonical and Hotpot answer scoring, checkpoint loading, optimizer migration, sampler restoration, conditions, and diagnostic boundaries. The frozen legacy code exists only as a hashed test fixture; it is excluded from the installed package.

A bounded 12-update full-table diagnostic reduced zero-valued rows' mean QA read mass from 99.287% to 6.356% on the same training reference episode. This shows that AdamW can escape the initial dilution in that probe; it does not establish held-out QA accuracy. Its weights are diagnostic artifacts, not a formal training initialization or resumable checkpoint.

The hop, mixed, and `baseline: generic` adapters share one explicit-greedy generation engine. Hotpot questions declare `scoring_profile: hotpot_answer_v1`, using official answer EM/F1 on the complete reply while preserving strict matching as an auxiliary metric. Historical outputs with inherited generation defaults require regeneration for a matched comparison; rescoring the existing 160 mixed-baseline replies changed no correctness decisions.

On a fixed 16-example Hotpot bridge feasibility probe, the frozen 0.6B model scored 5/16 EM and 0.559157 F1 with all paragraphs, versus 0/16 EM and 0.133479 F1 with only the question. The earlier 16-example MuSiQue probe scored 0/16 full-context EM. These small probes inform task choice; they are not benchmark-wide or memory-model results.

On the separate fixed 64-question training-validation set, the frozen full-context baseline scored 9/64 EM (F1 0.266859), versus 1/64 EM (F1 0.039572) with only the question. This uses the shared generic baseline and official Hotpot answer profile. The 256 internal test questions were not evaluated during launch.

Read [the architecture and experiment contract](docs/architecture.md), [checkpoint compatibility](docs/checkpoints.md), and [known research limitations](docs/known_limitations.md) before interpreting results.
