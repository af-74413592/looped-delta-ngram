# Qwen3.8 Mean-Slot evaluation

Run one frozen R endpoint through four separate processes. This workflow uses
the [same evaluation protocol](../src/looped_delta_ngram/evaluation) as the
[8B runs](qwen8b_evaluation.md). Stage order, answer parsing, category weights,
control assignments and reference stages are shared. Tokenization, memory
writes and snapshot formats depend on the backbone.

| Command | Environment | Output |
| --- | --- | --- |
| `qwen38-eval plan` | CPU with the native tokenizer | Public query IDs, native measurement inputs and labels in separate files |
| `qwen38-eval export` | Native Megatron EP4 | Full continuations, frozen two-bank snapshots, drift and reference losses |
| `qwen38-eval export-vllm` | vLLM TP8 | Writable continuations, frozen two-bank snapshots, drift and reference losses |
| `qwen38-eval generate` | One driver using the prepared vLLM fork and TP workers | Greedy answer batches bound to the active snapshot |
| `qwen38-eval grade` | CPU with grading dependencies | Summary, per-question grades and source digests |

The equivalent Python entry point is `python -m looped_delta_ngram.qwen38.evaluation`.
Use the same checkout in each environment. Set `PYTHONPATH` to its absolute
`src` directory or install the package. Keep training inputs, checkpoint files,
the model verification receipt and outputs outside the repository. Use separate
output directories for each phase. Commands below use Bash.

## 1. Prepare a plan on CPU

Use the original [chain inputs and retention data](qwen8b_evaluation.md).
An existing verified `chain_inputs.json` is reusable across models.
To build it from the release, use `qwen8b-eval prepare` with the dataset,
seen64 input and output path described in that guide.

```bash
export REPO=/path/to/checkout
export PYTHONPATH="$REPO/src"
export BENCH=looped_delta_ngram.qwen38.evaluation
export WORK=/path/to/benchmark
export MODEL=/path/to/Qwen3.8-Flash-Next
export VERIFY=/path/to/model-verification.json
export RUN=/path/to/native-training-run
export DATA=/path/to/retention-data

python -m "$BENCH" plan --tokenizer "$MODEL" \
  --inputs /path/to/chain_inputs.json --data "$DATA" \
  --locomo /path/to/locomo10.json --out "$WORK/plan"
```

The tokenizer directory can be a local copy without weights. The plan checks
the native chat EOS and end-of-text IDs, 248046 and 248044. It passes each
original question to the training template with thinking disabled. The template
trims the user turn, while the source hash retains the original whitespace.
On the registered tokenizer the full plan has the following counts.

| Suite | Free generations | Additional native measurements |
| --- | ---: | ---: |
| Seven tasks | 6,208 | 35,000 sequential source writes |
| MATH | 256 | |
| HumanEval | 128 | |
| LoCoMo | 5,958 | 1,669 source blocks, 4,620 reference losses |
| Drift | 0 | 5,120 reference probes |
| Total | 12,550 | |

The full plan has 42 query groups at 18 memory states. The largest
prompt plus generation budget is 1,446 tokens and the longest native probe
including the reference is 946 tokens. Planning takes no model steps.

Select a subset with `--suite chain math code locomo drift`, listing just
the desired names. LoCoMo alone needs only the tokenizer and LoCoMo input.
All other suites need the seven-task inputs. MATH, code and drift also need
the retention data. Drift alone skips the generate phase.

## 2. Write and measure with one backend

### vLLM TP8 on eight A100s

Use the isolated vLLM environment for both export and generation. Run a
single Python driver per phase. Set `CAL` to the complete calibration
directory used to train the checkpoint. Prepare the fork once for the
absolute path of this checkout, as shown in section 3.

```bash
python -m "$BENCH" export-vllm --plan "$WORK/plan" --out "$WORK/live" \
  --model "$MODEL" --verification "$VERIFY" --fork "$WORK/fork" \
  --checkpoint "$RUN/final.pt" --calibration "$CAL" --tp 8 \
  --max-length 2048 --gpu-memory-utilization 0.73 --save-every 500

python -m "$BENCH" generate --plan "$WORK/plan" --export "$WORK/live" \
  --model "$MODEL" --verification "$VERIFY" --fork "$WORK/fork" \
  --tp 8 --batch-size 32 --max-length 2048 --gpu-memory-utilization 0.85 \
  --out "$WORK/decoded"
```

Use `--export "$WORK/live"` for grading. The training endpoint must include
its four embedded training payloads, config, latest marker, summary and
training log. The loader verifies these against the calibration, original
model identity and local verification receipt. The training rank files are
redundant for this path. If omitted during generation, TP follows the live
export or defaults to four for a native export.

The live driver issues one source prefill at a time. All ranks run the
backbone. Rank zero applies the update and owns both banks and the exposure
ledger. With the default `--sync rows`, each subsequent PLE lookup broadcasts
two FP32 tensors of shape [tokens, 2560], including zeros for misses. Every
lookup uses the current masks, including budget changes to previously written
rows. For a reference run use `--sync full` in a separate directory to
rebuild and hash full snapshots after each block.

At checkpoints and stage boundaries the workers verify a complete snapshot
against the leader's digest. Resume with the same command. The driver
retains the last complete intra-stage continuation until its replacement
is published. A completed state contains `writer.pt` for further writes and
`snapshot.pt` for decoding. F0 and each conversation reset the trajectory.
The seven tasks share one cumulative block clock. Separate runs may differ
in floating-point reductions even if their answers match.

For drift, the prompt-only forward records all 48 layers after the delayed
MLP residual addition, the collapsed head and full vocabulary logits. The
driver checks the greedy token against those logits. A separate prefill with
the reference suffix scores the targets without appending EOS. The native
and live paths use the same drift, KL and LoCoMo loss aggregation.

### Native Megatron EP4

Use a training run with its original config, prepared data, calibration and
committed final checkpoint. The four ranks share a filesystem. The assignment
of source blocks to states is fixed before any native calls.

```bash
torchrun --standalone --nproc-per-node=4 --module "$BENCH" export \
  --plan "$WORK/plan" --run "$RUN" --checkpoint "$RUN/final.pt" \
  --out "$WORK/native"
```

Use `--config` to override `$RUN/config.json`. The native loader checks model
identity, calibration and the training endpoint. This path supports ordinary
two-bank Mean-Slot. Expert fallback has no equivalent in the frozen snapshot
and is rejected.

F0 is empty. F1 through F7 each append one task in the registered order.
Each LoCoMo conversation starts empty. Only source blocks enter the writer.
Under `states/NAME/`, `native.pt` preserves writer and controller state for
continuation. `snapshot.pt` contains effective FP32 residuals for decoding.
The native phase preserves both files and checks the state across all ranks.
Rank zero logs the write count, stage size and elapsed seconds every 500
blocks. Resume still starts from the last committed stage.

For reference measurements the ranks handle different questions in a
synchronized wave and discard any padding. Drift stores the final prompt
position separately from the teacher-forced pass. Decoder RMS covers the
four residual streams. Head RMS uses the collapsed representation. KL is
reference to current. General probes use F0 as the baseline. Task probes
use F0 before acquisition and their own Fi thereafter. LoCoMo reports both
direct answer-line NLL and answer-only NLL without EOS. Reference tensors
remain on disk for restart and verification.

## 3. Generate with a fixed snapshot

End the native process first. Use the isolated vLLM 0.30.0 environment and
the fork created by the [native serving commands](native_mean_slot.md).
The original installation stays intact. Create the fork once in a fresh
directory. Reuse it if its source and helper digests still match.

```bash
python -m looped_delta_ngram.qwen38.mean_slot prepare-vllm-fork \
  --source-package /path/to/site-packages/vllm --out "$WORK/fork"

python -m "$BENCH" generate --plan "$WORK/plan" --export "$WORK/native" \
  --model "$MODEL" --verification "$VERIFY" --fork "$WORK/fork" \
  --tp 4 --batch-size 32 --max-length 2048 --out "$WORK/decoded"
```

Start one fresh Python driver for generation. It loads the verified fork before
importing vLLM, keeps the engine resident, and groups all questions using the
same snapshot. Prefix caching is disabled. The scheduler and workers must be
idle before a switch. Each TP rank checks the snapshot identity, digests and
precision settings. A failed swap invalidates the engine. Restart the process
with the same command to reuse complete batches.

Decoding reads `requests.json` and the committed snapshot bindings. The
native source blocks, references and grading keys do not enter the prompts.
MATH starts with eight format checks per endpoint, counted once. Only a new
F0 pilot must pass before its first batch is committed. A failed pilot can
be regenerated on restart. F7 format losses remain in the evaluation.
Both endpoints report diagnostics in `summary.json` and `math/paired.json`.
MATH allows 1,024 new tokens. HumanEval retains its original text stops.
The earliest completed stop wins, with ties resolved in list order. R questions and
HumanEval have a 256-token ceiling. LoCoMo always uses the native R template
for self, empty and donor.

## 4. Verify and grade on CPU

Install `.[eval]` in a separate CPU environment. Follow the
[WASI controls](qwen8b_grading.md) before scoring HumanEval.

```bash
python -m "$BENCH" grade --plan "$WORK/plan" --export "$WORK/native" \
  --generations "$WORK/decoded" --data "$DATA" \
  --runtime "$ASSETS/python-3.12.0.wasm" --validation "$ASSETS/validation" \
  --out "$WORK/grades"
```

Use `--suite` to grade a subset of the plan. Only code requires the WASI
options. For drift alone omit `--generations`. Each grade destination must be
new. Inspect `summary.json` for the job binding, per-suite metrics and file
digests. The chain exports counts by task, before/after/final comparisons
and per-stage predictions. LoCoMo exports paired conversation estimates,
abstention on category 5, Recall diagnostics and compressed question rows.
MATH and code retain F0 and F7 traces and paired transitions.

## TP8 compatibility check

Use a fresh output directory, the local verification receipt, and a fork
prepared for this checkout. The fork manifest includes absolute helper paths.
Set `REFERENCE` to a previous verification directory containing
`selected_cases.json`, `tier_b_report.json` and `tier_a_report.json`.
Use the original calibration directory for `CAL`. Run from the repository
root in the isolated vLLM environment.

```bash
TP8=(--tp 8 --model "$MODEL" --verification "$VERIFY" --fork "$WORK/fork"
     --max-length 2048 --gpu-memory-utilization 0.85 --out "$WORK/probe")
python tools/verify_qwen38_vllm.py "${TP8[@]}" live \
  --calibration "$CAL" --checkpoint "$RUN/final.pt" --cases "$REFERENCE/selected_cases.json"
python tools/verify_qwen38_vllm.py "${TP8[@]}" fixed \
  --batch-size 32 --requests "$WORK/plan/requests.json"
python tools/compare_qwen38_vllm.py --reference "$REFERENCE" \
  --candidate "$WORK/probe" --out "$WORK/comparison.json"
```

The live process writes one block per request and checks a read-only reload.
The fixed process runs paired prompts across empty, A, B and empty, using
the same engine as `generate`. The optional public request file adds a
HumanEval batch and two MATH questions at F0. The comparator separately
reports raw token agreement, text agreement and memory content hashes.
Within-run snapshot inconsistencies fail the comparison. Cross-device
differences are recorded for inspection. This probe does not change the
EP4 requirement for the full native export.

## Reproduction checks

```bash
python -m pytest -q tests/qwen38_eval tests/qwen8b_eval tests/test_native_vllm.py
python tools/audit_tree.py
```

External fixtures use the [8B environment variables](qwen8b_evaluation.md)
plus `QWEN38_TOKENIZER` and optionally `QWEN38_VLLM_SOURCE` for the archived
vLLM source directory. Multi-process Gloo checks run on Linux. The full
offline integration test uses real inputs with a simulated writer and
fixed responses to check ordering, grouping, interrupted generation, resume
and scoring. It cannot establish GPU throughput or accuracy on the full run.
