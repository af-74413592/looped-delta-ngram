# Frozen Qwen3-8B evaluation

The same commands work for Mean-Slot and Bucket-Delta. The chain measures
answer accuracy as memory accumulates. A separate read-only run measures
drift, generates endpoint answers and builds independent LoCoMo memories.

```bash
python -m pip install -e '.[eval,test]'
qwen8b-eval --help
```

The equivalent module entry point is
`python -m looped_delta_ngram.qwen8b.evaluation`. Each subcommand accepts
`--help`. The examples use Bash and paths outside the source tree.

## Inputs and checkpoints

Keep the original release files, tokenizer, model weights, calibration files,
and output directories external. This protocol fixes the endpoint at step
48,322. The [checkpoint and preparation digests](../src/looped_delta_ngram/qwen8b/evaluation/chain.py)
identify the accepted R and X runs. The downstream suites use the R runs.
Keep the paths referenced in training configs and preparation manifests
accessible when loading a checkpoint. Use absolute paths for new chains.

| Variable | File or directory |
| --- | --- |
| `CHAIN_DATASET` | Released seven_tasks component, including its manifest |
| `CHAIN_SEEN` | Released seen64.json with the fixed support selection |
| `MEAN_RUN`, `MEAN_CHECKPOINT` | Mean-Slot run containing config.json and the matching R checkpoint |
| `BUCKET_PREPARED`, `BUCKET_CHECKPOINT` | Bucket-Delta prepared_formal_R.json and the matching R checkpoint |
| `QWEN8B_DATA` | Root of the [two retention directories](../src/looped_delta_ngram/qwen8b/evaluation/compat/retention.py) |
| `LOCOMO_DATA` | Original locomo10.json with all ten conversations |
| `CHAIN_TOKENIZER` | Local Qwen3 tokenizer directory for offline scoring and tests |

## Build and run the seven-task chain

Start with a fresh location. Skip this step for an existing, complete chain.
The preparation command refuses to overwrite an input file.

```bash
export CHAIN=/path/to/chains
export OUT=/path/to/evaluations
export CHAIN_INPUTS="$CHAIN/inputs/chain_inputs.json"
qwen8b-eval prepare --dataset "$CHAIN_DATASET" --seen "$CHAIN_SEEN" --output "$CHAIN_INPUTS"
INPUT_SHA=77e9cef61dedb9d2b6f2cd8e98fd7df0fdfd338378f8e27c71dbb9d2bb7bbe14

qwen8b-eval chain --method mean_slot --arm R --device cuda:0 \
  --run-dir "$MEAN_RUN" --checkpoint "$MEAN_CHECKPOINT" \
  --inputs "$CHAIN_INPUTS" --inputs-sha256 "$INPUT_SHA" --out "$CHAIN/mean_slot_R"

qwen8b-eval chain --method bucket_delta --arm R --device cuda:0 \
  --prepared "$BUCKET_PREPARED" --checkpoint "$BUCKET_CHECKPOINT" \
  --inputs "$CHAIN_INPUTS" --inputs-sha256 "$INPUT_SHA" --out "$CHAIN/bucket_delta_R"
```

The hash above identifies the canonical content reported by `prepare`.
F0 has empty memory. Each stage adds 5,000 sources in the order SME, NAV,
HYE, AFB, SQI, MKD, AMH. Every stage evaluates all 448 held-out questions.
F0 also evaluates all 448 seen questions before any writes. Later stages
evaluate 64 seen questions per learned task and, at F1 through F6, the next
task's 64 seen questions just before writing it.

Each method directory has a `run.json`, per-stage `predictions.jsonl`,
`summary.json` and `done.json`, saved states at F1 through F7, and a
`final_summary.json` with acquisition and retention tables. Stage scores are
counts. Divide by the corresponding `n` for rates. Exact and normalized
matches require a completed answer. Use `--stop-after-stage` to pause, then
repeat the same chain command without that option. `--native` disables the
optional acceleration hooks. A resumed chain must use the same mode.

Use `addresses --inputs "$CHAIN_INPUTS" --tokenizer "$CHAIN_TOKENIZER" --output FILE`
for the optional CPU address simulation and tiny model timings. It omits
budget pruning. Its key survival statistics do not measure answer quality.

## Evaluate a completed R chain

```bash
qwen8b-eval audit-probes --data "$QWEN8B_DATA"
for METHOD in mean_slot bucket_delta; do
  qwen8b-eval run --method "$METHOD" --chain-root "$CHAIN" --out "$OUT" \
    --device cuda:0 --data "$QWEN8B_DATA" --locomo "$LOCOMO_DATA" \
    --suite drift math code locomo --locomo-scores "$OUT/grades/$METHOD/locomo"
done
```

The example runs the two methods sequentially. For a single suite, use
`--suite math`, `--suite code`, `--suite drift` or `--suite locomo`. Only
LoCoMo needs `--locomo` and accepts `--locomo-scores`. The other suites need
`--data`. With no suite selection, all four run.

The runner verifies the chain inputs, source run, full stage history,
checkpoint, predictions, scores and state receipts. In addition to chains
from the installed source, it accepts the [two pinned original R runs](../src/looped_delta_ngram/qwen8b/evaluation/compat/chain_receipts.py).
Keep the complete chain directory, including its lock file. The output root
must be separate from the chain. A job under `$OUT/$METHOD` binds its suites,
source digests, prompt hashes, runtime and state identities in `job.json`.
Repeat the same command to resume. Choose a new output root when changing
the suite set, runtime or code. The runner checks committed artifacts before
reuse. It rejects mismatches and checks that reads leave memory unchanged.

| Suite | Measurement | Files below the method directory |
| --- | --- | --- |
| Drift | 128 MATH, 64 HumanEval and 448 task probes at F0 through F7 | `drift_summary.json`, `drift/F*/GROUP/result.json` |
| MATH | 128 non-thinking chat completions at each endpoint, up to 1,024 new tokens | `answers/F*/math/trace.jsonl` |
| HumanEval | 64 raw code completions at each endpoint, up to 256 new tokens | `answers/F*/code/trace.jsonl` |
| LoCoMo | 1,986 original questions under self, empty and donor | `worlds/`, `locomo/`, `locomo_summary.json` |

### Reading the metrics

* **Drift.** General probes use the original raw prompt and separate reference
  encoding for teacher forcing. Their baseline is F0. Each task uses the R prompt
  and the first registered answer with its answer label. Its baseline switches
  from F0 to the just-written state Fi once learned. The output includes the
  reference stage, prompt-end decoder and LM head input relative RMS, reference
  to current KL, top-1 flip rate, and both token-weighted and per-question NLL
  in nats. RMS uses the square root of the ratio of summed squares. Reference
  tensors are retained on disk for resuming.
* **Endpoint accuracy.** MATH uses a concise boxed-answer instruction with
  thinking disabled. The first eight responses at each endpoint must have at
  least six terminal answers and at most two truncations. They count once in
  the 128. HumanEval keeps the raw function prefix and registered text stops.
  Both decoders stop on token 151643 or 151645. References are kept out of
  generation. Use [the CPU grading guide](qwen8b_grading.md) to obtain paired
  accuracy, pass@1 and transitions. The code scorer requires a validated WASI
  runtime.
* **LoCoMo.** Each conversation starts with empty memory. Only dated sessions
  and captions are written, totaling 1,623 blocks. The native R question prompt
  is identical across conditions. Self uses that conversation, empty has no
  writes, and donor uses a fixed other conversation. The limit is 256 new tokens.
  Only the final explicit answer field at normal EOS can score. The main F1
  covers 1,540 questions in categories 1 to 4. Category 5 measures abstention
  on 446 questions, including `unknown`. Recall header frequency, reference
  mentions within the recall section, teacher-forced answer NLL and paired
  conversation bootstrap intervals are reported separately.

### CPU grading

```bash
METHOD=mean_slot
qwen8b-eval grade --input "$OUT/$METHOD" --data "$QWEN8B_DATA" \
  --suite math --output "$OUT/grades/$METHOD/math"

# For a run without inline LoCoMo scoring, or a separate verification export
qwen8b-eval locomo-grade --root "$OUT/$METHOD" --locomo "$LOCOMO_DATA" \
  --tokenizer "$CHAIN_TOKENIZER" --out "$OUT/grades/$METHOD/locomo-check"
```

Standalone grading commands require a fresh destination. Math and code grades
include `paired.json` and both endpoint traces. LoCoMo writes `summary.json`,
`paired.json`, `questions.jsonl.gz` and `verification.json`. The inline
`--locomo-scores` option verifies an existing export on resume.

## Offline checks

```bash
python -m pytest -q tests/qwen8b_eval
python tools/audit_tree.py
```

Tests with external inputs skip if their paths are unset. Export the input
variables above, `CHAIN_INPUTS`, and `CHAIN_PREPARED_DIR` with the R and X
preparation files for chain tests. Set `QWEN8B_WASI_RUNTIME` and
`QWEN8B_WASI_VALIDATION` for code controls. `QWEN8B_GRADING_PYTHON` can select a
separate scoring interpreter. Tiny Qwen3 tests exercise both readers on CPU
with random weights and never measure 8B performance.
