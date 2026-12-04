# Memory-QA reporting and checkpoint selection

The 2026-11-14 policy reports **memory questions** as the headline result.
The frozen V7.5 validation cohort contains 208 memory questions, 56 questions
whose answer should be `unknown`, and 56 common-knowledge questions. Report
strict and lenient correct/total and accuracy for each group. The 320-question
aggregate remains diagnostic; it is not the memory headline.

Both arms use the same lenient parser: take the last complete `Answer:` line
if present; otherwise use the whole trimmed reply. Match the reference using
case folding and whitespace folding. A terminal period is removed only from
a pure numeric answer. Matching a substring is insufficient. Duplicate answer
lines and text after an answer remain diagnostics, consistent with the old
`loose_completed_answer_correct` rule. They do not silently introduce a new
lenient rule. Every scored answer must have normal EOS completion; truncation
or an unfinished reply scores zero even if an answer appears in the text.

Strict scores preserve the historical arm-specific output contracts: R uses
the direct `Answer:` or multiline `Recall:` grammar with one final answer;
X compares the entire reply. They remain useful format diagnostics, but they
are no longer the main selection criterion. The implementation is shared in
[`memory_qa_scoring.py`](../src/looped_delta_ngram/memory_qa_scoring.py).

## Validation-only selection

`lenient_macro` is the equal-weight mean of completed lenient accuracy over
the ten frozen strata: memory/absent/common for bAbI QA1, bAbI QA2 and
controlled relation/time, plus Hotpot memory. This is deliberately distinct
from headline memory micro accuracy. Preserve the original eligibility gate;
select only complete validation plans, and keep the earliest eligible step
on exact ties. Test output never chooses a checkpoint.

For the already running V7.5 experiment this is a **post-validation-review
amendment**, recorded in the [dated declaration](validation/v75_selection_amendment_20261114.json).
It must not be described as preregistered. Keep the original selection ledger
and best checkpoint unchanged. Reproduce its exact `macro_selection_accuracy`,
including its historical Hotpot official-EM exception. The newly calculated
`strict_macro` is an additional diagnostic, not a substitute for that old
selection. At finalization, retain both old-rule and lenient-rule selected
steps. If different, evaluate both using the same held-out test protocol and
publish both; if identical, run that checkpoint once with both labels.

## V7.5 offline commands

Run in the maintained repository, with the frozen training run mounted or
copied read-only. `SNAPSHOT/validation_plan.json` must preserve the frozen
plan's exact bytes. All new artifacts go outside the original run.

```powershell
python scripts/rescore_v75_evaluation.py --run SNAPSHOT/runs/R_seed17 --plan SNAPSHOT/validation_plan.json --declaration docs/validation/v75_selection_amendment_20261114.json --out NEW_OUTPUT/R
python scripts/rescore_v75_evaluation.py --run SNAPSHOT/runs/X_seed17 --plan SNAPSHOT/validation_plan.json --declaration docs/validation/v75_selection_amendment_20261114.json --out NEW_OUTPUT/X
```

These produce interim validation histories, new/old choices and required test
jobs. Repeat against a new snapshot/output directory after training completes,
adding `--final`; a prefix-run summary or incomplete run must not pass this
gate. `scripts/eval_v75_posthoc.py` verifies the final choice against validation
again and verifies the selected saved checkpoint bytes on CPU. Only its
explicit `--execute` option loads a model and runs the frozen test. It keeps
the original `best.pt`, ledger, evaluator and training source unchanged.
The evaluator also requires `--frozen-source` in both CPU-only and execute
modes. For the running experiment this is
`/data/codex-v75-slim-20261112/source_7df64644306c1ff3`; its 141 source hashes
were checked against both runs' contracts. The maintained repository is not
that complete original source tree. Bind the frozen runtime before importing
its checkpoint/model helpers, while keeping the new scorer and sidecars
separate. Use `--help` for the test plan, output and checkpoint arguments.

An interim winner can still change. Comparing the latest R and X validations
also requires noting their different training steps. Compare equal-step
curves and paired questions before attributing a gap to training quality.

## Native Qwen3.8

Use [`MemoryQAEvaluationQueue`](../src/looped_delta_ngram/train/qwen38/qa_evaluation.py)
in a new queue directory for the memory-QA endpoint. It fixes selection to
the ten-stratum `lenient_macro`, binds frozen references and scoring code,
stores per-question raw generation evidence, and recomputes aggregate scores.
The first valid checkpoint result remains the selection baseline; repeat
observations cannot replace it. Formal use retains required drift acceptance
and checkpoint/evaluation identity checks. The generic evaluation queue is
still available for other metrics and tasks.

[`evaluate_qwen38_memory_qa.py`](../scripts/evaluate_qwen38_memory_qa.py) provides
offline scoring and publication of existing raw generations to the native QA
queue. The generation producer must supply actual normal-EOS metadata and
checkpoint/evaluation identities. This code does not supply the native model
loader, full-model generator, frozen 3.8 data, or measured drift results.
Those remain prerequisites for a formal native experiment.
