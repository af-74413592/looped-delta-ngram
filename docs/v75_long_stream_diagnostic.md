# V7.5 continuous long-stream diagnostic

[`scripts/v75_long_stream_diagnostic.py`](../scripts/v75_long_stream_diagnostic.py)
prepares a frozen source-only stream and, after training completes, evaluates
one chosen checkpoint under the fixed-prior baseline and the separate
`kappa1024_max_diagnostic` condition. The published V7.5 runtime and active
training protocol are unchanged. This addition has not launched an 8B run.

The existing [kappa diagnostic](v75_kappa_diagnostic.md) resets memory for each
original world. This protocol instead commits one uninterrupted stream with
one memory initialization per condition. Its default checkpoints are actual
write blocks 128, 512, 1024 and 1536. Every write contains exactly 128 source
token IDs, so the last boundary represents 196,608 source tokens and
N/kappa = 1.5. This exceeds kappa but is not evidence for N much greater than
kappa; larger boundaries require correspondingly more real input.

## Prepare without loading a model

```sh
python scripts/v75_long_stream_diagnostic.py prepare \
  --dataset DATA/original-worlds.jsonl \
  --split val --evaluation-role checkpoint_selection \
  --tokenizer LOCAL_MATCHING_TOKENIZER_DIRECTORY \
  --boundaries 128,512,1024,1536 \
  --early-tasks 2 --latest-tasks 2 \
  --out PLANS/v75-long-stream.json
```

The tokenizer must be an existing local directory. Loading uses
`local_files_only=True`, `trust_remote_code=False` and a fast tokenizer;
no model or network download is requested. A tokenizer from another model
must not be substituted without proving the tokenizer identity matches.

Only worlds in the explicit val/test split and existing evaluation role,
with at least one memory question, are selected. Missing latest/slot/retain
labels remain unlabelled; no role is inferred. The role selects
data and does not authorize checkpoint selection. Original file order and
source-block order are preserved. Each original source string receives the
published V7 line-boundary rendering, is tokenized once without special
tokens, and contributes its exact IDs to the stream. The combined IDs are
then cut into 128-token blocks. Questions, target answers and Recall text
are retained separately as QA annotations and are never appended to source.
There is no automatic repetition, padding, EOS or new separator.
The input is scanned incrementally and the shortest qualifying task prefix
that reaches the last boundary is selected. Later records are not loaded
or copied into the plan; the original file's full byte hash still binds
the input. This permits multi-GB source files without materializing every
unrelated training world in memory.

The requested boundaries must increase strictly and end beyond block 1024.
Preparation fails if there is insufficient genuine source or a boundary has
no completely written task. It never extends a short dataset by repeating it.
Tokens in the selected tasks beyond the last requested boundary are explicitly
counted as omitted, including any trailing partial block. These counts cover
only the selected task prefix; unscanned later records are not counted.
A task ending inside a write block
becomes queryable only after that whole block has committed. A task only
partly written by the final boundary is never queried.

The plan includes the original selected worlds, dataset hash, tokenizer
algorithm/chat-template identity, every source block's token interval, each
task's completion block, the exact token blocks and a fixed query schedule.
At every boundary, all questions from the earliest and latest fully written
tasks are selected. If both cohorts select the same task, each question is
run once and belongs to both cohorts. No question or checkpoint is chosen
using model results. The tokenizer and the full source-only reconstruction
are checked again against the checkpoint's actual tokenizer before writing.

Reblocking changes the original write boundaries. It can create n-grams
across original source strings or across tasks, and it changes the source
attention context. The plan explicitly records this distribution change.
The existing native encoding prefix is still used by the frozen encoder and
excluded from writable source addresses.

## Execute only after the current training run completes

```sh
python scripts/v75_long_stream_diagnostic.py execute \
  --plan PLANS/v75-long-stream.json \
  --config RUN/config.json --checkpoint RUN/best.pt \
  --training-summary RUN/summary.json \
  --out RESULTS/v75-long-stream --device cuda:0
```

Execution first applies the existing strict completion check: the summary
must report complete and match its adjacent `config.json`,
`method_contract.json` and the supplied checkpoint. An incomplete experiment
is rejected before any model is reconstructed. Existing output paths are
also rejected. This command is opt-in and is not scheduled automatically.

Each condition independently reconstructs the same checkpoint, disables the
source cache, and creates exactly one empty state for the entire stream.
Every block calls the original `encode(ids, state)`, original
`excess_pool.feature_quadruples`, and original `write_encoded_block`.
Consequently V7.5's first-input/repeat-output successor feature path and
within-block tail handling remain active. No call to the world/block helper
that initializes a new state is made at an intermediate boundary.

At a boundary, `question_loss` and question-only `generate_question` use the
current state. Full state fingerprints are checked separately after loss
and generation, including kappa exposures. Generation keeps the published
256-token cap, without forced answer/action prefix or vocabulary masking.
Teacher-forced loss is reported separately: the R answer sees its gold
Recall prefix during loss calculation, while free generation does not.
Parameter hashes, gradient buffers and frozen-backbone version counters
are checked for mutation. The next source write resumes the same state.

## Evidence and interpretation

The pair manifest binds the plan, script and diagnostic dependencies,
checkpoint reconstruction identity and completed training receipt. Each
condition produces:

- `outputs.jsonl`: exact questions, original references, unforced generated
  text, scores, teacher-forced CE, cohort membership, task age and read-only
  state fingerprint at the boundary.
- `boundaries.jsonl`: actual source-block clock, N/kappa, completed tasks,
  pre-collision exposure counts, current budget solver result, early-key
  occupancy and QA metrics for early/latest task cohorts.
- `memory_block_N.json`: the original full memory diagnostics, including
  budget/mask/score/norm distributions, surviving rows and storage. The
  kappa condition also reports prior and effective frequency costs.
- `exposures.json`: independent exact normalized-key block counts taken
  before collision resolution and pruning. The kappa state's counters must
  exactly match this independent audit at every write.
- `early_anchor.json` and the boundary metrics: rows belonging to key
  events whose endpoint is in the earliest tasks, captured at the first
  boundary; later same-address/same-key occupancy, vector changes and
  re-exposure counts. A deleted key that reappears can count as present;
  these measurements do not establish continuous row survival.
- `summary.json`: completion/failure, unchanged-parameter checks and hashes
  of measured output files.

Concatenating original tasks does not certify semantic independence.
Repeated names, dates and relations may introduce later contradictory
facts, while original questions and gold answers remain task-local.
The plan and every condition summary state this caveat explicitly. These
results measure interference under the frozen concatenation; they are not
a clean forgetting rate. Exact-key occupancy and vector changes do not
prove that the old answer remains stored. Original latest/slot/retain labels
remain declared labels; old per-world runtime slot audits are not reused
after reblocking, and observed roles are reported as unverified. A clean
retention experiment needs separately curated, nonconflicting task inputs
and an appropriate truth/provenance audit.

The kappa condition keeps B=10 and uses the previously documented maximum
of prior and posterior frequencies only in the budget solver. It retains
the training/inference mismatch, unchanged prior-based caps and lack of a
representation-drift guarantee. Neither condition trains or selects a
checkpoint, and CPU fixture checks are not 8B quality measurements.

CPU tests cover deterministic source-only planning, exact block counts,
insufficient-source rejection, partial task exclusion, future-query
prevention, semantic tamper detection, tokenizer identity, independent
checkpoint reconstruction, training-completion gating, actual tiny-Qwen
encoding/pooling/successor writes across query boundaries, complete state
read-only checks and early-key metric interpretation. Short native CPU
fixtures verify execution plumbing; they do not simulate a claimed full
1536-block 8B measurement.
