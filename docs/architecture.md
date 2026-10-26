# Architecture and experiment contract

## Execution

`Pilot` owns the frozen backbone and the original registered trainable modules. Splitting files does not add a module hierarchy or change state-dict names. `model/episode.py` contains the sole standard episode loop. A normalized episode has an identity, ordered facts, and ordered questions with targets and allowed answers. The `legacy_color` scoring format preserves the original complete-sentence color metric; generic questions use the existing explicit final-answer parser.

Each episode starts with an empty sparse state. Facts are ordinary user turns with `Noted. ` plus the actual fact as their teacher-forced response. Questions follow the facts. Metadata about graph edges, required facts, and task families is retained for audit and scoring; it is not included in model inputs.

The original numerical boundaries are unchanged: native n-gram injection before decoder block 1, H1-driven association retrieval, optional F2, D2 writing from detached features, and D3 only after a completed reply. During free generation, D3 consumes actual generated reply tokens. Teacher-forced and free evaluation use independent states. Loss is the mean of each turn's mean target-token cross-entropy, including EOS.

## Conditions

Both training-time evaluation and `ldn eval` call `eval.evaluate.evaluate`, which invokes the same condition registry used by the episode loop.

| Condition | Effect |
| --- | --- |
| `correct` | Normal episode execution. |
| `zero` | Zero registered historical delta values once, immediately before the first question. Preserve row registry and counters; subsequent writes remain active. |
| `mismatch` | Rotate whole-word color assignments in facts. Fact reply targets follow the changed facts; question targets retain the original labels. |
| `no_recall` | Disable association retrieval, F2, and D2; retain native reads, D1, and EOS-gated D3. |
| `no_d2` | Disable D2 writes. |
| `no_d3` | Disable D3 writes. |

`mismatch` reproduces the legacy color intervention; it is not a general counterfactual operator for arbitrary numeric or relational tasks. Its teacher-forced CE uses original question targets, while the separate counterfactual metric checks the changed color assignment. Aligned recolored training evaluations transform facts and labels together through `counterfactual_samples`.

An intervention restores temporary model flags even if evaluation fails. Plain `correct`, `zero`, or `mismatch` does not erase an independently requested ablation.

## Training stages

There is one optimizer/update loop. `StagePlan` selects the start/end counters, sampler origin, sampler seed, and schedule origin. Fresh runs preserve the historical seed, optimizer group order, learning rates, clipping, and annealing. A continuation retains the parent's schedule origin and total length; extending an 80-step run to global step 400 does not restart annealing.

Curriculum and mixed stages retain weights and existing AdamW state while explicitly creating a new stage sampler. Enabling the previously frozen recall gate adds its parameters by name with fresh AdamW state, leaving every existing parameter's state unchanged. Checkpoints record global and sampler-local counters separately.

A mixed stage may instead declare `initialization: m1`. This loads the released, trained delta-ngram D1 writer into W1 and independent W2/W3 copies, uses the original initialization for the association modules, and creates a new AdamW optimizer at global step zero. It performs no checkpoint or optimizer restoration. The mixed-task protocol still uses learned G without forced-open warmup, hard retrieval, and validation-only evaluation during training. The pre-update receipt checks actual writer tensor identity rather than relying only on a constructor load receipt.

Periodic evaluation saves and restores sampler, Python, Torch, and CUDA RNG states. Mixed training evaluates validation episodes; test selection is left to standalone evaluation.

## Files and ownership

All active runtime code lives under `src/looped_delta_ngram`. Configuration files describe experiments; tests and regression references remain outside the runtime package. Run data, source snapshots, weights, and metrics stay in the experiment artifact directory. Existing historical snapshots are used as provenance evidence, not rewritten to resemble the new package.

## Diagnostic scope

The migrated probes retain their original experimental scope. `readout` explicitly requires the historical P1 v1 profile and compares its fixed recompose/feedback runs on four validation episodes. `gate_path`, `repetition`, and the audited `no_recall` probe retain their legacy color-turn checks. `distribution_gap` and `rollout_shift` compare legacy color trajectories; rollout additionally requires the saved `train_fit.json` reference. Use `ldn eval` for the general episode/condition interface. `m1_compat` is a CPU comparison against the checksum-verified published M1 runtime ZIP.
