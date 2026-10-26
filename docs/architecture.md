# Architecture and experiment contract

## Execution

`Pilot` owns the frozen backbone and the original registered trainable modules. Splitting files does not add a module hierarchy or change state-dict names. `model/episode.py` contains the sole standard episode loop. A normalized episode has an identity, ordered facts, and ordered questions with targets and allowed answers. The `legacy_color` scoring format preserves the original complete-sentence color metric; generic questions retain their existing final-answer contract unless an explicit scoring profile selects Hotpot answer EM/F1.

Each episode starts with an empty sparse state. Facts are ordinary user turns, followed by questions. Without explicit `fact_targets`, the historical teacher-forced reply is `Noted. ` plus the actual fact. Hotpot episodes provide short title acknowledgements instead. Metadata about graph edges, required facts, and task families is retained for audit and scoring; it is not included in model inputs.

The original numerical boundaries are unchanged: external n-gram hash injection before decoder block 1, H1-driven association retrieval, optional F2, D2 writing from detached features, and D3 only after a completed reply. During free generation, D3 consumes actual generated reply tokens. Teacher-forced and free evaluation use independent states. The default loss is the mean of each turn's mean target-token cross-entropy, including EOS; explicit `loss_aggregation: balanced_turn_types` instead averages the fact-turn mean and question-turn mean. Memory resets between episodes, so this protocol does not evaluate persistent learning across episodes.

## Hotpot paragraph protocol

`hotpot_bridge_v1_train1600_val64_test256.json` selects 1,600 bridge examples from official train and disjoint sets of 64 validation and 256 internal test examples from official dev. The earlier dev16 feasibility sample is excluded from both dev-derived sets. Selection does not use answer values, gold supporting facts, or paragraph count. Every original paragraph, title, sentence, and its order is retained. Of the training examples, 1,594 have ten paragraphs, four have five, one has seven, and one has two; all 64 validation and 256 test examples have ten. The six source exceptions are preserved without changing IDs or adding paragraphs. `bridge` is a source task label, not proof that every question requires two reasoning steps.

Each fact user message contains its title and full paragraph followed by an instruction to reply with `Noted: <title>.`. The same message is used in teacher-forced training and free evaluation, and the title is already public in that paragraph. D1 writes from the complete user body, including the acknowledgement instruction. Training supplies the short reply as `fact_targets`; free evaluation generates the reply and commits D3 only after EOS, using the actual generated tokens rather than a substituted target.

The original question is followed by a short-answer instruction. Its single teacher target is the original answer, with no decomposition or support labels in the input. Regardless of the number of fact turns, `balanced_turn_types` gives half the episode loss to the mean fact-reply CE and half to the single question CE. Evaluation recomputes this objective per episode and selected question subgroup, retaining the unweighted turn mean as an auxiliary diagnostic. Since the single question ends the episode, its final D3 write has no later loss from which to receive a gradient; W3 can still train through earlier fact-reply writes used by later turns.

The two `hotpot_m1*` configurations keep this protocol identical and vary `input_mode` between recompose and hidden feedback. Their 3,200-update runs launched on 2026-10-27 (Asia/Shanghai), using immutable source revision `1d6fef9`, after both modes passed full-table forward/backward checks on the first sampled and longest training inputs. The actual saved initial states matched every original add-on tensor, with empty optimizer state. The `mixed_m1*` configurations remain 160-update registered-row, hard-retrieval, no-warmup reference recipes.

## Association candidate domain

New runs default to `retrieval_space: full_table`. The released 0.6B writer layout has two n-gram heads and 16,384 buckets per head, yielding 32,768 physical candidates. This capacity comes from the external memory configuration, not the language model's vocabulary. The reader scores every slot, including unwritten and zero-valued slots, with deterministic physical-ID tie breaking. Sparse storage is only a representation of the delta values: occupancy and recently written row lists do not mask retrieval candidates.

Dense retrieval softmax-weights every physical candidate. Hard retrieval chooses the eight highest-scoring physical rows and softmax-weights those eight. Mixed retrieval interpolates the dense and hard read distributions. Zero-valued rows still affect scores, selection, and normalization; full-table reading is therefore a mathematical change from historical registered-row reading.

`retrieval_space: registered` preserves the historical candidate list from sparse state. All saved original P1 v1/v2 training and evaluation used this restricted domain, including their dense and mixed phases. Checkpoints lacking the field load as `registered`; exact continuation preserves it. New stage boundaries can explicitly choose a different space, and checkpoints and initialization receipts record the actual protocol.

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

There is one optimizer/update loop. `StagePlan` selects the start/end counters, sampler origin, sampler seed, and schedule origin. A continuation retains the parent's schedule origin, total length, gate-warmup policy, and retrieval space; extending an 80-step run to global step 400 does not restart annealing.

Checkpoint-initialized curriculum and mixed stages retain weights and existing AdamW state while explicitly creating a new stage sampler. Enabling the previously frozen recall gate adds its parameters by name with fresh AdamW state, leaving every existing parameter's state unchanged. Checkpoints record global and sampler-local counters separately.

A mixed stage may instead declare `initialization: m1`. This loads the released, trained delta-ngram D1 writer into W1 and independent W2/W3 copies, uses the original initialization for the association modules, and creates a new AdamW optimizer at global step zero. It performs no checkpoint or optimizer restoration. The pre-update receipt checks actual writer tensor identity rather than relying only on a constructor load receipt.

M1-initialized runs default to `retrieval: anneal` and `gate_warmup: true`; new stages initialized from checkpoints default to hard retrieval without warmup. Explicit choices take precedence. Annealing uses dense, mixed, and hard retrieval over approximately the first quarter, second quarter, and final half of the stage. Gate warmup is independent: for a learned gate it forces recall open during the first quarter and does not train G during those forced-open updates. After warmup, G uses the learned straight-through path. A 3,200-update plan has 800 dense, 800 mixed, and 1,600 hard updates, with gate warmup on updates 1–800 when enabled.

Periodic evaluation saves and restores sampler, Python, Torch, and CUDA RNG states. Mixed training evaluates validation episodes; test selection is left to standalone evaluation.

## Baselines and scoring

The hop, mixed, and generic-episode baseline adapters share model loading, batched generation, artifact I/O, and the answer scorer used by memory-model evaluation. `baseline: generic` accepts the canonical episode list and uses every `baseline_facts` paragraph when supplied, otherwise every fact. Hotpot `baseline_facts` contain the original title and full text without the acknowledgement instruction. Task adapters retain their prompt and sample-selection conventions, and the common runner explicitly requests greedy generation with `frozen_batched_explicit_greedy_v2`. The original 18-token sentence-color helper retains its historical generation and scoring contract.

Ordinary generic answers retain `canonical_episode_answer_scoring_v1`. Hotpot questions explicitly select `scoring_profile: hotpot_answer_v1`, recorded as `hotpot_official_answer_full_reply_v1`. Final-answer accuracy uses official answer EM; `answer_f1` uses official token-overlap F1, including the special yes/no/noanswer rule. The complete decoded reply is scored without extracting an answer or expanding aliases. Strict normalized matching remains a separate auxiliary metric. No support prediction is requested, so this is answer-only evaluation rather than Hotpot support or joint scoring.

Sharing a scorer does not make full-context single-question prompting equivalent to the sequential memory conversation. Earlier baseline outputs that inherited generation defaults need regeneration for a matched protocol. Rescoring the 160 existing mixed-baseline replies under the canonical scorer changed no correctness decisions; this does not retroactively change how those replies were generated.

## Files and ownership

All active runtime code lives under `src/looped_delta_ngram`. Configuration files describe experiments; tests and regression references remain outside the runtime package. Run data, source snapshots, weights, and metrics stay in the experiment artifact directory. Existing historical snapshots are used as provenance evidence, not rewritten to resemble the new package.

## Diagnostic scope

The migrated probes retain their original experimental scope. `readout` explicitly requires the historical P1 v1 profile and compares its fixed recompose/feedback runs on four validation episodes. `gate_path`, `repetition`, and the audited `no_recall` probe retain their legacy color-turn checks. `distribution_gap` and `rollout_shift` compare legacy color trajectories; rollout additionally requires the saved `train_fit.json` reference. Use `ldn eval` for the general episode/condition interface. `m1_compat` is a CPU comparison against the checksum-verified published M1 runtime ZIP.
