# Training and evaluation entry points

Use these entry points for the published **Qwen3-8B V7.5** implementation:

| Entry | Purpose |
| --- | --- |
| `train_v75.py` | Train or validate prepared inputs with the fixed V7.5 method switches. |
| `prepare_v75_simple_sample.py` | Select complete simple-family TRAIN/VAL mother groups from verified parent inputs. |
| `prepare_v75_simple_component.py` | Compile the once-only simple TRAIN component. |
| `prepare_v75_curriculum_inputs.py` | Freeze the slim QA schedule while preserving the original validation plan. |
| `v7_joint_inputs.py` | Bind intact QA updates to the causal raw-text stream. |
| `eval_v7_campaign.py` | Evaluate a completed run's selected checkpoint against its frozen test/drift plans. |
| `eval_v7_slot_retention.py` | Evaluate an explicit checkpoint for role/forgetting diagnostics. |

See the [8B guide](../docs/v75_8b.md) for prerequisites, commands, numerical
semantics and continuation constraints. Run an entry with `--help` to inspect
its arguments. Training and evaluation require separately verified model,
calibration and data artifacts.

The V7.5 trainer reuses earlier V4/V5/V6/V7 helpers for source encoding,
calibration, text contracts, scoring and checkpoint validation. Their filenames
are retained because imports and frozen source records depend on this layout.
They are a dependency closure; the older numbered training entry points are
not the canonical V7.5 command. Machine-specific deployment, SSH, supervision,
result collection and experiment launch scripts are not part of this release.

The existing offline P1 plotting/analysis tools also remain here. Qwen3.8's
new code lives in [`train/qwen38`](../src/looped_delta_ngram/train/qwen38);
it does not yet provide a full-model training command.

`benchmark_qwen38_row_lookup.py` measures the current Qwen3.8 row-index,
lookup and read paths on CPU or an explicitly selected CUDA device. It loads
no model. See the [training guide](../docs/qwen38_training.md) for its scope
and the full-update profiling still needed before a performance claim.
