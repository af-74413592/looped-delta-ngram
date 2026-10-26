# Checkpoint compatibility

## Historical files

The package preserves all 39 add-on state keys and tensor shapes, including `mem.W1.*`, `mem.W2.*`, `mem.W3.*`, the query/key/gate tensors, and `recall_projection.weight`. Loading validates every key, shape, and dtype before changing the model. A failed validation cannot leave a partially loaded model.

Historical checkpoint loading requires its adjacent `config.json` and `source_snapshot/`. Recorded historical hashes are checked against that snapshot, independently of the new package's source hashes. The reviewed P1 v1 and v2 profiles are recognized explicitly. Missing v1 defaults and optimizer parameter names are reconstructed only from a recognized source profile and recorded in the load receipt.

Raw `initial_addons.pt` dictionaries support weights-only loading; they cannot resume training without optimizer and RNG state. Final and intermediate training payloads retain their AdamW moments and counters. The compatibility audit covered all 18 historical checkpoint files available at migration time; the 13 payloads with training state also passed sampler reconstruction.

Old relative model and writer-bundle paths resolve against the original `runs/<run>/` artifact layout. A YAML `model` or `writer_bundle` value can explicitly select the corresponding local asset after a machine move. It does not change the expected model revision or add-on schema.

Loading an older profile proves origin and tensor compatibility, not numerical equivalence of every historical algorithm revision. The executable old/new parity result specifically compares the frozen v2 reference used for this refactor.

## Package files

New checkpoints use `format_version: 2` and keep the original add-on names. They additionally store package source hashes, optimizer parameter names, stage/sampler origins, schedule metadata, and full available RNG state. Each run saves `package_source_snapshot/` with its own manifest.

The default compatibility mode is `auto`: historical files use verified historical snapshots; package files use strict package verification. A changed package source manifest requires an explicit compatibility review instead of being silently accepted as an exact resume.

## Reproducing GPU parity

After running the CPU tests once to materialize the immutable reference:

```bash
python tests/refactor_regression.py \
  --legacy-root tmp/legacy_reference \
  --model /artifacts/models/Qwen3-0.6B \
  --writer-bundle /artifacts/legacy_m1 \
  --checkpoint /artifacts/runs/recompose_curriculum32_v2_step528/final_addons.pt \
  --controlled-data /artifacts/runs/recompose_controlled_v2/data.json \
  --mixed-data /artifacts/data/mixed_reasoning_v2.json \
  --out /artifacts/results/refactor_regression
```

The old and new implementations execute in separate processes with deterministic algorithms and fixed seeds. Comparisons use `torch.equal`, including every pre-clipping gradient and every optimizer tensor. The generated tensor dumps are intentionally excluded from Git; compact receipts are checked into `docs/validation/`.

`tests/evaluation_regression.py` additionally compares the unified evaluation CLI with all six historical controls. It accepts `--legacy-root`, `--model`, `--writer-bundle`, `--checkpoint`, and `--out`, and defaults to the first four saved validation episodes. Every historical metric and prediction field must match exactly; additional audit fields are permitted.
