# V7.5 opt-in kappa inference diagnostic

[`scripts/v75_kappa_diagnostic.py`](../scripts/v75_kappa_diagnostic.py) adds a
separate, post-training inference condition. It does not modify the published
V7.5 source files, the active 8B run, the default inference path or checkpoint
selection. No full-model diagnostic has been launched.

The CLI reconstructs the saved checkpoint through the existing strict config,
source, initialization and writer checks. It requires a matching training
`summary.json` whose status is `complete`, with its adjacent `config.json`
and `method_contract.json`. The adjacent config must be byte-identical to
`--config` and match the checkpoint's recorded config SHA256. The complete
adjacent method contract must equal the checkpoint's method contract;
matching the schedule, arm and runtime alone is insufficient. A different
run's completion summary cannot certify this checkpoint. A complete receipt
bundle may be copied to another directory if all three files retain their
contents; copying the summary alone or rewriting paths inside the config is
rejected. The script records the verified sidecar hashes.

An explicitly selected checkpoint from that completed experiment is evaluated
on the same fixed sample list in two output directories:

- `fixed_prior_baseline/`: original frozen natural-text frequencies.
- `kappa1024_max_diagnostic/`: the intervention below.

For an exact normalized 1–3-gram key j, let c_j count source write blocks in
which it appeared, once per block. N counts actual committed write blocks,
including partial and empty blocks. Every source event is counted before hash
collision resolution or budget pruning. Counters are separate from EMA write
counts, survive deletion/collision replacement, and belong to one independent
trajectory. The frequency used only by the original budget solver becomes

\[
p_j^{eff}=\max\left(\hat p_j,
  \frac{1024\hat p_j+c_j}{1024+N}\right).
\]

The original per-block q solver, masks, pruning, fixed EMA, source reads and
QA reads remain in use. This diagnostic does not add warm-start. Original
prior-based cap calculations keep their original frequency table. Generation
does not update the exposure history. The extension rejects grad-enabled
writes and migration of an already populated ordinary state, because its full
exposure history would be missing.

This is a training/inference frequency mismatch and is reported as such.
B=10 stays fixed as an intervention parameter, although changed frequency
costs change its interpretation. Effects need not be small on short streams:
a once-seen key with prior near 10^-6 has effective cost about 0.001 at N=10.
N much larger than 1024 is a long-stream distribution shift for this training
recipe. The offline prior uses natural 128-token segments; online source
blocks can be partial and differently distributed. Neither this weighted
budget nor its max rule proves big-K or small-k_i bounds. Any long-stream
protocol and representation-drift acceptance limits still need their own
frozen data and measurement artifacts.

Example after training has completed (paths must identify the actual frozen
artifacts; this command is not scheduled or executed automatically):

```sh
python scripts/v75_kappa_diagnostic.py \
  --enable-kappa-diagnostic \
  --config RUN/config.json --checkpoint RUN/best.pt \
  --training-summary RUN/summary.json \
  --dataset DATA/slot-retention.jsonl --split val \
  --evaluation-role checkpoint_selection --all-questions \
  --out RESULTS/v75-kappa-diagnostic --device cuda:0
```

`--evaluation-role` selects the dataset's existing labeled sample partition;
it does not authorize checkpoint selection. The pair manifest explicitly
sets `selection_uses_results=false` and `optimizer_steps=0`, binds checkpoint,
config, dataset, sample list and script hashes, and reports both condition
summaries. Existing output directories are rejected. The current evaluator
covers the existing labeled slot/retention QA format with unforced greedy
generation; this script does not create a long-stream dataset or a new
full-model evaluation suite.

CPU coverage includes actual tiny-backbone paired generation, the original
solver's forward behavior when effective frequencies equal priors, rare-key
cost changes, deduplication before collisions, pruning/rebirth, partial/empty
block accounting, fork/detach and owner isolation, inference-only guards,
completion-receipt identity (including different runs sharing a schedule),
complete-bundle copying and separate output paths. These are component
checks, not 8B quality or drift results.
