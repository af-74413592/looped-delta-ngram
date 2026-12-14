---
title: Qwen3-8B Sparse Memory
sdk: gradio
sdk_version: "6.9.0"
python_version: "3.12"
app_file: app.py
---

# Looped Delta N-gram

**Qwen3-8B · Gradio and Hugging Face Spaces**

[中文部署指南](docs/qwen8b_space.md) · [English deployment guide](docs/qwen8b_space.en.md)

界面默认使用中文。点击 **English** 即可切换语言，已有对话、记忆和模型提示模板保持不变。

本地先运行 `python -m pip install -r requirements-space.txt`，再运行
`python app.py --bundle ./bundle`，把 `./bundle` 换成模型包目录或 Hub 仓库 ID。
Space 由上方的 SDK 配置安装 Gradio 6.9.0，根目录 `requirements.txt` 提供推理依赖。

The interface opens in Chinese. Select **English** to switch languages while
keeping your conversation, memory and prompt templates intact. The guides cover
R-arm adapter export, `QWEN8B_BUNDLE` and local or hosted deployment.

For local use, install `python -m pip install -r requirements-space.txt` and
run `python app.py --bundle <local-directory-or-Hub-repo-ID>`. On Spaces,
the SDK version above supplies Gradio 6.9.0. The root `requirements.txt`
contains the inference dependencies shared by both installations.

This library contains three memory models for frozen language backbones. Every
method uses source-only writes and query-time reads. Training supervises all
target tokens with ordinary cross entropy.

| Package | Memory | Trainable parameters |
| --- | --- | --- |
| `qwen8b.mean_slot` | One full-width residual per verified exact key; arithmetic block means | 6,304,355 |
| `qwen8b.bucket_delta` | Two directional heads with homogeneous factored values | 5,855,717 |
| `qwen38.mean_slot` | Native PLE residuals and a unigram residual bank | 8,626,501 |

`common` owns token normalization, document-frequency priors, differentiable
FP64 frequency budgets, R/X question-only prompts, strict/lenient/normalized
answer scoring, and natural-text distribution drift. `compat` reads existing
checkpoint and data envelopes. Compatibility does not select a different
model or loosen tensor loading.

Install with `python -m pip install -e '.[test]'`. Run `python -m pytest` for
CPU checks and `python tools/audit_tree.py` for the publication-tree guard.
Reference-based checks receive immutable source locations through environment
variables, so experimental source trees are not bundled into this library.
See [loading and validation](docs/usage.md) for the public entry points and
[native execution](docs/native_mean_slot.md) for expert and owner process groups.

For frozen Qwen3-8B experiments, install `.[eval]` and run `qwen8b-eval --help`.
The [8B evaluation guide](docs/qwen8b_evaluation.md) covers the seven-task chain,
stage-wise drift, MATH, HumanEval and native R LoCoMo. [CPU grading](docs/qwen8b_grading.md)
describes paired endpoint scores and the isolated HumanEval runtime.

For the same benchmarks on Qwen3.8 Mean-Slot, see the
[native export and vLLM evaluation guide](docs/qwen38_evaluation.md).
Run `qwen38-eval --help` for CPU planning, native EP4 writes and measurements,
fixed-snapshot decoding, and CPU scoring. The two backbones share the question
populations and scoring rules and keep separate tokenization and memory states.

The 8B training schedule contains four QA updates followed by one raw-text
update. All query target tokens, including EOS, are supervised. Query prompts
contain the public question and a fixed arm-specific instruction. Source text
is encoded into memory before a question is answered.
Mean-Slot exposes `prepare`, `train`, `evaluate` and `evaluate-drift` through
`python -m looped_delta_ngram.qwen8b.mean_slot`. Its registered 48,322-step
curriculum supports observational validation, immutable numbered checkpoints and
resuming writer, AdamW, RNG and the committed log ledger. Full VAL320 and raw
validation monitor training without selecting checkpoints. The primary answer
metric is normalized EM, reported as the equal-stratum `normalized_em_macro`;
strict and lenient scores remain diagnostics. Formal evaluation uses `final.pt`
at the fixed curriculum endpoint. Partial runs are resumable but are not formal
evaluation endpoints. Training never publishes `best.pt` or `selection.json`.

Mean-Slot averages both block targets and block event scores with weight
`1/n` during a verified key's lifetime. A collision starts a new lifetime.
Budget masks with value zero physically remove the row and its block count.
The frozen successor input embedding is zero at a source block's final token.
Expert-code borrowing is an explicit inference option and is disabled during
source encoding and training.

Bucket-Delta uses centered first-layer hidden states, a shared bias-free
projection, six-tap causal ShortConv, and two directional key heads. Direction
occupancy corrects base steps `(0.8, 0.02)`. Values use a 129-dimensional
homogeneous representation. Both the volume gate and read-side smooth cap
remain active. Block scores merge by maximum, and the frequency budget is 10.

The native model retains 16 heads of width 160, a relative native-state cap,
and split FP32 reads. Its native score weight is
`0.02 / -expm1(n * log(0.98))`, with first-write weight exactly one. The
2560-dimensional unigram bank uses a width-128 writer, a learned scalar
successor bypass and arithmetic block means. Its frequency correction is
1024. Expert ownership and data-parallel gradient reduction are explicit
execution interfaces.

Checkpoint loading uses strict tensor matching, including calibration buffers.
Evaluation artifacts should be written to fresh directories. Reproduction
audits compare stored generation token IDs, drift distributions and complete
optimizer updates; answer-score agreement alone does not establish numerical
equivalence.

Acceptance passed 494 distinct CPU tests with no skips, including real
four-process execution on Linux. Earlier GPU audits of all four 8B endpoint checkpoints passed strict
loading, 320-question token/EOS comparisons and drift comparisons. Each 8B
method also matched its reference for a complete deterministic four-QA-plus-raw
update cycle. Expert-enabled Mean-Slot passed a separately approved complete
320-question original/candidate comparison under identical deterministic
settings; both implementations differed from the historical archive on the
same two questions.

Earlier fresh Mean-Slot training also matched the archived trainer exactly through
five real updates: the public CLI trained three updates and resumed the final
two in a separate process. All per-update metrics and every writer and AdamW
tensor matched with zero absolute error. A separate run executed full VAL320
and 24 raw validation episodes at step three and resumed to step five with
unchanged validation history and RNG state. The current fixed-endpoint policy
records these observations without checkpoint selection.
This bounded acceptance validates the training and recovery path; it does not
claim a new 48,322-step training run. The full H200 backbone was not executed
in this audit.
