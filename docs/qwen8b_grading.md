# Grading the 8B math and code endpoints

Run these commands from the repository root in a virtual environment. The
grading process uses CPU only. It reads the sealed F0 and F7 traces from one
method directory and writes to a fresh output directory.

```bash
python -m pip install -e '.[eval]'
```

For grading alone, a separate environment with `math-verify==0.9.0` and
`wasmtime==48.0.0` can use `PYTHONPATH=src`. Install Wasmtime in that
environment. The isolated worker ignores `PYTHONPATH`.

## Check the question set

`DATA` points to the external retention data root used for generation.
The [directory names](../src/looped_delta_ngram/qwen8b/evaluation/compat/retention.py)
and [SHA-256 pins](../src/looped_delta_ngram/qwen8b/evaluation/probe_data.py)
identify the required records, prompt files and grading keys. The HumanEval
archive used below supplies validation controls only.

```bash
export DATA=/path/to/data
export METHOD=/path/to/results/mean_slot
python -m looped_delta_ngram.qwen8b.evaluation audit-probes --data "$DATA"
```

The audit checks all 128 math and 64 code records without running any solutions.
Use `bucket_delta` in the method path to grade the other model. Math alone
requires no WASI files.

```bash
python -m looped_delta_ngram.qwen8b.evaluation.grade \
  --input "$METHOD" --data "$DATA" --suite math --output grades/math
```

## Validate the WASI runtime

For a new installation, download the two pinned upstream files into a fresh
working directory outside the repository. You can also supply matching files
from offline storage. The validator checks both digests before running the guest.

```bash
export ASSETS=/path/to/external/wasi
mkdir -p "$ASSETS"
curl --fail --location -o "$ASSETS/python-3.12.0.wasm" \
  'https://github.com/vmware-labs/webassembly-language-runtimes/releases/download/python/3.12.0%2B20231211-040d5a6/python-3.12.0.wasm'
curl --fail --location -o "$ASSETS/HumanEval.jsonl.gz" \
  'https://raw.githubusercontent.com/openai/human-eval/6d43fb980f9fee3c892a914eda09951f772ad10d/data/HumanEval.jsonl.gz'
python -m looped_delta_ngram.qwen8b.evaluation.validate_wasi \
  --runtime "$ASSETS/python-3.12.0.wasm" --human-eval "$ASSETS/HumanEval.jsonl.gz" \
  --output "$ASSETS/validation"
```

| File | SHA-256 |
| --- | --- |
| CPython WASI | `e5dc5a398b07b54ea8fdb503bf68fb583d533f10ec3f930963e02b9505f7a763` |
| HumanEval archive | `b796127e635a67f93fb35c04f4cb03cf06f38c8072ee7cee8833d7bee06979ef` |
| [Bundled worker](../src/looped_delta_ngram/qwen8b/evaluation/wasi_worker.py) | `3b2d3fd47439edc6d2b11886154698c44398a122af585860b907b14126dde5c8` |

Validation runs all 164 canonical solutions, five isolation checks, a known
wrong answer and an infinite loop. The guest gets no host directories,
environment, standard input or network. Each answer gets a fresh WASI store,
512 MiB memory, 64 KiB per output stream, 10 billion fuel units and a
10-second wall-clock limit. The grade command verifies the validation summary
and the complete canonical result file. Regenerate them if the controller or
validator changes.

## Grade both suites

```bash
python -m looped_delta_ngram.qwen8b.evaluation.grade \
  --input "$METHOD" --data "$DATA" --output grades/both \
  --runtime "$ASSETS/python-3.12.0.wasm" --validation "$ASSETS/validation"
```

Use `--suite code` for HumanEval alone. Each requested suite must be present in
the source job. The optional `--wasi-worker` accepts only a byte-identical copy
of the bundled worker.

Read `paired.json` for endpoint accuracy, pass@1 and lost or gained IDs.
Each suite also has `F0` and `F7` folders with per-question results and hashes.
Math uses a terminal balanced box or a terminal explicitly labelled answer
line and strict symbolic verification. Truncation is recorded separately. A
checker timeout leaves accuracy unresolved and reports bounds. HumanEval
receives the raw function prefix, completion and official tests inside WASI.
The host never imports or runs candidate Python.
