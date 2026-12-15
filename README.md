---
title: Qwen3-8B Sparse Memory
sdk: gradio
sdk_version: "6.9.0"
python_version: "3.12"
app_file: app.py
---

# Looped Delta N-gram

A frozen language model can retrieve one fact, recite it, and use the words
it generates to look up the next fact.

**Paper** · *Looped Delta N-gram: Recitation as the Address of a Forward-Written N-gram Memory* (Hao Wu, 2026)

[Interactive demo](https://huggingface.co/spaces/haowu11/Looped-Delta-Ngram) · [English guide](docs/qwen8b_space.en.md) · [中文指南](docs/qwen8b_space.md)

## Method

A small writer reads a passage in blocks and stores updates in a sparse
N-gram table. The writer is trained offline. Writing new facts takes only
forward passes, and the question prompt can omit the original passage.

On Qwen3-8B, each prompt or generated token looks up the longest matching
one-, two- or three-token key. For example, asking **Where is the football?**
can retrieve *John picked up the football.* As the model continues with
*John went to*, those words can retrieve the location, *the kitchen*.

| Backbone | Memory | Write rule |
| --- | --- | --- |
| Qwen3-8B | Mean-Slot | Average updates to each exact key across blocks. |
| Qwen3-8B | Bucket-Delta | Use fast and slow updates to distinguish contexts sharing a key. |
| Qwen3.8-Flash-Next | Native Mean-Slot | Update the native N-gram table through sparse residuals and add a unigram bank. |

## Models and data

- [Writer checkpoints](https://huggingface.co/haowu11/Looped-Delta-Ngram) for the memory models above.
- [Training and evaluation data](https://huggingface.co/datasets/haowu11/Looped-Delta-Ngram) for the Looped experiments.
- [Seven-task benchmark](https://huggingface.co/datasets/haowu11/Delta-Ngram/tree/main/seven_tasks) shared with [Delta N-gram](https://github.com/af-74413592/delta-ngram).

The base models are distributed separately. For private Hugging Face
repositories, sign in with an account that has access.

## Run

The demo includes both Qwen3-8B writers in recall-then-answer mode (R).
From this checkout, use Python 3.12 and a CUDA GPU with enough memory for
[Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B).

```sh
python -m pip install -r requirements-space.txt
hf auth login
hf download haowu11/Looped-Delta-Ngram --repo-type space --include "bundle/*" --local-dir ../looped-demo
python app.py --bundle ../looped-demo/bundle
```

Open [the local app](http://127.0.0.1:7860) and choose **Q&A · R**.
Write `Mary moved to the bathroom.` and ask `Give the current location of Mary.`
Then write `Mary moved to the kitchen.` and repeat the question.
The expected answer changes from `bathroom` to `kitchen`.

| Task | Guide |
| --- | --- |
| Export demo adapters or deploy the Space | [Demo setup](docs/qwen8b_space.en.md) |
| Load research checkpoints and matching calibration files | [Loading and validation](docs/usage.md) |
| Evaluate Qwen3-8B | [Benchmarks](docs/qwen8b_evaluation.md) · [Grading](docs/qwen8b_grading.md) |
| Run Qwen3.8-Flash-Next | [Native runtime](docs/native_mean_slot.md) · [Evaluation](docs/qwen38_evaluation.md) |

## Citation

```bibtex
@misc{wu2026loopeddeltangram,
  title = {Looped Delta N-gram: Recitation as the Address of a Forward-Written N-gram Memory},
  author = {Wu, Hao},
  year = {2026},
  url = {https://github.com/af-74413592/looped-delta-ngram}
}
```
