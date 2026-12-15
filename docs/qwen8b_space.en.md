# Qwen3-8B sparse memory demo

[中文](qwen8b_space.md) · **English** · [Project overview](../README.md)

The interface opens in English. Select **中文** to switch to Chinese or **English** to switch back. Labels and status messages follow the selected language; quick examples use the verified in-distribution English location wording trained into both 8B R-arm checkpoints so recall and updates are easy to observe. Existing messages, saved facts, drafts and prefilled questions keep their original text. Switching languages leaves the model’s prompt templates and generation settings unchanged.

The [Gradio app](../app.py) uses PyTorch and the native Hugging Face KV cache. Mean-Slot and Bucket-Delta share a frozen Qwen3-8B backbone and tokenizer. Each method has its own R-arm reader, writer and session memory. The app runs without vLLM. Training and offline evaluation keep their existing entry points.

## 1. Export the adapters

Run these Bash commands from the project root on a machine with access to the original training artifacts. Python 3.12 and a BF16-capable PyTorch build are recommended.

```bash
python -m pip install -r requirements-space.txt
python -m pip install -e .
export-demo-bundle --method both --out ../qwen8b-r-demo \
  --mean-run-dir /data/mean/R_seed17 \
  --mean-checkpoint /data/mean/R_seed17/final.pt \
  --bucket-prepared /data/bucket/prepared_formal_R.json \
  --bucket-checkpoint /data/bucket/R/final.pt
```

Replace the paths with your R-arm artifacts. To export one method, use `--method mean_slot` or `--method bucket_delta` and omit the other method’s inputs. Choose a new or empty output directory.

- **Mean-Slot** needs the run’s `config.json`, its matching checkpoint and the files referenced by the config. These include the frequency table, pool calibration and matching `.receipt.json`, cap calibration and identity files.
- **Bucket-Delta** needs the original preparation manifest, its matching checkpoint, frequency table, pool and cap calibrations, and any calibration receipts declared in the manifest.
- Check that all referenced assets are accessible. Relative paths resolve from the directory containing the config or preparation manifest. Use trusted training artifacts. The exporter loads tensors with `weights_only=True`. It accepts the two Mean-Slot training schemas supported by the native reader. Unknown schemas or unsupported Python objects stop the export. The exporter never switches to unrestricted loading or loads the 8B backbone.

The output contains `bundle_manifest.json`, one `.safetensors` file per selected method and a `frequencies/` directory. The manifest records the original checkpoint digests, relative paths, SHA-256 checksums, dimensions and calibration values. The weights include the pool baseline. Keep the frequency manifests and arrays together when moving the bundle. Shared tables are stored once. The bundle excludes the backbone, training samples, optimizer state and user memory.

## 2. Run locally

```bash
python app.py --model Qwen/Qwen3-8B --bundle ../qwen8b-r-demo --method both
```

Open [the local demo](http://127.0.0.1:7860). For `--model`, you can also give a local directory with the unquantized Qwen3-8B safetensors and tokenizer. For `--bundle`, you can supply a trusted Hugging Face model repository ID. Set `HF_HUB_OFFLINE=1` when both are local. For a single-method bundle, set `--method` to the exported method. Use `--device cuda:0`, `--host` and `--port` to override the defaults.

Existing local directories take precedence. Use `./`, `../` or an absolute path to ensure a missing local directory fails immediately. A bare name or `owner/name` may also be a valid Hub ID.

For a 24 GB L4, A10G or RTX 4090, start one app process and keep the default generation limit of 256 tokens for the first test. The app loads the BF16 backbone once and serializes the two adapters with a shared lock. GPU memory use varies with the CUDA version, context length, active memory and other processes. If memory is tight, shorten the input and output or load a single method. Measure throughput with the actual 8B model.

## 3. Deploy to Hugging Face Spaces

1. Upload the **contents** of the exported directory to the root of a separate model repository. Preserve all subdirectories. Before using the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/en/guides/cli) commands below, check the destination, access settings and which assets you can publish.
2. Create a Gradio Space and copy `app.py`, `src/` and `requirements.txt` to its root. Keep the Space's own `README.md` when syncing code from GitHub. In its [YAML header](https://huggingface.co/docs/hub/spaces-config-reference), set `sdk: gradio`, `sdk_version: "6.9.0"`, `python_version: "3.12"` and `app_file: app.py`. The SDK supplies Gradio and the Space installs inference dependencies from [requirements.txt](https://huggingface.co/docs/hub/spaces-dependencies). For local runs, `requirements-space.txt` installs both.
3. Select L4 or A10G hardware and set the variables below in the Space settings. For private repositories, put a read-only `HF_TOKEN` with access to the model and bundle in **Secrets**. At startup, the app checks the manifest, frequency tables, tokenizer, adapter weights and model geometry. The training filesystem can remain offline.

```bash
hf auth login
hf upload YOUR_ACCOUNT/qwen8b-r-demo ../qwen8b-r-demo . --repo-type model
```

| Variable | Default | Purpose |
| --- | --- | --- |
| `QWEN8B_BUNDLE` | Required | Model repository ID such as `YOUR_ACCOUNT/qwen8b-r-demo` |
| `QWEN8B_MODEL` | `Qwen/Qwen3-8B` | Backbone and tokenizer matching the training run |
| `QWEN8B_METHOD` | `both` | Also accepts `mean_slot` or `bucket_delta` |
| `QWEN8B_DEVICE` | `cuda` | Inference device. CPU is useful for small tests. |
| `QWEN8B_MAX_ROWS` | `50000` | Active rows per memory, also limited by the physical bucket count. Local flag `--max-rows`. |
| `QWEN8B_MAX_FILE_MB` | `128` | Memory file limit in MiB, also checked when writing. Local flag `--max-file-mb`. |
| `QWEN8B_ZERO_GPU` | `0` | Set to `1` after selecting ZeroGPU hardware. |

Blank or whitespace-only optional settings use the defaults. Supply `QWEN8B_BUNDLE` or pass `--bundle` on the command line.

**Dedicated GPU.** Keep `QWEN8B_ZERO_GPU=0`. Model shards load directly onto the target device.

**[ZeroGPU](https://huggingface.co/docs/hub/spaces-zerogpu).** Select the hardware first, then set `QWEN8B_ZERO_GPU=1`. The app imports the platform’s `spaces` package before PyTorch, loads the backbone on CPU without `device_map`, and calls `.to("cuda")` at startup. The module-level write and streaming functions use `@spaces.GPU(duration=120)`. Workers receive only the active method’s session data and request parameters. Import, export and language switching run on CPU.

Before launch, use a short request on the target Space to check the first allocation, streaming, cancellation followed by another request, and continued writing after import. Local process tests and dedicated GPUs cannot validate hosted scheduling, CUDA emulation or time limits.

## 4. Test writing, retrieval and recovery

1. In **1 · Write to memory** at the top, enter notes and click **Write to memory**, or click **Try 1 · Mary → bathroom**. The app clears the chat, writes `Mary moved to the bathroom.` into memory, displays it in a banner under Step 1 (outside chat context), and prefills `Give the current location of Mary.` in **2 · Query memory** below. Click **Ask** and inspect **Prompt hits**, **Output hits**, the highlighted fragments and the reply (`bathroom` on both 8B adapters).
2. Choose **Off · Read only**, click **Clear chat · Keep memory** and ask the same question again. **Q&A · R** sends only the current question and the fixed R prompt. **Free chat** includes the selected method’s chat history using the multi-turn template with `enable_thinking=False`.
3. Click **Export memory**. If the browser blocks the automatic download, click **Download memory file**. Confirm that the file was saved, click **Reset memory and chat** and ask the same question with empty memory (`unknown`). Use **Import memory** to restore the file, then repeat the question. A successful import replaces the current method’s memory and starts a fresh chat. A corrupt or incompatible file leaves the session intact.
4. Click **Try 2 · Update → kitchen** to append `Mary moved to the kitchen.` and ask again (`kitchen` on both 8B adapters), or continue writing custom notes in **1 · Write to memory**. Each method keeps its own conversation and memory when you switch methods. Both examples append facts to existing memory. Reset first for an independent comparison.

A hit means the app found a matching n-gram at a token position. The panel shows up to 12 highlighted fragments. A hit alone cannot establish that the answer is correct or that the model used the matched evidence. The change in active rows is the net count after collision handling and budget enforcement. It can be negative.

The quick examples use the English location wording verified on RTX 4090 with both step-48,322 8B R-arm checkpoints (both recall `bathroom`, update to `kitchen`, and answer `unknown` with empty memory). They demonstrate memory writes, updates and file recovery, and do not measure open-domain recall on unseen entities or vocabularies.

| Write policy | What happens after a completed turn |
| --- | --- |
| **Off · Read only** (`off`) | Default. Only Step 1 submissions and quick examples write to memory, keeping questions from polluting entity slots. |
| **User messages only** (`user_only`) | Saves the current user message after each turn (useful for multi-turn free chat). |
| **Both sides** (`user_and_assistant`) | The app writes the user message and full reply as separate sequences of blocks, including Recall and Answer text. Model errors can enter memory. |

Each native writer accepts up to 128 tokens per block. The service checks the combined 32-block limit for both sides before writing. If the turn exceeds the limit, the answer remains visible and memory stays unchanged. Decoding reads memory token by token. Writes happen in blocks after generation ends. Cancelling or interrupting a turn discards partial results. Reaching the generation limit counts as completion.

Set temperature to 0 for greedy decoding. A positive temperature enables sampling with top-p. The service keeps the latest 32 turns. The template, input and reserved output must fit within 4,096 tokens or the model’s own limit, whichever is smaller. Split long documents or clear the chat if you reach the limit.

## 5. Manage sessions and memory files

- Each browser session has isolated `gr.State` data. The app moves active memory to the inference device on demand and keeps only CPU state between operations. Gradio serializes requests, and a process-wide lock protects the shared backbone. The app holds up to 16 sessions with a 1,800-second state lifetime. Export memory before refreshing the page. After a restart or session eviction, import your saved file to recover it.
- The demo’s `.mem.pt` files contain a format version, method, R arm, original checkpoint SHA-256, row count, write-block count and payload checksum. The importer reads length-limited JSON lines and fixed-shape CPU tensor bytes. It checks size, addresses, counts, finite values, types and SHA-256 before rebuilding a local archive for the native `weights_only=True` loader. Training and evaluation `.pt` files are incompatible with this upload format. Checksums detect corruption but cannot authenticate the author.
- Memory files exclude chat history and backbone weights. Keys and tensors can still reveal input data. The demo provides no encryption or user authentication. Keep sensitive information out of public instances. Gradio checks the temporary upload and download cache every 10 minutes and removes files older than one hour. For public deployments, restrict access and request rates, and reduce session or file limits to fit host RAM.

## 6. Run local checks

```bash
python -m pip install -r requirements-space.txt
python -m pip install -e '.[test,eval]'
python -m pytest -q tests/qwen8b_space
python -m pytest -q tests/qwen8b_eval tests/bucket_delta tests/test_common_reference.py tests/test_scoring_policy.py tests/test_mean_slot*.py
python tools/audit_tree.py
```

The Space tests run offline on CPU with a small, randomly initialized Qwen3 and both native writers. Gradio callback tests require `requirements-space.txt`. See the [8B evaluation guide](qwen8b_evaluation.md) for external fixtures used by the existing regression tests. The small model checks implementation consistency. Before a live demo, measure GPU memory use and first-turn latency and check answer quality with the real model and bundle.
