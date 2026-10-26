# Delta-ngram 权重复用审计

审计日期：2026-10-26。只读核对旧配置、发行清单、safetensors 头信息，并以 `torch.load(weights_only=True, map_location="cpu")` 检查三个小 checkpoint 的张量名称及形状。未修改旧目录，未复制大旧权重，未运行训练。

## 本次 P1 的决定

- Backbone 恢复为旧 M1 发行 writer 对应的 **Qwen/Qwen3-0.6B（非 Base）**，固定 revision `c1899de289a04d12100db370d81485cdf75e47ca`。
- 当前 P1 继续使用旧 M1 的 **2 个 ngram head × 1024 维行、hidden 1024**，直接复用已训练 W1，不切换到 16×160。本文保留原生 16×160 的信息作为兼容性背景，它不是当前实验结构。
- 冻结基线保留原 M1 writer 和读取接口；扩展实验沿用相同已训练 W1 的起点，新增模块采用共同初始化，明确各臂的可训练参数。不得把不同 W1 起点混入前向模式比较。
- 此前准备的 Qwen3-0.6B-Base 快照保留、不删除；它不是本次冻结 M1 基线对应的 backbone。

## 已存在的权重与来源

### 0.6B 外部 hash M1

- [writer.safetensors](C:/Users/shijingzi/Documents/ChatGPT/cl/artifacts/hf_delta_ngram_release_20261021/qwen3-0.6b-m1/writer.safetensors)
- [writer_config.json](C:/Users/shijingzi/Documents/ChatGPT/cl/artifacts/hf_delta_ngram_release_20261021/qwen3-0.6b-m1/writer_config.json)
- [reader_initialization_audit.json](C:/Users/shijingzi/Documents/ChatGPT/cl/artifacts/hf_delta_ngram_release_20261021/qwen3-0.6b-m1/reader_initialization_audit.json)
- [provenance.json](C:/Users/shijingzi/Documents/ChatGPT/cl/artifacts/hf_delta_ngram_release_20261021/qwen3-0.6b-m1/provenance.json)
- [load_writer.py](C:/Users/shijingzi/Documents/ChatGPT/cl/artifacts/hf_delta_ngram_release_20261021/qwen3-0.6b-m1/load_writer.py)
- [runtime_m1_d0dec9f.zip](C:/Users/shijingzi/Documents/ChatGPT/cl/artifacts/hf_delta_ngram_release_20261021/qwen3-0.6b-m1/runtime_m1_d0dec9f.zip)
- [发行 release_manifest.json](C:/Users/shijingzi/Documents/ChatGPT/cl/artifacts/hf_delta_ngram_release_20261021/release_manifest.json)

这是已经训练的 W1/ForwardWriter：step 4173，训练 loss token 99,999,524；10 个 FP32 张量，1,190,465 个参数，文件 4,763,044 字节。权重 SHA256 为 `ac0a22c260018b4722a733fccb507f2c5e580d1de900af5ef4f50217d63250d1`。

绑定的 backbone/tokenizer 均为 `Qwen/Qwen3-0.6B@c1899de289a04d12100db370d81485cdf75e47ca`，不是 Base 版本。读取后端为 `external_hash`，orders `[2,3]`，每阶 16,384 buckets，两个 head，row width 1024，注入位置为 decoder block index 1。Writer 的 hidden_dim 为 128，right_window 为 4，D1 更新。

关键张量：

| 名称 | 形状 |
|---|---|
| `pool_score.weight` | `[1, 1024]` |
| `head_embedding.weight` | `[2, 32]` |
| `target_head.0.weight` | `[128, 3104]` |
| `target_head.2.weight` | `[1024, 128]` |
| `gate_head.0.weight` | `[128, 5153]` |

保留以上模型、tokenizer、地址算法、行宽、writer 特征及读取接口，可以直接加载旧 writer 作为冻结基线。当前 P1 已决定沿用这套 2×1024 接口，因此 W1 可以完整复用；需要核对的新增变化是关联读取、额外前向与 W2/W3，不能用 `strict=False` 掩盖这些模块是否真正继承了权重。

### 0.6B-Base 历史 pilot

- [writer.pt](C:/Users/shijingzi/Documents/ChatGPT/delta-ngram-runs/acceptance-20261018/refactor-seed17-250957b/writer.pt)
- [config.json](C:/Users/shijingzi/Documents/ChatGPT/delta-ngram-runs/acceptance-20261018/refactor-seed17-250957b/config.json)

该文件为 step 500 的外部 hash writer，14,301,181 字节，含 optimizer 状态；张量布局同上述 2×1024 writer。记录的模型路径是 `/workspace/models/Qwen3-0.6B-Base`，`revision` 与 `resolved_model_commit` 均为 null。它可以作为对应旧接口的初始化候选，但模型来源尚不能仅凭该记录绑定到固定 revision；不作为此次 M1 冻结基线。

另已检查 [旧 code pilot writer.pt](C:/Users/shijingzi/Documents/ChatGPT/delta-ngram-runs/p1_code_seed17_20261019/writer.pt)：非 Base `c1899…`，step 256，布局仍为 2×1024。旧目录中的 `p1` 命名不代表第三篇新 P1。

### 原生 Qwen3.8 writer

- [mainline writer.safetensors](C:/Users/shijingzi/Documents/ChatGPT/cl/artifacts/hf_delta_ngram_release_20261021/qwen38-mainline-100m/writer.safetensors)
- [mainline writer_config.json](C:/Users/shijingzi/Documents/ChatGPT/cl/artifacts/hf_delta_ngram_release_20261021/qwen38-mainline-100m/writer_config.json)
- [memory writer.safetensors](C:/Users/shijingzi/Documents/ChatGPT/cl/artifacts/hf_delta_ngram_release_20261021/qwen38-memory-100m/writer.safetensors)
- [memory writer_config.json](C:/Users/shijingzi/Documents/ChatGPT/cl/artifacts/hf_delta_ngram_release_20261021/qwen38-memory-100m/writer_config.json)
- [原生模型 config.json](C:/Users/shijingzi/Documents/ChatGPT/cl/artifacts/qwen38_tokenizer_audit/config.json)

两份均绑定 `Qwen/Qwen3.8-Flash-Next@de4b8e4d43b917e7706784d8bb445c9af86a3540`，是 `NativeForwardWriter`：输入 hidden 2560，16 个 head（2 阶×每阶 8 个 head），row width 160，MLP hidden_dim 256，FP32 writer，原生 PLE layer id 2。每份有 11 个张量、4,075,697 个存储标量，文件 16,303,884 字节。

关键张量为 `pool_score.weight [1,2560]`、`head_embedding.weight [16,32]`、`target_head.0.weight [256,7712]`、`target_head.2.weight [160,256]`、`gate_head.0.weight [256,8033]`、`target_scale [16]`。

mainline 使用 `H_base` 编码，memory 使用当前轨迹记忆下的 `H_mem` 编码。`memory` 这一名称不表示它包含第三篇的关联 Q/K 或 W2/W3。

在相同 Qwen3.8 backbone、tokenizer、native hash、行布局、输入 RMS 归一化及 PLE 精度协议下，可以复用这些 writer。换成 hidden 1024、2×1024 行布局的当前 0.6B 时不能整套直接加载。当前工作使用上面的 0.6B M1 writer，无需引入原生 writer 的维度适配。

## Backbone、T0、readout 与新增模块

| 部件 | 已有内容与复用条件 |
|---|---|
| 0.6B backbone | 直接使用旧 M1 对应的非 Base 固定 revision；无需重新训练 backbone。Base 与非 Base 是不同权重来源，不能因 hidden size 相同而视为同一模型。 |
| 旧 0.6B 的 T0 | 隐式全零、初始分配行集为空。不存在独立预训练/随机冻结 T0 tensor，也没有随包保存的会话记忆。 |
| 旧 0.6B readout | 两阶 FP32 行求和后除以 `sqrt(2)`，转换到主干 dtype，注入 block index 1；无独立训练参数或读取 adapter 权重。 |
| 原生 T0 / PLE | 属于固定版本 Qwen3.8 官方 backbone；writer 发行包不含 base 权重。需保留原生地址、tokenizer、16×160 布局及 PLE 读取通道，不能直接当作新 0.6B 的 T0。 |
| 新共享 Q/K、关联注入 adapter、memory gate g | 这些旧 checkpoint 没有对应已训练模块，需新训练。 |
| 新 W2/W3 | 旧 checkpoint 没有第三篇阶段专属的已训练 W2/W3；若从 W1 复制初始化，须明确记录为新初始化策略，不能称已有 W2/W3 权重。 |

## 新远端目录与当前准备状态

新根为 `/data/codex-looped-delta-ngram-p1-20261026`，旧环境、旧项目与旧发行目录保持只读。

- Python：`/data/codex-looped-delta-ngram-p1-20261026/.venv/bin/python`；本次准备阶段验证的是 Python 3.11.14、torch 2.9.1+cu128、transformers 4.57.3。
- 目标非 Base 模型：`/data/codex-looped-delta-ngram-p1-20261026/models/Qwen3-0.6B`。
- 冻结基线 bundle：`/data/codex-looped-delta-ngram-p1-20261026/legacy_m1`。
- 本地非 Base 来源：`C:/Users/shijingzi/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca`。
- 复制前核对发现，旧本地非 Base snapshot 只有 config 与 tokenizer 的 5 个文件，缺少 `model.safetensors` 和 `generation_config.json`。这 5 个文件及 legacy_m1 的 7 个文件已复制到新远端目录。
- **非 Base 模型现已在远端完整就绪**。Windows 的官方 Hugging Face API 提供了固定 revision 的 LFS 身份；官方 CDN 下载较慢，最终改由家用机从 Qwen 的 ModelScope 镜像下载权重。镜像来源是 `https://modelscope.cn/models/Qwen/Qwen3-0.6B/resolve/master/model.safetensors`，实际 CDN 为 `cdn-lfs-cn-1.modelscope.cn`，TLS 验证保持开启。
- 权重实测 **1,503,300,328 字节**，SHA256 为 `f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b`，与官方 Hugging Face `c1899de289a04d12100db370d81485cdf75e47ca` 的 LFS SHA256 完全一致。使用这个官方哈希锁定实际 blob，不把 ModelScope 的 `master` 名称当作 Hugging Face revision。
- 全部 7 个模型文件已逐一核对大小及 SHA256；CPU BF16 离线加载成功，596,049,920 个参数，hidden 1024、28 层，missing/unexpected/mismatched/error 列表全为空，检查未初始化 CUDA。
- [最终模型校验记录](C:/Users/shijingzi/Documents/ChatGPT/looped-delta-ngram-p1/logs/nonbase-model-verification.json)、[镜像下载与官方哈希核对记录](C:/Users/shijingzi/Documents/ChatGPT/looped-delta-ngram-p1/logs/nonbase-modelscope-download.json)、[官方 API 读取记录](C:/Users/shijingzi/Documents/ChatGPT/looped-delta-ngram-p1/logs/nonbase-download-probes-local.json)。远端对应记录均在新根 `logs/` 中。
- Windows 慢速备用下载已停止，只移除了本任务在新本地目录中生成的未完成 `.download` 临时文件；旧缓存和旧模型未修改。
- 已完整校验过的 Base 快照留在新根 `models/Qwen3-0.6B-Base`，不用于此次 M1 基线。

准备阶段还观察到 tokenizer 运行时差异：[identity 记录](C:/Users/shijingzi/Documents/ChatGPT/looped-delta-ngram-p1/logs/nonbase-tokenizer-identity.json) 中，4.57.3 的 `Qwen2TokenizerFast` 与 M1 发行记录的 `Qwen2Tokenizer` 有相同 vocab SHA256 和 special-token IDs，但 backend pipeline SHA256 不同。模型和 tokenizer 文件身份已固定；如要声称与历史运行时逐位一致，还需对齐这一运行时差异。这个记录不等于认定所有文本的 token IDs 都不同，也不能在未验证时宣称全部相同。

环境脚本为 `/data/codex-looped-delta-ngram-p1-20261026/scripts/environment.sh`。它**不设置 GPU，也不设置 `CUDA_VISIBLE_DEVICES`**；启动方可以在 source 之后分别设置 `CUDA_VISIBLE_DEVICES=0` 和 `CUDA_VISIBLE_DEVICES=1`。

```sh
export PYTHONDONTWRITEBYTECODE=1
export HF_HOME=/data/codex-looped-delta-ngram-p1-20261026/cache/huggingface
export XDG_CACHE_HOME=/data/codex-looped-delta-ngram-p1-20261026/cache/xdg
export TORCH_HOME=/data/codex-looped-delta-ngram-p1-20261026/cache/torch
export TMPDIR=/data/codex-looped-delta-ngram-p1-20261026/tmp
export CUDA_CACHE_PATH=/data/codex-looped-delta-ngram-p1-20261026/cache/cuda
export TRITON_CACHE_DIR=/data/codex-looped-delta-ngram-p1-20261026/cache/triton
export PIP_CACHE_DIR=/data/codex-looped-delta-ngram-p1-20261026/cache/pip
export HF_HUB_DISABLE_TELEMETRY=1
export HF_HUB_ETAG_TIMEOUT=15
export HF_HUB_DOWNLOAD_TIMEOUT=30
export PATH=/data/codex-looped-delta-ngram-p1-20261026/.venv/bin:$PATH
```
