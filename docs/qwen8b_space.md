# Qwen3-8B 稀疏记忆交互演示

**中文** · [English](qwen8b_space.en.md) · [项目首页](../README.md)

界面默认使用英文。选择 **中文** 切换到中文，选择 **English** 切回英文。控件与状态提示随界面语言切换；快捷示例统一使用 8B 训练分布内的英文位置句式，以便稳定展示记忆写入与覆写效果。已有对话、记忆、输入草稿和预填问题保留原文，模型提示模板与生成参数保持不变。

[应用入口](../app.py)使用 PyTorch 和 Hugging Face 的原生 KV Cache。两种方法共用同一个冻结的 Qwen3-8B 和分词器，各自持有独立的 R 臂读写器和会话记忆。无需安装 vLLM。训练和离线评测仍使用原有入口。

## 1. 在能访问训练资产的机器上打包

建议使用 Python 3.12 和支持 BF16 的 PyTorch。以下命令从项目根目录运行，示例使用 Bash。

```bash
python -m pip install -r requirements-space.txt
python -m pip install -e .
export-demo-bundle --method both --out ../qwen8b-r-demo \
  --mean-run-dir /data/mean/R_seed17 \
  --mean-checkpoint /data/mean/R_seed17/final.pt \
  --bucket-prepared /data/bucket/prepared_formal_R.json \
  --bucket-checkpoint /data/bucket/R/final.pt
```

把路径换成对应的 R 臂训练产物。可改用 `--method mean_slot` 或 `--method bucket_delta` 并省略另一套输入。目标目录应为新建目录或空目录。

- Mean-Slot 需要运行目录中的 `config.json`、对应的检查点及配置引用的频表、池校准文件、同名 `.receipt.json`、容量校准表和身份文件。
- Bucket-Delta 需要原始准备清单、匹配的检查点、频表、池和容量校准文件。保留清单声明的校准回执。打包前确认原有清单中的路径可访问。相对路径以配置或准备清单所在目录为基准。
- 仅使用可信训练产物。打包通过 `weights_only=True` 读取原始张量。Mean-Slot 只接受原生读取器支持的两种训练检查点格式。遇到未知格式或需要额外 Python 对象的旧归档，打包会停止，不会改用不受限的反序列化。打包过程不加载 8B 底座。
- 输出根目录含 `bundle_manifest.json`、所选方法的 `.safetensors` 和 `frequencies/`。清单记录检查点摘要、相对路径、SHA-256、几何参数和校准值。池基线随权重保存，频率清单和数组一并移动。两种方法共享相同频表时只打包一份。底座、训练样本、优化器和用户记忆均不包含在模型包中。

## 2. 本地启动

```bash
python app.py --model Qwen/Qwen3-8B --bundle ../qwen8b-r-demo --method both
```

浏览器访问 [本机演示](http://127.0.0.1:7860)。`--model` 可换成本地未量化 Qwen3-8B safetensors 目录，`--bundle` 可换成可信的 Hugging Face Model Repo ID。两者均在本地时可设置 `HF_HUB_OFFLINE=1`。单方法模型包需要指定相应的 `--method`。可用 `--device cuda:0`、`--host`、`--port` 覆盖默认设置。

程序优先读取现有本地目录。指定本地路径时，建议用 `./`、`../` 或绝对路径，这样目录缺失会直接报错。不存在的 `owner/name` 或单个名称仍可能是合法的 Hub ID。

在 24 GB 的 L4、A10G 或 4090 上，建议只启动一个应用进程，先使用默认的 256 个输出 token。程序只加载一次 BF16 底座，两个原生适配器在同一把锁内交替执行。实际显存还取决于 CUDA 版本、上下文、记忆占用和同卡其他进程。遇到容量不足时先缩短输入和输出，必要时只加载一种方法。不要按小模型测试推算 8B 吞吐量。

## 3. 部署到 Hugging Face Spaces

1. 将上一步导出的目录内容放到独立的 Model Repo 根目录，保留子目录。示例命令使用 [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/en/guides/cli)，执行前确认目标仓库、访问权限和资产发布范围。
2. 创建 Gradio Space，将 `app.py`、`src/` 和 `requirements.txt` 复制到其仓库根目录。从 GitHub 同步代码时，保留 Space 自己的 `README.md`。在其顶部的 [YAML 配置](https://huggingface.co/docs/hub/spaces-config-reference) 中设置 `sdk: gradio`、`sdk_version: "6.9.0"`、`python_version: "3.12"` 和 `app_file: app.py`。Space 由 SDK 提供 Gradio，通过 [requirements.txt](https://huggingface.co/docs/hub/spaces-dependencies) 安装推理依赖。本地运行时用 `requirements-space.txt` 一并安装两者。
3. 在 Space 设置里选择 L4 或 A10G，配置下面的变量并启动。私有模型需要把有读取权限的 `HF_TOKEN` 放进 **Secrets**。启动时会校验清单、频表、分词器、读写权重和模型结构。无需挂载训练机目录。

```bash
hf auth login
hf upload YOUR_ACCOUNT/qwen8b-r-demo ../qwen8b-r-demo . --repo-type model
```

| 变量 | 默认值 | 用途 |
| --- | --- | --- |
| `QWEN8B_BUNDLE` | 必填 | 例如 `YOUR_ACCOUNT/qwen8b-r-demo` |
| `QWEN8B_MODEL` | `Qwen/Qwen3-8B` | 与训练时一致的底座和分词器 |
| `QWEN8B_METHOD` | `both` | 也可用 `mean_slot` 或 `bucket_delta` |
| `QWEN8B_DEVICE` | `cuda` | 设备选择，CPU 适合轻量测试 |
| `QWEN8B_MAX_ROWS` | `50000` | 每份记忆的活跃行上限，还受物理桶数限制。本地对应 `--max-rows` |
| `QWEN8B_MAX_FILE_MB` | `128` | 记忆包大小上限，单位 MiB，写入时也会检查。本地对应 `--max-file-mb` |
| `QWEN8B_ZERO_GPU` | `0` | 选择 ZeroGPU 硬件后设为 `1` |

可选变量留空或只含空格时采用默认值。`QWEN8B_BUNDLE` 仍需提供，也可在命令行指定 `--bundle`。

**专用单卡**保持 `QWEN8B_ZERO_GPU=0`。加载时直接把模型分片放到目标设备。

**[ZeroGPU](https://huggingface.co/docs/hub/spaces-zerogpu)** 需先选择相应硬件，再设 `QWEN8B_ZERO_GPU=1`。入口在 PyTorch 前导入平台的 `spaces`。启动时先在 CPU 构建底座，省略 `device_map`，随后调用 `.to("cuda")`。模块顶层的写入与流式解码函数使用 `@spaces.GPU(duration=120)`。工作进程只接收当前方法的会话数据和请求参数。导入、导出与语言切换均在 CPU 完成。

上线前请在目标 Space 用短输入验证首次分配、流式输出、取消后再次提问，以及从文件恢复后续写。CPU 进程测试和专用显卡测试无法验证平台的实际调度、CUDA 模拟或限时行为。

## 4. 验证写入、读取和恢复

1. 在上方 **1 · 写入记忆** 中输入资料并点 **写入记忆**，或直接点 **试写 1 · Mary → bathroom**。应用会清空聊天历史，将 `Mary moved to the bathroom.` 写入记忆并在卡片下方显式展示“已写入记忆（未放入对话上下文）”，同时在下方 **2 · 提问读取** 预填 `Give the current location of Mary.`。点 **提问**，查看提示命中、生成命中、片段与回答（两套 8B 均应答 `bathroom`）。
2. 选择 **关闭 · 仅读取**，点 **清空对话 · 保留记忆**，重新提问。问答模式始终只输入当前问题和 R 臂模板。**自由对话** 使用 `enable_thinking=False` 的多轮模板，会输入当前方法的聊天记录。
3. 点 **导出记忆**，若浏览器阻止自动下载，可点 **下载记忆包**。确认文件已保存后，点 **重置记忆及对话** 并在空记忆下问同一问题（应回答 `unknown`）。再导入文件重新提问，比较结果。导入成功会替换当前方法的记忆并开启新对话。文件损坏或身份不匹配时保留原有状态。
4. 继续点 **试写 2 · 覆写 → kitchen** 追加写入 `Mary moved to the kitchen.` 并再次提问（两套 8B 均应更新回答为 `kitchen`），或在 **1 · 写入记忆** 中继续追加自定义文本。切换模型方法时，每种方法保留自己的聊天记录和记忆。两个示例都会在已有记忆上追加内容，独立比较前可先重置。

命中数是找到匹配 n-gram 的位置数。高亮最多展示 12 个片段，命中本身无法证明答案正确或模型依赖了该证据。新增活跃行数是预算控制和碰撞处理后的净变化，可能为负。

快捷示例使用了第 48,322 步两套 8B R 臂检查点在训练分布内已验证的英文位置句式（单卡 4090 实测两套均稳定召回 `bathroom` 并更新为 `kitchen`，空记忆回 `unknown`）；该演示用于验证记忆读写、覆写与文件恢复机制，不代表开放域任意新实体/新词表的通用召回率。

| 策略 | 一轮正常完成后的行为 |
| --- | --- |
| `off` | 默认仅由上方「1 · 写入记忆」和快捷示例写入，避免提问语句写进记忆干扰召回 |
| `user_only` | 每轮结束后自动写入本轮用户输入，不写模型的回复（适合自由对话连续记事） |
| `user_and_assistant` | 用户输入和完整回复分别分块，保留 Recall 和 Answer 文本。模型错误也可能被写入 |

原生 Writer 每块最多接收 128 个 token。写入前会检查整轮总量，用户消息和回复合计最多 32 块。超限时保留回答和原有记忆，跳过整轮写入。解码期间逐 token 读取记忆，结束后按块写入。取消或中断不会提交半轮结果。生成达到上限按一次完整请求处理。贪心模式用温度 0，非零温度可配合 Top-p 采样。服务保留最近 32 轮历史，包含模板和预留输出的上下文上限为 4096 个 token 或模型自身更小的上限。超长输入会提示分段或清空对话。

## 5. 会话和文件边界

- 浏览器会话通过 `gr.State` 隔离，推理时按需把当前记忆迁到设备，操作结束后只保留 CPU 状态。Gradio 队列串行执行，共享底座另有进程内互斥锁。最多保留 16 个会话，状态有效期设置为 1800 秒。刷新、重启或会话淘汰后请从导出文件恢复。
- 演示专用的 `.mem.pt` 文件含格式版本、方法、R 臂、原始检查点摘要、行数、写入块数和摘要。上传内容按有界 JSON 行和固定形状的 CPU 张量字节解析。在验证大小、地址、计数、有限值、类型和 SHA-256 后，才从已检查的数据重建本地归档并调用原生 `weights_only=True` 加载器。原始训练或评测的 `.pt` 文件不能直接上传。SHA-256 检查完整性，无法验证作者身份。
- 记忆包不含聊天历史或底座权重，但键和张量可能泄露输入信息。演示未提供加密或用户认证。请勿向公开实例提交敏感数据。上传文件和下载链接进入 Gradio 临时缓存，每 10 分钟清理超过 1 小时的文件。公网部署建议限制访问和请求频率，并按主机 RAM 调低会话或文件配额。

## 6. 本地检查

```bash
python -m pip install -r requirements-space.txt
python -m pip install -e '.[test,eval]'
python -m pytest -q tests/qwen8b_space
python -m pytest -q tests/qwen8b_eval tests/bucket_delta tests/test_common_reference.py tests/test_scoring_policy.py tests/test_mean_slot*.py
python tools/audit_tree.py
```

新测试使用随机小型 Qwen3 和两套原生 Writer，纯 CPU 离线运行。Gradio 回调测试依赖 `requirements-space.txt`。既有评测的外部夹具设置见 [8B 评测指南](qwen8b_evaluation.md)。小模型测试覆盖实现一致性，正式演示前仍应使用真实模型包检查显存、首轮延迟和回答质量。
