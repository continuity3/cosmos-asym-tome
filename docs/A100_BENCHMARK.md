# A100 推理速度复现

这个入口比较 Cosmos Policy LIBERO 上的 `Dense`、`Ours`、`Uniform` 与 `Drop`。它使用官方真实模型和 LIBERO 的首个真实观测，不生成假输入或估算速度。**当前入口是原始 5 次 DiT 前向的论文四方法对照，不包含后来单独实现的 4 次前向 + 1 次泰勒外推。** A100 是否加速需要以实际结果为准。

## 方法与计时口径

- Dense：完整 1764 tokens。
- Ours：压缩区 697 tokens，保护 blank/action，动态保护当前视觉前景；动态分组开销计入计时。
- Uniform：压缩区 693 tokens，每个槽都做固定合并，包含 action。
- Drop：压缩区 697 tokens，视觉背景直接丢弃，出口最近邻补齐。

每个压缩方法分别和 Dense 配对比较，单独测完整端到端、跳过未来图像解码的仅动作端到端、纯 DiT 3 项。每项各有每臂 10 次预热和 100 次正式样本，按 Dense / 对照方法交替运行；同一真实输入与随机状态在每次前向前恢复。共 1980 次带预热的调用，请预留足够时间。纯 DiT 使用 CUDA Events 额外插桩单独测，端到端是 GPU 同步后的实际墙钟时间。仅动作和完整端到端是不同测试范围。它们不代表 LIBERO 成功率。

## 运行前提

- Linux x86-64，A100、可用的 NVIDIA 驱动，`nvidia-smi`，建议独占 GPU。该审计入口使用 **物理 GPU 0**；多卡机器请在容器层只暴露目标卡，使其成为容器内 GPU 0。不要仅在外部修改 `CUDA_VISIBLE_DEVICES` 选择其他物理卡：审计使用 `nvidia-smi --id=0`。
- GPU 需要满足官方 Cosmos Policy 所需的 CUDA 扩展（Transformer Engine、FlashAttention、Triton 等）。现有实现依赖原生 Triton 支持 1D `log(s)` bias，不保证其他 PyTorch/CUDA 版本兼容。
- Python 3.10，官方依赖锁，头less EGL/MuJoCo；足够磁盘空间。
- 需分别下载公开的 LIBERO policy 和 NVIDIA 受限的 Predict2 VAE。后者须用自己的 Hugging Face 账号在官方页面接受条款并获得访问权限；不要把令牌或权重提交到 GitHub。权重使用受各自上游许可约束。

## 安装与下载

在本仓库根目录执行。Cosmos 官方代码使用现有实验记录的 revision。LIBERO 目录是无 `.git` 的文件快照，现有 `source-provenance.json` 记录了下列 commit 和 1086 个文件的历史 blob 校验；本次整理没有重新逐文件核验。要判断 A100 是否使用完全相同的真实输入，请对照结果 JSON 中记录的输入指纹：

```bash
mkdir -p upstream checkpoints/cosmos-policy-libero checkpoints/cosmos-predict2

git clone https://github.com/NVlabs/cosmos-policy.git upstream/cosmos-policy
git -C upstream/cosmos-policy checkout 18a2accadf4e7a3531e56754102af5a24d2316da

git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git upstream/LIBERO
git -C upstream/LIBERO checkout 8f1084e3132a39270c3a13ebe37270a43ece2a01
```

按 [Cosmos Policy 官方安装说明](https://github.com/NVlabs/cosmos-policy/blob/18a2accadf4e7a3531e56754102af5a24d2316da/SETUP.md) 准备 Linux / CUDA 环境。以下命令在本仓库下建立隔离环境；`uv` 需预先安装：

```bash
export PROJECT_ROOT="$PWD"
cd upstream/cosmos-policy
UV_PROJECT_ENVIRONMENT="$PROJECT_ROOT/.venv-cosmos" \
  uv sync --frozen --no-dev --extra cu128 --group libero --python 3.10
cd "$PROJECT_ROOT"
```

使用同一个环境的 Hugging Face CLI 认证并下载。`hf auth login` 只在自己机器交互，不要把 token 写进脚本或仓库：

```bash
.venv-cosmos/bin/hf auth login
.venv-cosmos/bin/hf download nvidia/Cosmos-Policy-LIBERO-Predict2-2B \
  --revision cb689ec0e3347c13667d70a78a3447388f5c3bb8 \
  --local-dir checkpoints/cosmos-policy-libero
.venv-cosmos/bin/hf download nvidia/Cosmos-Predict2-2B-Video2World tokenizer/tokenizer.pth \
  --revision f50c09f5d8ab133a90cac3f4886a6471e9ba3f18 \
  --local-dir checkpoints/cosmos-predict2
```

如果安装的 Hugging Face 工具未提供 `hf`，请使用相同环境支持的下载工具，并保留上述路径。policy checkpoint 是文件 `Cosmos-Policy-LIBERO-Predict2-2B.pt`，不要传其目录作为权重文件。本运行不需要在线加载 T5 文本模型；要保留下载的 `libero_t5_embeddings.pkl` 和统计文件。

## 运行

```bash
# 检查 policy / text cache / VAE 的实际 SHA256，生成本机 LIBERO 配置；不占 GPU。
.venv-cosmos/bin/python scripts/run_a100_benchmark.py --run-id a100-check --prepare-only

# 四方法，LIBERO spatial 第一个真实观测，10 warmup + 100 个正式 ABAB 配对样本。
.venv-cosmos/bin/python scripts/run_a100_benchmark.py --run-id a100-spatial-001
```

每次必须换新 `--run-id`。进程持续输出运行信息，结果和所有样本保存在 `monitor/artifacts/a100-spatial-001/cosmos_paper_benchmark.json`；源文件快照与 GPU 审计也保存在该运行目录。如果中断或失败，目录会保留，但不应将部分样本当作完成结果。入口默认审计显卡计算进程；若必须共享，只能明确传 `--allow-resident-gpu-pid PID`，报告将标为非独占，可能受到干扰。脚本不会终止其他人的任务。

只测一项也可以：

```bash
.venv-cosmos/bin/python scripts/run_a100_benchmark.py \
  --run-id a100-ours-001 --methods dense ours
```

测完后可将对应 JSON 发回，以计算 Dense / Ours / Uniform / Drop 的纯 DiT、仅动作及完整端到端比值。GPU 型号、进程、实际样本及峰值显存应一并保留。不同机器的显卡与软件版本可能影响结果，不能直接用压缩 token 数推断速度。

## 单独测试固定视觉压缩 50% / 75%

固定视觉 Oracle 与上面的 `Uniform` 是不同的方法。以下入口固定分别把四个视觉槽从 196 减至 98 或 49 个 token，而 blank、动作等槽保持完整，因此压缩区总长度分别为 **1372 / 1176**；每种与 Dense 分别做 10 次预热 + 100 次 ABAB 正式配对。

```bash
.venv-cosmos/bin/python scripts/run_a100_benchmark.py \
  --run-id a100-fixed-visual-001 --fixed-visual
```

这个单独入口使用同一真实 LIBERO spatial 首观测，完整 `get_action` 同步墙钟计时（含 VAE 与模型实际输出）；结果为 `monitor/artifacts/a100-fixed-visual-001/cosmos_oracle_benchmark.json`。它不输出上面三种独立 scope 的拆解，也不包含 Taylor。不要把视觉槽压缩比例与整体序列 token 减少比例混为一谈。
