# Cosmos Policy × Asym-ToMe

可在 Linux / NVIDIA A100 上复现 Cosmos Policy 推理测速的研究代码，包含 Dense 基线、Dynamic Asym-ToMe（Ours）、Uniform 固定合并、Hard Token Drop 和 Fixed Visual Oracle（视觉槽压缩 50% / 75%）。

**快速开始：请先阅读 [A100 运行与测速说明](docs/A100_BENCHMARK.md)。** 其中包含环境安装、官方权重获取、模型输入、各方法、10 次预热 + 100 次 ABAB 样本，以及结果路径。

- 四方法测速使用官方 Cosmos Policy LIBERO 模型和真实仿真观测；不会在本仓库分发模型权重或数据集。
- 论文四方法测速使用原始 5 次模型前向。`experiments/cosmos_taylor_4plus1.py` 是后续单独的 4 次前向 + 1 次泰勒外推实现，**默认测速不会启用它**。
- 本仓库从已运行的 RTX 4090 实验整理而来，尚未在 A100 上执行完整推理与性能测试；实际速度、内核兼容性和数值正确性请以 A100 的实测为准。
- 环境安装和结果复现依赖外部项目及其许可证，见 [第三方来源](THIRD_PARTY_NOTICES.md)。
