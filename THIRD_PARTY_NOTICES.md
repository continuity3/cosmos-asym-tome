# 第三方来源与许可证

- Cosmos Policy: [NVlabs/cosmos-policy](https://github.com/NVlabs/cosmos-policy)，参考提交 `18a2accadf4e7a3531e56754102af5a24d2316da`。上游代码采用 [Apache License 2.0](https://github.com/NVlabs/cosmos-policy/blob/18a2accadf4e7a3531e56754102af5a24d2316da/LICENSE)，上游项目及模型适用其各自的许可。`experiments/cosmos_oracle.py` 参考其 Block 算法进行了修改。
- LIBERO: [Lifelong-Robot-Learning/LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO)，本仓库不包含其代码、数据和资产；使用时请遵守上游许可证。
- Triton: `experiments/cosmos_dynamic_attention.py` 的在线 softmax 分块方法参考 [Triton fused-attention 教程](https://triton-lang.org/main/getting-started/tutorials/06-fused-attention.html)。请参见 [Triton 上游许可证](https://github.com/triton-lang/triton/blob/main/LICENSE)。
- Cosmos 模型、VAE 等权重需单独下载，受对应模型条款约束；本仓库不包含这些权重。

## ATM-Refresh 的运行依赖

- [OpenWAM](https://github.com/OpenWAM-Official/OpenWAM/tree/74457862cd39f4f0147e99eced627931a5617ed1) 提供 GR1 模型、联合注意力接口和官方仿真客户端。适配器沿用上游投影、门控及残差顺序。
- 两个仿真环境分别来自 [robocasa-cosmos-policy](https://github.com/moojink/robocasa-cosmos-policy) 与 [robocasa-gr1-tabletop-tasks](https://github.com/robocasa/robocasa-gr1-tabletop-tasks/tree/4840e671596f93ca03651524b9f72ffb1aadfeff)。任务清单用于对齐上游任务标识与顺序。
- 上游代码、模型、仿真资产和数据由使用者按各自条款另行获取。

除明确标注的第三方内容外，本仓库代码的许可尚未指定；请在重新分发或用于其他用途前确认权利人许可。
