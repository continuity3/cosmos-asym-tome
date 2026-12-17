# ATM-Refresh · RoboCasa

这里收录 Cosmos Policy 2B 与 OpenWAM Alpha GR1 的动作注意力选区版本。每次输出一个动作块时建立独立的刷新历史。两套模型都保留全部 key 和 value，动作行始终重算。部分步只对选中的视觉行计算 attention query、交叉注意力和 MLP，其他未来视觉行按各自的真实历史做一阶外推。

## 算法入口

| 模型 | 每次请求的调度 | 部分步的自注意力 Q / KV | 选区规则 |
| --- | --- | --- | --- |
| [Cosmos Policy](cosmos/policy_refresh.py) | `FFPPF` | 1,808 / 2,156 | 3 个未来相机槽分别保留 49 个核心位置和 31 个轮换位置，其余槽全部刷新 |
| [OpenWAM GR1](wam/refresh.py) | `FFPPPFPPPF` | 130 / 392 | 两帧共用 30 个核心位置，每帧另选 19 个轮换位置，加上 32 个动作行。120 个干净观测行使用首步缓存 |

`F` 表示完整计算，`P` 表示部分刷新。两者都在第二次完整计算时读取 RoPE 后的动作 Q 和全量 K，按原生 mask 对全部 key 做 softmax，跨头、动作行和层汇总后冻结核心位置。OpenWAM 的[选区与轮换](wam/selector.py)会把两帧同一空间位置的分数相加。每次重规划都重新选区。

对每层自注意力、交叉注意力和 MLP 各自的输出，若某行最近两次真实计算在 `i₀ < i₁`，则第 `i` 次的预测为

```text
y_hat = y1 + (i - i1) / (i1 - i0) * (y1 - y0)
```

外推使用去噪调用序号，差分和乘加使用 FP32，再转回输出 dtype 并应用当前步的门控。只有真实重算才更新该行的历史。这里没有视觉合并或质量偏置。OpenWAM 还会复用固定文本条件的交叉注意力 K/V 和干净观测的 K/V，计时包含这些优化。

接入自有推理脚本时，以下两个上下文各覆盖**一次**原生请求。模型必须处于 eval 模式，单样本推理，同一模型的请求需要串行。退出上下文会恢复原方法。Vanilla 直接调用原生接口。

```python
from atm_refresh.cosmos.policy_refresh import Refresh
from atm_refresh.wam.selector import install

# Cosmos Policy，五次去噪
with Refresh(model.net) as state:
    result = get_action(*args, **kwargs)
print(state.summary())

# OpenWAM，十次同步去噪，关闭编译与原生 DiT cache
with install(arch) as state:
    result = arch.generate(**generate_kwargs)
print("".join(state.calls))
```

## 准备环境

从仓库根目录执行。仅运行单元测试需要 Linux、Python 3.10+ 和 PyTorch。闭环评测另外需要 NVIDIA GPU、`nvidia-smi`、EGL 及已安装资产的两个 RoboCasa 环境。验证机器使用 48 GiB 显存，调度器固定物理 GPU 0。OpenWAM 服务启动要求空闲显存超过 30,500 MiB 和可用主存超过 27,000 MiB，独占测速要求至少 32,000 MiB 空闲显存。资源不足时队列会等待。

按各上游项目的安装说明准备环境，保留源码目录和官方检查点结构。模型进程以离线模式启动。默认资源根目录是本仓库，已有安装可通过 `ATM_ROOT` 指向其它目录，或在下列位置创建目录软链接。

| 相对 `ATM_ROOT` 的目录 | 依赖与验证版本 |
| --- | --- |
| `upstream/cosmos-policy` | [Cosmos Policy RoboCasa 安装说明](https://github.com/NVlabs/cosmos-policy/blob/18a2accadf4e7a3531e56754102af5a24d2316da/ROBOCASA.md) · `18a2acc` |
| `.venv-cosmos-robocasa` | Python 3.10，PyTorch 2.7.0+cu128，Transformer Engine 2.2，FlashAttention 2.7.3，安装 [Cosmos 专用 RoboCasa](https://github.com/moojink/robocasa-cosmos-policy) 和厨房资产 |
| `upstream/OpenWAM` | [OpenWAM](https://github.com/OpenWAM-Official/OpenWAM/tree/74457862cd39f4f0147e99eced627931a5617ed1) · `7445786`，保留 Git 元数据供测速记录版本 |
| `.venv-openwam-official` | OpenWAM 模型服务，Python 3.10，PyTorch 2.7.1+cu128，NumPy 1.26.4 |
| `upstream/robocasa-gr1-openwam` | [GR1 桌面环境](https://github.com/robocasa/robocasa-gr1-tabletop-tasks/tree/4840e671596f93ca03651524b9f72ffb1aadfeff) · `4840e67` |
| `.venv-openwam-robocasa-gr1` | 独立 [GR1 客户端与桌面资产](https://github.com/OpenWAM-Official/OpenWAM/blob/74457862cd39f4f0147e99eced627931a5617ed1/benchmarks/robocasa_gr1/README.md)，Python 3.10。两套仿真环境均使用 robosuite 1.5.1、MuJoCo 3.2.6 |

三个环境均需提供 `bin/python`。如 Transformer Engine 不能自动找到 cuDNN，可将 `CUDNN_PATH` 指向本机安装目录。根据上游许可自行准备下列本地资产，只加载可信来源的权重和嵌入。

- `checkpoints/cosmos-policy-robocasa/` 内放置 `Cosmos-Policy-RoboCasa-Predict2-2B.pt`、`robocasa_dataset_statistics.json`、`robocasa_t5_embeddings.pkl`。
- `checkpoints/cosmos-predict2/tokenizer/tokenizer.pth` 使用官方 Predict2 VAE。[加载器](cosmos/cosmos_robocasa_offline.py)检查其 SHA-256 与策略权重加载情况。
- `checkpoints/openwam-official/alpha-robocasa-gr1/` 使用 [OpenWAM](https://huggingface.co/OpenWAM) 的 `OpenWAM-Alpha-Sim-RoboCasa-GR1`，包含 `checkpoint_step_100000.safetensors`、`config.yaml`、`normalization_stats.npy` 和 `tokenizer/`。

## 运行与复核

```bash
# 在装有 PyTorch 的 Python 环境中运行 CPU 测试
python3 -B -m unittest discover -s tests -p 'test_atm_refresh.py' -v

# 已经把上游仓库和权重装在其它位置时，先设置 ATM_ROOT
export ATM_ROOT="${ATM_ROOT:-$PWD}"
python3 -B -m atm_refresh.campaign --check
python3 -Bu -m atm_refresh.campaign runs/smoke --smoke
python3 -B -m atm_refresh.report runs/smoke
```

`--check` 只检查路径与任务表。`--smoke` 每个模型运行任务 0、局号 0 的一对 Vanilla / Refresh，共 4 局，不测速。启动时会检查 Vanilla 的重复性和控制路径。Cosmos 还会检查全部行活跃时的动作哈希。该测试验证推理和配对能否复现，任务失败仍是有效仿真结果。

正式运行使用独立目录。不要启用 Python 的 `-O` 参数。

```bash
python3 -Bu -m atm_refresh.campaign runs/robocasa --wam-workers 5 --cosmos-workers 5
python3 -B -m atm_refresh.report runs/robocasa
```

- [Cosmos 的 24 个任务](cosmos/tasks.json)与 [OpenWAM 的 24 个任务](wam/tasks.json)分别跑 50 对，共 2,400 对、4,800 局。按任务号与局号的奇偶性交替两种方法的先后顺序。两侧重新建环境，校验物理初态与首个策略输入哈希，随后各自闭环执行。按模型分别汇总成功率。
- Cosmos 环境种子为 `195 * ep * 256`，策略种子为 195，每次预测 32 步并执行 16 步。OpenWAM 构造和 reset 均用 `ep`，生成种子为 42，每 32 步重规划，最多 720 步。两个模型的 `ep` 均为 0 到 49。
- 并发参数为上限。OpenWAM 共用一份模型，服务端监听本机回环端口 19172 起的连续端口。每个 Cosmos 进程加载独立模型。用相同命令和目录续跑，调度器会重新核验已完成记录。更换模型、环境或策略后请换新目录。
- 运行中可直接查看输出目录的 `reports/progress.html`，或用 `python3 -m http.server 8127 --bind 127.0.0.1 --directory runs/robocasa/reports` 在本机浏览。该命令只允许本机访问报告目录。逐对、逐任务和总表分别为 `paired.csv`、`by_task.csv` 和 `summary.csv`。异常项见 `reports/summary.json`、`errors/` 与 `logs/`。

## 测速口径

正式闭环结束后，调度器等到 GPU 可独占时依次测两个模型。每种方法预热 10 次、测量 50 次，交替执行并同步 CUDA。Cosmos 测一次 `get_action`，OpenWAM 测一次已缓存提示词的 `generate`。仿真、通信和 IK 在计时范围外。逐步 CUDA Event、FLOPs 统计和动作哈希复核单独运行，输出位于 `bench/<model>/`。

默认回放本轮 OpenWAM 首对保存的 `inputs/openwam.npz`。早期实验测速使用了另一次采集的观察，相同任务名和种子不能保证输入相同。如需重放那次采集，可在正式运行命令后同时指定 `--wam-observation`（含 `conditioning.png`、`metadata.json`、`arrays.npz` 的目录）和 `--wam-reference`（对应测速的 `environment.json`）。两种模式都先核验输入及两种动作的哈希。

计算量按矩阵实际行数统计，每次乘加按 2 FLOPs 计。Cosmos 包含选区的 QK，OpenWAM 另含选区归约与外推估算。两套统计均不覆盖完整计算图和显存访问，具体范围见 [Cosmos 统计](cosmos/measure.py) 和 [OpenWAM 统计](wam/benchmark.py)。加速比只在同一模型、同一输入内计算。
