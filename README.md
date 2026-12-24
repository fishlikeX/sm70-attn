<div align="center">

# sm70-attn

**让 Tesla V100 继续发光发热 —— 面向 Volta（SM 7.0）的 llama.cpp 深度定制分叉**

基于最新上游 [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) 深度定制的 SM 7.0（Tesla V100 32GB）推理优化分叉，面向现代混合架构与稠密模型：Qwen3.5 / 3.6 / 3.8（`qwen35`，GDN 线性注意力 + `head_dim=256` 全注意力 + 内置 MTP）、Muse Glimmer（`muse-glimmer`，`head_dim=128` + DFlash2 投机），以及其它能在 Volta 张量核心上高效运行的量化模型。

![CUDA](https://img.shields.io/badge/CUDA-12.x-76B900?logo=nvidia&logoColor=white)
![SM](https://img.shields.io/badge/SM_7.0-Volta%20%7C%20Tesla%20V100-76B900?logo=nvidia&logoColor=white)
![Upstream](https://img.shields.io/badge/upstream-532f04bf6%20(b14019%2B)-3b82f6)
![MMVQ](https://img.shields.io/badge/Volta%20MMVQ-%2B101%20verify%20rules-22c55e)
![Spec](https://img.shields.io/badge/spec-MTP%20%2B%20DFlash2-8957e5)
![TP2](https://img.shields.io/badge/2%C3%97V100-TCC%20%2B%20NVLink%20P2P%20TP2-0ea5e9)
![License](https://img.shields.io/badge/license-MIT-lightgrey)

[English](README-sm70.md) · **中文**

</div>

---

## 一页速览（2026 年 12 月实测，2× Tesla V100-SXM2-32GB，TCC + NVLink）

| 工作负载 | 单卡 V100 | 双卡 V100 TP2（TCC + P2P） | 详情 |
|---|---:|---:|---|
| **Qwen3.8-27B IQ3_S** 真实聊天，非投机 | 35.6 t/s | **50.2 t/s** | [§ 3.2](#bench-qwen-mtp) |
| **Qwen3.8-27B IQ3_S** 真实聊天，内置 MTP（`draft-mtp`，`n_max=3`） | **67.3 / 62.4 t/s**（代码/散文） | **87.3 / 79.4 t/s**（代码/散文） | [§ 3.2](#bench-qwen-mtp) |
| **Muse Glimmer 1.5 30B IQ3_S** 纯代码补全，DFlash（`n_max=6`） | **99.4 t/s**（Volta MMVQ 开启） | 暂不支持（见已知限制） | [§ 3.3](#bench-glimmer) |
| **Muse Glimmer 1.5 30B IQ3_S** 带思考聊天，DFlash（`n_max=2`） | **64.9 / 42.3 t/s**（代码/散文） | 暂不支持 | [§ 3.3](#bench-glimmer) |
| NVLink P2P 单向带宽（UVA `cudaMemcpyAsync` 实测） | — | **144.87 GB/s** | [§ 3.1](#bench-qwen-bench) |

> 本 README 里的每一个性能数字都在提交 `a2119d344`（`llama-server` build `14020`）上、在[§ 3](#bench) 所述测试机上**本轮重新实测**。旧版的 10 月数据（174k 的 `+36.2%` / `46.9 tok/s`、未复跑的 `23/23 PASS` 徽章等）已主动撤下——它们来自更早的上游基线和另一套参数组合（`q4_0` KV、`-ub 8192`、skinny 重排开启等），在追平当前上游后没有复测。标 `代码 / 散文` 的成对数字代表两条不同中文 prompt 各自独立取平均的结果。

## 目录

- [1. 项目定位](#about)
- [2. 能力矩阵（现在仓库里到底有什么）](#features)
- [3. 实测性能与复现方法](#bench)
  - [3.1 `llama-bench`：Qwen3.8-27B 非投机基准](#bench-qwen-bench)
  - [3.2 `llama-server`：Qwen3.8-27B 真实聊天（内置 MTP）](#bench-qwen-mtp)
  - [3.3 `llama-server`：Muse Glimmer 1.5 + DFlash（单卡 V100）](#bench-glimmer)
- [4. 快速上手](#quick-start)
- [5. 已知限制与避坑清单（全部实测核实）](#limits)
- [6. 环境变量参考](#env-vars)
- [7. Windows 图形界面（`sm70gui`）](#gui)
- [8. 验证工具、修复档案与技术深潜](#archives)
- [9. 仓库结构与上游同步](#layout)
- [10. 致谢与许可](#credits)

---

<a id="about"></a>

## 1. 项目定位

上游 llama.cpp 在 2026 年里已经大幅补强了 Volta 支持（常见 head_dim 已有上游 `mma_f16` 张量核 FlashAttention）。本分叉**不做上游的整体替代**，而是在持续追平上游的树之上，叠加一组**各司其职、可单独开关的 SM70 专用组件**，并坚持最小侵入：

- **专用内核全部独立成文件**（`fattn-sm70-d256*`、`mmvq-volta.cu`、`sm70-1cat-*`、`dequant-sm70.cuh`、`allreduce-p2p.cu`、`q4k-skinny.cu` 等）。上游文件（`mm.cu`、`fattn.cu`、`convert.cu`、`ggml-cuda.cu`、`common/sampling.cpp`、`tools/server/server.cpp`）只保留极薄的派发钩子或带开关的小补丁。
- **每条自定义路径都有免重编译回滚开关**：`LLAMA_SM70_D256=0`、`GGML_SM70_MMVQ_VOLTA=0` 即可退回原版内核派发；不满足形状、量化类型、mask 或批宽条件时，运行时也会自动回退上游路径。
- **混合架构与非 D256 模型都是一等公民**：`qwen35`（Qwen3.5/3.6/3.8）由 GDN 线性注意力层 + `head_dim=256` 全注意力层组成，并自带 MTP 权重；`muse-glimmer` 的 `head_dim=128`（D256 探测后直接拒绝并回落到 Volta `mma_f16` 张量核 FA），通过外置 DFlash 草稿模型做投机加速。

### 为什么“预填充增益故事”和 10 月不一样了

追平上游到 `532f04bf6`（merge 提交 `00444a101`）之后，**上游原版 Volta FA 本身已经强了很多**；同时 Qwen3.8-27B 是混合架构，预填充墙钟不再只由 `head_dim=256` 全注意力决定——大量层是 GDN 线性注意力（其当前在 Volta 上的调度状态见[已知限制](#limits)）。本轮实测里，D256 预填充最清晰的独立收益出现在**长上下文（32k：单卡 +4.1%、TP2 +3.3%）**；16k 及以下大致处在运行间噪声内。

当前在这套硬件上收益最大的三根杠杆是：
1. **原生 Windows TCC + NVLink P2P 下的双卡 `-sm tensor` 张量并行**：预填充与解码吞吐的最大单步跃升（`llama-bench` 中 32k 预填充 **+67.7%**、非投机 decode **+42~45%**）。
2. **与工作负载匹配的投机解码**：Qwen3.8 用内置 `draft-mtp`（单卡、TP2 都能跑），Muse Glimmer 用 `draft-dflash`（单卡）。**思考聊天与纯代码补全的 `n_max` 甜点位完全不同**——见[§ 3.3](#bench-glimmer)。
3. **投机验证批（`nc >= 2`）的 Volta 共享解码 MMVQ**（`GGML_SM70_MMVQ_VOLTA=1`，默认开）：在实测能赢的形状上用多列 DP4A MMVQ 替换原版小批 MMQ/vec 路径。

---

<a id="features"></a>

## 2. 能力矩阵（现在仓库里到底有什么）

| 组件 | 默认状态 | 作用与生效条件 | 源码 / 开关 |
|---|:---:|---|---|
| **D256 Split-D 预填充 + SplitKV3** | **开** | SM70 张量核 FA，要求 `head_dim=256`、单流（`Q->ne[3]==1`）、`Q->ne[1] >= 256`、`kv_len >= 256`、整数 GQA 比、K/V 类型为 `f16`/`q4_0`/`q8_0`（拒绝 `f32`）。量化 KV 走 staged f16 镜像（输出全链路 f32），长前缀带 SplitKV3 三路 KV 切分（含 NaN/零分母保护）。不满足条件自动回落到 Volta `mma_f16` / tile FA。 | `fattn-sm70-d256.cu`、`fattn-sm70-d256-kernel.cuh` · `LLAMA_SM70_D256` |
| **D256 KV 核内直读（opt-in）** | **关** | 预填充内核内直接解 `q4_0` / `q8_0` KV 块，省去 f16 镜像。省镜像显存（`q4_0` 在 229k 约省 470 MB/卡），代价是预填充慢约 4%（`q4_0`）或 9%（`q8_0`）。`q8` 直读与 staged 镜像舍入逐位一致。 | `fattn-sm70-d256-kernel.cuh` · `LLAMA_SM70_D256_Q4_DIRECT` / `_Q8_DIRECT` |
| **Mask 驱动 D256（`-kvu` + `-np > 1`）** | 自动 | unified KV 且多槽并发时，`llama-server` 自动设 `LLAMA_SM70_D256_MULTI_SEQ=1`，D256 改从 f16 KQ mask 读取可见性，不再只靠位置推因果。非 unified 的多流独立缓存批自动回退原版。 | `fattn-sm70-d256-maskmd.cuh`、`tools/server/server.cpp` · [设计文档](docs/sm70-kvu-mask-driven.md) |
| **1CatRT D256 预填充引擎（opt-in）** | **关** | 可选的 1CatRT 移植引擎：`1cat-bm96`（BM96/BN32 12-warp no-Split-D）与 `1cat-v37`（128×128 Split-KV，Q 常驻 L1）。仅接管满足条件的 `head_dim=256` 预填充形状，decode 与尾块仍走原内核。 | `sm70-1cat-d256-prefill.cu`、`sm70-1cat-d256-v37.cu` · `LLAMA_SM70_D256_ENGINE` |
| **D256 张量核解码（opt-in）** | **关** | 面向投机验证宽度 `w >= 2` 的 TC decode，要求 `head_dim=256`、GQA 比 6 或 8、KV 为 `f16`/`q4_0`；`w=1` 恒走原版 `VEC`。默认关是因为本轮 `n_max=3` 聊天 A/B 中它与默认路径基本持平（见[§ 3.2](#bench-qwen-mtp)）。 | `fattn-sm70-d256-decode.cuh` · `LLAMA_SM70_D256_DECODE` |
| **Volta 共享解码 MMVQ + 扩展规则表** | **开** | 面向多列（`nc >= 2`）验证批的多列 DP4A MMVQ：基础规则覆盖 `IQ3_S`/`IQ3_XXS`/`IQ4_XS`/`Q2_K`/`Q4_K`，外加 **101 条精确 `(type, nc, K, M)` 扩展规则**，覆盖 `IQ3_S`（19 条）、`IQ3_XXS`（20）、`IQ4_XS`（19）、`Q4_K`（9）、`Q3_K`（21）、`Q8_0`（9）、`Q2_K`（2）、`Q6_K`（2），`nc` 覆盖 **2..12**。钩子放在 `should_use_mmvq` 之前，因此原版走 MMQ 或 MMVQ 的赢格都能接管；未命中规则零额外分配直接回退。 | `mmvq-volta.cu`（钩子在 `mm.cu`） · `GGML_SM70_MMVQ_VOLTA` |
| **SM70 快速去量化** | **开** | 针对 `iq3_s` / `iq3_xxs` / `iq4_xs` 的 `sm_70` 去量化内核，与原版去量化结果**逐位一致**。 | `dequant-sm70.cuh`（钩子在 `convert.cu`） · `LLAMA_SM70_DEQUANT_FAST` |
| **通用 Volta 张量核 FA** | 上游能力 | Muse Glimmer 这类非 D256 模型（`head_dim=128`）在 `-fa on` 下走 Volta `mma_f16` 张量核 FA（上游已有能力；D256 探测日志会明确打 `REJECT: head_dim != 256` 后放行到原版分支）。 | `fattn.cu`（上游 `volta_mma_available`） · `-fa on` |
| **TCC NVLink P2P TP2 + 调优的 P2P allreduce** | 上游 + 本叉调优 | 内置 CUDA allreduce（`allreduce.cu` + `allreduce-p2p.cu`；不设 `GGML_CUDA_ALLREDUCE` 时，非 Linux 平台默认选用内置实现）中包含本叉调优的单发 P2P 窗口（默认 **176 MiB**）、80 个 block（每 SM 一个）、仅向对端暂存（流量减半）、`__threadfence()` 发布，以及 P2P allgather。 | `allreduce.cu`、`allreduce-p2p.cu` · `GGML_CUDA_P2P`、`GGML_CUDA_ALLREDUCE` |
| **投机解码** | 按启动参数 | `draft-mtp`（利用 GGUF 内置 MTP 层，**单卡与双卡 TP2 均可用**）、`draft-dflash` / `draft-dflash2`（DFlash 家族草稿，如 Muse Glimmer；已在单卡 V100 实测可用）。 | `common/speculative.cpp` · `--spec-type`、`--spec-draft-n-max`、`--spec-draft-model` |
| **Skinny 权重重排（opt-in，默认关）** | **关** | k-quant 重排（`Q2_K`–`Q6_K`）：模式 1 原地重排；模式 2 侧缓冲副本（仅 `M > 64` 用重排）。默认关有充分实测依据：模式 1 拉低 decode（`tg128` −28%）；模式 2 会在显存里多放一整份量化权重副本。`IQ_SKINNY` 还要求 `SKINNY != 0` 才生效。 | `q4k-skinny.cu`、`iq-skinny.cu`、`sm70-skinny.cu` · `LLAMA_SM70_SKINNY`、`LLAMA_SM70_IQ_SKINNY` |
| **确定性与诊断工具** | opt-in / 默认关 | `LLAMA_NEAR_TIE_EPS` 贪心近似平手确定性裁决（在采样层实现，`temp=0` 才生效）；D256 accept/reject 原因探针；张量/KV dump；逐轮子图墙钟账本；TP allreduce 计时器。 | `common/sm70-near-tie.h`、`sm70-tp-prof.h`、`step-prof.h` · 见[§ 6](#env-vars) |

> [!NOTE]
> **关于与原版逐位一致性的正确预期**：自定义内核改变了浮点累加顺序，相对原版 MMQ / FA 存在正常的舍入差异（视量化类型 `l2` 相对误差在 `1e-4` 到 `5e-3` 量级，与原版自己在 MMQ 与 MMVQ 之间的固有差异同级）。这**不是算错**，但意味着贪心 `temp=0` 长文本在候选概率极接近（near-tie）的位置偶尔会和原版派发选出不同 token。如需同一二进制下的原版内核基线，设 `GGML_SM70_MMVQ_VOLTA=0 LLAMA_SM70_D256=0` 即可。若是多并发请求因批组合变化带来的 logit 漂移，可用 `LLAMA_NEAR_TIE_EPS` 做采样层近似平手裁决（它会主动改变平手处的选择，默认关闭）。

---

<a id="bench"></a>

## 3. 实测性能与复现方法

[§ 3](#bench) 全部数字都在同一台机器、**同一个由提交 `a2119d344` 编出的二进制**上测得（`version: 1.2.0-dev (build 14020, commit a2119d344)`，MSVC `19.43.34810`，CUDA `12.8`，`-DCMAKE_CUDA_ARCHITECTURES=70`，`GGML_CUDA_FA=ON`，`FA_QUANTS = q4_0-q4_0,q8_0-q8_0,f16-f16,bf16-bf16`）。所有表格均**未开任何 skinny 重排**（`LLAMA_SM70_SKINNY` 与 `LLAMA_SM70_IQ_SKINNY` 保持默认 `0`）。测试机里那张接显示器的卡只是实测环境的一部分——所有结果要么在单张 V100 上测得，要么在两张 V100 之间测得；**你自己的机器不需要有相同的显卡搭配**，单张或多张 V100 均可按对应列参考。

### 测试平台与 A/B 口径定义

| 项目 | 配置 |
|---|---|
| 计算卡 | 2× **Tesla V100-SXM2-32GB**（SM70，各 32,626 MiB），NVLink NV6（6 条链路在线，每链路 25.781 GB/s），**两张均已切为 TCC 模式** |
| 桌面卡 | 1× GeForce RTX 3080 20GB（**WDDM** 模式），只接桌面显示，**所有基准测试均不使用** |
| 系统 | Windows 11 26H2；server 测试线程参数 `-t 12 -tb 16` |
| P2P / allreduce | `cudaDeviceCanAccessPeer` 双向均为 1；UVA P2P 拷贝单向实测 **144.87 GB/s**；本构建无 NCCL，使用内置 `allreduce.cu` + `allreduce-p2p.cu` |
| CUDA 设备顺序（TCC 下） | `llama-server --list-devices` 实测：`CUDA0` = 第一张 V100，`CUDA1` = 第二张 V100，`CUDA2` = RTX 3080 |
| 表中的 `CUDA_VISIBLE_DEVICES` | 本测试机上 `0` = 单张 V100、`0,1` = 两张 V100（所有 TP2 运行均设了 `GGML_CUDA_P2P=1`）；换机器请按你自己的 `--list-devices` 输出替换 |
| 表 A1/A2 中的 **stock** | **同一个二进制**设 `LLAMA_SM70_D256=0 GGML_SM70_MMVQ_VOLTA=0`（关掉本叉自定义注意力与 Volta MMVQ 路径，走原版内核派发） |
| 表 A1/A2 中的 **default / sm70** | **同一个二进制**设 `LLAMA_SM70_D256=1 GGML_SM70_MMVQ_VOLTA=1`（即项目默认配置） |

本测试机真实设备列表（`./build/bin/llama-server --list-devices` 原样输出）：

```text
Available devices:
  CUDA0: Tesla V100-SXM2-32GB (32626 MiB, 32308 MiB free)
  CUDA1: Tesla V100-SXM2-32GB (32626 MiB, 32308 MiB free)
  CUDA2: NVIDIA GeForce RTX 3080 (20479 MiB, 19271 MiB free)
```

> [!IMPORTANT]
> `CUDA_VISIBLE_DEVICES` 用的是 **CUDA 运行时序号**，不保证与 `nvidia-smi` 序号一致：驱动模式（WDDM / TCC）以及机器里是否还有其它显卡，都会影响 CUDA 的枚举顺序。例如本测试机在 TCC 下两张 V100 恰好排在 `CUDA0`/`CUDA1`；而在纯 V100 机器或 WDDM 机器上，V100 的 CUDA 序号可能是 `0`、`1,2` 等其它组合。**任何机器上都请先跑一遍 `./build/bin/llama-server --list-devices`**，按输出确认你的 V100 对应的 CUDA 序号。

---

<a id="bench-qwen-bench"></a>

### 3.1 `llama-bench`：Qwen3.8-27B 非投机基准

模型：`Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf`（`GSQ-RCO IQ3_S` 量化，自带 MTP 权重；架构 `qwen35`，65 个 block，GDN 线性注意力层 + `head_dim=256` 全注意力层（24 个 Q 头 / 4 个 KV 头），训练上下文 262,144）。`llama-bench` 不开投机，所以 `tg` 测的是纯 `nc=1` 解码。

#### 表 A1 —— `q8_0` KV，`-b 4096 -ub 2048`，`-r 3`（单位：tokens/s，均值 ± 标准差）

| 测试项 | 单卡 V100 stock（`D256=0, MMVQ=0`） | 单卡 V100 默认（`D256=1, MMVQ=1`） | 双卡 TP2 stock | 双卡 TP2 默认 |
|---|---:|---:|---:|---:|
| `pp512` | 927.5 ± 1.5 | 917.0 ± 3.8 | 1560.9 ± 4.4 | 1566.0 ± 0.6 |
| `pp4096` | 1208.2 ± 1.6 | 1197.6 ± 0.4 | 1992.4 ± 6.0 | 2000.5 ± 3.7 |
| `pp16384` | 1090.5 ± 3.9 | **1107.9 ± 3.2** | 1846.1 ± 3.2 | 1871.1 ± 7.1 |
| `tg128` | 35.62 ± 0.11 | 35.56 ± 0.05 | 50.59 ± 0.09 | 50.53 ± 0.10 |

#### 表 A2 —— `f16` KV，`-b 8192 -ub 8192`，`-r 2`（单位：tokens/s，均值 ± 标准差）

| 测试项 | 单卡 V100 stock | 单卡 V100 默认 | 双卡 TP2 stock | 双卡 TP2 默认 |
|---|---:|---:|---:|---:|
| `pp8192` | 1170.8 ± 0.5 | 1182.0 ± 4.7 | 1976.3 ± 1.4 | 1981.1 ± 0.6 |
| `pp32768` | 1002.3 ± 0.1 | **1043.7 ± 0.4（+4.1%）** | 1694.5 ± 0.5 | **1750.7 ± 0.2（+3.3%）** |
| `tg64` | 36.21 ± 0.15 | 36.10 ± 0.24 | 51.75 ± 0.02 | 51.65 ± 0.03 |

补充参考：Muse Glimmer 1.5（`GSQ-RCO IQ3_S`，`head_dim=128`）在单卡 V100 上用同一套 `llama-bench` 参数（`-ngl 99 -fa 1 -ctk q8_0 -ctv q8_0 -b 4096 -ub 2048 -p 512,4096,16384 -n 128 -r 3`），跑的是 stock 环境（`LLAMA_SM70_D256=0 GGML_SM70_MMVQ_VOLTA=0`）：`pp512` **886.4 ± 4.5**，`pp4096` **1189.5 ± 11.7**，`pp16384` **1063.2 ± 11.8**，`tg128` **30.04 ± 0.51** tok/s。（注意：`llama-bench` 背靠背 decode 循环与 `llama-server` 带 HTTP/思考输出的测量属于不同测试工具与上下文配置，请只在同一工具内部横向对比。）

#### 复现表 A1

```bash
# bash / Git Bash 写法（PowerShell 写法见第 4 节）
# 改成你的本地模型路径，以及 --list-devices 查到的 V100 CUDA 序号（0 / 0,1 仅为本测试机示例）
MODEL=/path/to/Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf
V100_ONE=0        # 单张 V100 的 CUDA 序号
V100_TWO=0,1      # 两张 V100 的 CUDA 序号（逗号分隔）
BENCH=./build/bin/llama-bench

# 单卡 V100，原版内核派发
CUDA_VISIBLE_DEVICES=$V100_ONE LLAMA_SM70_D256=0 GGML_SM70_MMVQ_VOLTA=0 \
  $BENCH -m "$MODEL" -ngl 99 -fa 1 -ctk q8_0 -ctv q8_0 -b 4096 -ub 2048 \
  -p 512,4096,16384 -n 128 -r 3 -o json

# 单卡 V100，默认 sm70 内核
CUDA_VISIBLE_DEVICES=$V100_ONE LLAMA_SM70_D256=1 GGML_SM70_MMVQ_VOLTA=1 \
  $BENCH -m "$MODEL" -ngl 99 -fa 1 -ctk q8_0 -ctv q8_0 -b 4096 -ub 2048 \
  -p 512,4096,16384 -n 128 -r 3 -o json

# 双卡 V100 TP2（加 -sm tensor；stock 对照把两个 LLAMA_/GGML_SM70_ 变量设为 0）
CUDA_VISIBLE_DEVICES=$V100_TWO GGML_CUDA_P2P=1 LLAMA_SM70_D256=1 GGML_SM70_MMVQ_VOLTA=1 \
  $BENCH -m "$MODEL" -ngl 99 -fa 1 -ctk q8_0 -ctv q8_0 -b 4096 -ub 2048 \
  -p 512,4096,16384 -n 128 -r 3 -sm tensor -o json
```

复现表 A2 只需换成 `-ctk f16 -ctv f16 -b 8192 -ub 8192 -p 8192,32768 -n 64 -r 2`。

**如何正确解读这张表（不吹不黑）：**
- **D256 预填充在它占比足够高的地方发力。** 在 `pp32768` 上它稳定带来 **+4.1%**（单卡）和 **+3.3%**（TP2）增益；在 512–16k 段，对这个 GDN 占比很高的混合模型基本打平（±1% 内），部分原因也是 GDN 层目前在 V100 上走的是上游非 MMA 路径（见[§ 5](#limits)）。
- **纯 `tg`（`nc=1`）在 stock 与默认之间本来就不该变**（`35.6` 对 `35.6`、`50.6` 对 `50.5`）：`GGML_SM70_MMVQ_VOLTA` 只管 `nc >= 2` 的验证批，`LLAMA_SM70_D256_DECODE` 默认又是关的。解码要提速，靠的是下面的投机解码和 TP2。
- **双卡 V100 TP2 是最大的吞吐杠杆。** 通过 NVLink P2P 跑 `-sm tensor`，32k 预填充从 1043.7 拉到 **1750.7 t/s（+67.7%）**，非投机 decode 比单卡快 **约 +43%**。decode 不翻倍的原因很实在：每 token 的张量并行 allreduce 固定延迟、GQA 只有 4 个 KV 头导致切分受限、单流权重流式读取等收益都是亚线性的。

---

<a id="bench-qwen-mtp"></a>

### 3.2 `llama-server`：Qwen3.8-27B 真实聊天（内置 MTP）

这是在 V100 上跑 Qwen3.8-27B 最推荐的方式：MTP（`--spec-type draft-mtp`）直接使用 GGUF 里内置的 MTP 权重（无需外挂第二个草稿模型），并且**单卡 V100 和双卡 TP2 都能正常跑**。

**测量协议**：OpenAI 兼容接口 `POST /v1/chat/completions`，`temperature: 0`，`max_tokens: 256`，`cache_prompt: false`，服务端带 `--reasoning-effort low --temp 0` 启动，每条 prompt 连跑 3 次取 `timings.predicted_per_second` 的平均。两条非重复的中文用户 prompt（聊天接受率随内容变化，换成你自己的问题数值也会变，这是正常现象）：

- **代码 prompt（`code`）：** `请用 Python 实现一个 LRU 缓存类（支持 get 和 put，要求 O(1) 复杂度），并附带一个简单使用示例。`
- **散文 prompt（`prose`）：** `请写一段 250 字左右的短文，描写秋日傍晚山间古镇的景色与氛围，语言细腻自然。`

| 配置 | `code` tg（t/s） | `code` 相对单卡非投机 | `prose` tg（t/s） | `prose` 相对单卡非投机 |
|---|---:|---:|---:|---:|
| 单卡 V100，非投机（`--spec-type none`） | 35.59 | 1.00× | 35.60 | 1.00× |
| 双卡 V100 TP2，非投机（`-sm tensor`，`--spec-type none`） | 50.19 | 1.41×（+41.0%） | 50.19 | 1.41×（+41.0%） |
| **单卡 V100，MTP `n_max=3`**（默认，`D256_DECODE=0`） | **67.34** | **1.89×（+89.2%）** | **62.40** | **1.75×（+75.3%）** |
| **双卡 V100 TP2，MTP `n_max=3`**（`-sm tensor`，默认） | **87.29** | **2.45×（+145.3%）** | **79.39** | **2.23×（+123.1%）** |
| 对照：单卡 V100，MTP `n_max=3` + `LLAMA_SM70_D256_DECODE=1` | 67.42 | 1.89× | 62.46 | 1.75× |
| 对照：双卡 V100 TP2，MTP `n_max=3` + `LLAMA_SM70_D256_DECODE=1` | 87.38 | 2.45× | 79.60 | 2.23× |

从这组数据能读出的三件事：
- **MTP 在同一硬件上带来多少收益**：单卡 V100 上 MTP `n_max=3` 比非投机快 **+89.2%（代码）/ +75.3%（散文）**；在双卡 TP2 上，相对 TP2 非投机（50.19 / 50.19）也快 **+73.9% / +58.2%**。所以“双卡 + MTP”的 **87.29 / 79.39 t/s** 是叠乘出来的，不是拿 TP2 去比别人单卡非投机。
- **TP2 在单卡 MTP 之上再叠加多少**：`code` 再快 **+29.6%**，`prose` 再快 **+27.2%**。
- **`LLAMA_SM70_D256_DECODE=1` 在这套负载上基本打平**（67.42 对 67.34，87.38 对 87.29，差距 <0.15%），所以它保持默认关闭。

#### 复现步骤（Windows PowerShell）

每次跑一段（都在 `8080` 端口起服务，测完关掉再起下一组）。先把代码块开头的三个变量改成你机器上的模型路径和 V100 的 CUDA 序号（用 `llama-server --list-devices` 查询）。

```powershell
# --- 双卡 V100 TP2 + MTP n_max=3（两张 V100 上的日常聊天首选） ---
$MODEL = "C:\path\to\Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf"  # <-- 改成你的模型路径
$V100_ONE = "0"      # <-- 单张 V100 的 CUDA 序号（用 --list-devices 查询）
$V100_TWO = "0,1"    # <-- 两张 V100 的 CUDA 序号，逗号分隔

$env:CUDA_VISIBLE_DEVICES = $V100_TWO
$env:GGML_CUDA_P2P = "1"          # 注意：只要变量存在就开 P2P；关闭请 Remove-Item 删除该变量
$env:LLAMA_SM70_D256 = "1"
$env:GGML_SM70_MMVQ_VOLTA = "1"
# LLAMA_SM70_SKINNY 和 LLAMA_SM70_IQ_SKINNY 保持不设置（默认 0）

.\build\bin\llama-server.exe `
  -m $MODEL `
  -sm tensor -ngl 99 -fit off -c 32768 -b 4096 -ub 2048 `
  -fa on -ctk q8_0 -ctv q8_0 -np 1 `
  --spec-type draft-mtp --spec-draft-n-max 3 `
  --reasoning-effort low --temp 0 -t 12 -tb 16 `
  --host 127.0.0.1 --port 8080
```

切到**单卡 V100**：把 `$env:CUDA_VISIBLE_DEVICES = $V100_TWO` 改为 `$env:CUDA_VISIBLE_DEVICES = $V100_ONE`，执行 `Remove-Item Env:GGML_CUDA_P2P -ErrorAction SilentlyContinue`，并去掉 `-sm tensor`。切到**非投机**：把 `--spec-type draft-mtp --spec-draft-n-max 3` 换成 `--spec-type none`。

另开一个终端运行下面的 Python 脚本发送测试请求：

```python
import json, urllib.request

def chat(prompt, n=3):
    tgs = []
    for _ in range(n):
        body = {"messages": [{"role": "user", "content": prompt}],
                "max_tokens": 256, "temperature": 0, "cache_prompt": False}
        req = urllib.request.Request("http://127.0.0.1:8080/v1/chat/completions",
                                     data=json.dumps(body).encode("utf-8"),
                                     headers={"Content-Type": "application/json; charset=utf-8"})
        with urllib.request.urlopen(req, timeout=300) as r:
            tgs.append(json.loads(r.read())["timings"]["predicted_per_second"])
    return round(sum(tgs) / len(tgs), 2)

print("code :", chat("请用 Python 实现一个 LRU 缓存类（支持 get 和 put，要求 O(1) 复杂度），并附带一个简单使用示例。"))
print("prose:", chat("请写一段 250 字左右的短文，描写秋日傍晚山间古镇的景色与氛围，语言细腻自然。"))
```

---

<a id="bench-glimmer"></a>

### 3.3 `llama-server`：Muse Glimmer 1.5 + DFlash（单卡 V100）

模型文件（两个文件放在同一目录下即可，启动时传入各自的完整路径）：
- 主模型：`Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S.gguf`（`muse-glimmer` 架构，52 层，`head_dim=128`，训练上下文 1,048,576；`-fa on` 时走 Volta `mma_f16` 张量核 FA，D256 干净拒绝不插手）
- 草稿模型：`dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf`（官方 DFlash 草稿，`Q4_K_M`，约 1.88 GB）
- 投机参数：`--spec-type draft-dflash --spec-draft-model <草稿.gguf> --spec-draft-n-max <N>`

> [!WARNING]
> **DFlash + `-sm tensor`（TP2）目前跑不起来**（启动即触发 `ggml-backend-meta.cpp` 断言，见[§ 5](#limits)）。下面所有 Glimmer DFlash 数字均为**单卡 V100**。

Glimmer 非投机基线（server 参数为 `-ngl 99 -fit off -c 32768 -b 4096 -ub 2048 -fa on -ctk q8_0 -ctv q8_0 -np 1 -t 12 -tb 16` 加 `--spec-type none`，TP2 时另加 `-sm tensor` 并设 `GGML_CUDA_P2P=1`），同一构建实测：
- `/completion`（`n_predict=256`，`temperature=0`，2 次均值；代码为 `Scheduler` 类补全 prompt，散文为非重复“气象站悬疑故事”续写 prompt）：**单卡 V100 为 35.64 / 35.78 t/s**，**双卡 V100 TP2（`-sm tensor`）为 53.05 / 53.10 t/s**——Glimmer **非投机 TP2 完全正常**，比单卡快 **+48.9% / +48.4%**。
- `/v1/chat/completions` 非投机（[§ 3.2](#bench-qwen-mtp) 的 LRU 代码 / 秋日古镇散文聊天 prompt，3 次均值）：**单卡 V100 为 36.35 / 36.29 t/s**（即下方 3.3b 表格的基线行）。

#### 3.3a 纯代码补全（`/completion`，无思考段）

测量协议：固定的一段非重复 Python `TTLCache` 代码续写 prompt（完整原文与可运行脚本见下方折叠块），调用 `/completion`，`n_predict=256`、`temperature=0`、`cache_prompt=false`、`n_max=6`，**连跑 4 次取均值**；两次运行 server 参数完全相同（`-ngl 99 -fit off -c 32768 -b 4096 -ub 2048 -fa on -ctk q8_0 -ctv q8_0 -np 1`），只切 `GGML_SM70_MMVQ_VOLTA`。

| `GGML_SM70_MMVQ_VOLTA` | tg（t/s，4 次均值） | 平均草稿接受长度 `mean len` | 相对变化 |
|---|---:|---:|---:|
| `0`（原版 MMVQ/MMQ 派发） | 88.82 | 5.80 | 基线 |
| **`1`（默认：Volta MMVQ + 101 条扩展规则）** | **99.35** | **6.07** | **+11.9%** |

- **把“纯内核加速”和“E2E 收益”拆开说清楚（诚实归因）**：在同轮交错微基准里，把 `VOLTA_EXT_RULES` 选出的 **101 个精确 `(type, nc, K, M)` 形状**逐个对比原版派发（`ggml_cuda_mul_mat_vec_q_volta` vs stock dispatch），**101 条全部赢格**：单 kernel 加速比介于 **1.034×（+3.4%）到 1.643×（+64.3%）**之间，**中位数 1.151×（+15.1%）**；全部 63 个内核模板实例均为 **0 栈溢出（`STACK:0`）**。101 个形状的最大相对 L2 误差为 `4.88e-3`（与原版自己 Q2_K 的 MMQ-vs-MMVQ 舍入差同级；非 Q2_K 形状约 `1.8e-4`）。
- 在上面这条 E2E 测试里，开启 Volta MMVQ 后浮点舍入的微小差异让贪心输出在个别近似平手处少翻了一次车，`mean len` 从 5.80 变成了 6.07——所以 **+11.9% 的 E2E 提升同时包含了每趟验证变快与这条样本上接受率略变好的共同作用**，不能全当成纯内核单趟提速。
- 对比单卡非投机解码（`/completion` 与聊天实测约 **35.6–36.4 t/s**），`99.35 t/s` 在结构化代码补全上约为基座裸解码的 **2.8 倍**。

<details>
<summary>展开：3.3a 的精确 Python prompt 与完整复现脚本</summary>

```python
import json, os, subprocess, time, urllib.request

# 修改为你本地的可执行文件与模型路径（下方路径仅为占位示例）：
EXE = r"./build/bin/llama-server.exe"   # Linux 下改为 "./build/bin/llama-server"
GSQ_M = r"C:\path\to\Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S.gguf"
GSQ_D = r"C:\path\to\dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf"
V100_DEV = "0"                          # 目标 V100 的 CUDA 序号（用 --list-devices 查询）
PORT = 18357

PY_PROMPT = (
    "下面是一个 Python 项目中实现缓存与任务调度的代码，请继续往下补全类的核心方法：\n\n"
    "```python\n"
    "import time\n"
    "import heapq\n"
    "from collections import OrderedDict\n"
    "from typing import Any, Optional, Callable\n\n"
    "class TTLCache:\n"
    "    def __init__(self, max_size: int = 1024, default_ttl: float = 60.0):\n"
    "        self.max_size = max_size\n"
    "        self.default_ttl = default_ttl\n"
    "        self._data: OrderedDict[str, tuple[Any, float]] = OrderedDict()\n\n"
    "    def get(self, key: str) -> Optional[Any]:\n"
    "        if key not in self._data:\n"
    "            return None\n"
    "        value, expire_at = self._data[key]\n"
    "        if time.monotonic() > expire_at:\n"
    "            del self._data[key]\n"
    "            return None\n"
    "        self._data.move_to_end(key)\n"
    "        return value\n\n"
    "    def set(self, key: str, value: Any, ttl: Optional[float] = None) -> None:\n"
)

def post(path, body):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}",
                                 data=json.dumps(body).encode("utf-8"),
                                 headers={"Content-Type": "application/json; charset=utf-8"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.loads(r.read().decode("utf-8"))

for tag, mv in (("mv0", "0"), ("mv1", "1")):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=V100_DEV, GGML_SM70_MMVQ_VOLTA=mv)
    args = [EXE, "-m", GSQ_M, "--spec-type", "draft-dflash", "--spec-draft-model", GSQ_D,
            "--spec-draft-n-max", "6", "-ngl", "99", "-fit", "off", "-c", "32768",
            "-b", "4096", "-ub", "2048", "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0",
            "-np", "1", "--host", "127.0.0.1", "--port", str(PORT), "-lv", "4"]
    p = subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env)
    try:
        t0 = time.time()
        while time.time() - t0 < 120:
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2) as r:
                    if r.status == 200: break
            except Exception:
                time.sleep(0.5)
        post("/completion", {"prompt": "Hi", "n_predict": 24, "temperature": 0, "cache_prompt": False})
        tgs = [post("/completion", {"prompt": PY_PROMPT, "n_predict": 256, "temperature": 0,
                                    "cache_prompt": False})["timings"]["predicted_per_second"]
               for _ in range(4)]
        print(tag, "avg tg =", round(sum(tgs) / len(tgs), 2), tgs)
    finally:
        p.terminate()
        p.wait(timeout=30)
        time.sleep(2)
```

</details>

#### 3.3b 真实聊天（带思考段，`/v1/chat/completions`）

与[§ 3.2](#bench-qwen-mtp) 完全相同的聊天测试协议和两条 prompt（`--reasoning-effort low`，`temp=0`，`max_tokens=256`，每条 3 次均值）。除最后一行外均使用 `GGML_SM70_MMVQ_VOLTA=1`（默认）：

| `--spec-draft-n-max`（`n_max`） | `code` tg（t/s） | `code` 相对非投机 | `prose` tg（t/s） | `prose` 相对非投机 | 实测表现 |
|---:|---:|---:|---:|---:|---|
| 关闭（`--spec-type none`） | 36.35 | 1.00× | 36.29 | 1.00× | 基线 |
| **2** | **64.89** | **+78.5%** | **42.30** | **+16.6%** | **聊天甜点位（两项均正收益）** |
| 3 | 57.32 | +57.7% | 34.12 | −6.0% | 散文开始倒退 |
| 4 | 60.04 | +65.1% | 30.90 | −14.8% | 宽验证在思考段大量浪费 |
| 6（Volta MMVQ 开，默认） | 53.49 | +47.2% | **26.84** | **−26.1%** | 思考段 `mean len ≈ 1.61` |
| 6（Volta MMVQ 关，`=0`） | 49.32 | +35.7% | 25.13 | −30.8% | 同 `n_max` 下 Volta MMVQ 依然更快 |

> [!TIP]
> **为什么纯代码补全推荐 `n_max=6`，带思考的聊天却只推荐 `n_max=2`？**
> 即使加了 `--reasoning-effort low`，Glimmer 仍会输出一段思考链，而**思考段里的草稿 token 非常发散**（实测思考段 `mean len` 只有 **1.5–1.6**）。当 `n_max=6` 时，草稿一次提 6 个 token，思考段里大部分被拒，主模型却要为 `nc = 7` 列的验证批买单。代码块与固定语法结构的草稿接受长度则高得多（`mean len ≈ 5.8–6.1`），因此 `n_max=6` 在无思考的纯代码补全里大杀四方，在散文聊天里反而负加速。
>
> **建议**：Glimmer 日常带思考聊天用 **`--spec-draft-n-max 2`**（本轮实测代码 +78.5%、散文 +16.6%，没有负收益项）；纯代码补全 / 无思考续写用 **`--spec-draft-n-max 6`**（单卡 V100 约 99 t/s）。

> [!WARNING]
> **测投机解码时，小心 prompt 复读造成的“假高速度”。** 如果测试 prompt 里把公文套话或同一段话粘贴两遍，草稿模型会直接照抄上下文：我们实测在重复文本上出现过 `mean len` **12.75–14.94**、**130–153 t/s** 的虚高数字，而换到真正非重复的散文后 `mean len` 立刻回落到 **3.3–5.4**。验收时请打开详细日志（`-lv 4`）同时核对 `mean len`，并使用全新、非模板化的 prompt。

---

<a id="quick-start"></a>

## 4. 快速上手

### 4.1 编译（Windows，CUDA 12.x，MSVC 2022）

```powershell
cmake -B build -G Ninja -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=70
cmake --build build --target llama-server llama-bench -j
```

注意事项：
- 给 V100 编译时**请显式传 `-DCMAKE_CUDA_ARCHITECTURES=70`**：只为 SM70 生成机器码，避免为其它显卡架构生成用不到的 fatbin 目标而拉长编译时间。同时 CMake 里 Volta 专属的部分构建规则（如 SM70 GDN OBJECT 目标 `gdn-chunk-sm70.cu`）也是检查 `CMAKE_CUDA_ARCHITECTURES` 列表中是否包含 `70` 来决定是否启用的（该 GDN 内核当前的钩子状态见[§ 5](#limits)）。
- 上面的命令使用 `-G Ninja`（单配置生成器），产物在 `build/bin/`。如果你省略 `-G Ninja` 使用 CMake 在 Windows 上的默认 Visual Studio 多配置生成器，二进制产物会在 `build/bin/Release/`，后文运行命令里的路径对应改为 `./build/bin/Release/llama-server.exe` 即可。
- `llama-bench` 是静态链接 ggml 的——切 commit 后务必显式带 `--target llama-bench` 一起重编，否则旧的 `llama-bench.exe` 可能还在跑旧代码却让你误以为测的是新提交。
- Linux 原生构建同理（`cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=70 && cmake --build build -j`）。记住 **WSL2 下两张 V100 无法走 NVLink P2P**（GPU-PV 限制）——要 NVLink TP2 请用原生 Linux 或原生 Windows TCC。

### 4.2 启动前先看清楚卡序号

```powershell
nvidia-smi --query-gpu=index,name,memory.used,driver_model.current --format=csv
.\build\bin\llama-server.exe --list-devices
```

`CUDA_VISIBLE_DEVICES` 使用的是上面第二条命令打印出的 **CUDA 序号**，它和 `nvidia-smi` 序号不一定相同（驱动模式 WDDM/TCC、以及机器里是否有其它显卡都会影响 CUDA 排序）。举例来说，本测试机的 `nvidia-smi` 顺序是桌面卡在前、两张 TCC V100 在后，但 CUDA 把两张 V100 排成了 `CUDA0`/`CUDA1`；而在只有 V100 的机器，或桌面卡占着 `CUDA0` 的 WDDM 机器上，你的 V100 可能是 `CUDA0` 或 `CUDA1,CUDA2`。请按你屏幕上 `Available devices:` 实际列出的 V100 序号来设置后面的变量。

### 4.3 现成配置推荐（按场景抄作业）

| 场景 | 硬件 | 关键参数组合 |
|---|---|---|
| **Qwen3.8-27B MTP 聊天（单人聊天最快）** | 1× 或 2× V100 | `-fa on -ctk q8_0 -ctv q8_0 -fit off -c 32768 -b 4096 -ub 2048 --spec-type draft-mtp --spec-draft-n-max 3 --reasoning-effort low`；TP2 额外加 `-sm tensor`、设 `GGML_CUDA_P2P=1`、把 `CUDA_VISIBLE_DEVICES` 设为两张 V100 的 CUDA 序号 |
| **Qwen3.8-27B 长上下文非投机 / 吞吐优先** | 2× V100 TP2 | 同上但关掉投机（`--spec-type none`），TP2 在 32k 可达约 1,750 t/s 预填充（`f16` KV、`-b 8192 -ub 8192` 条件） |
| **Muse Glimmer 带思考日常聊天** | 1× V100 | `--spec-type draft-dflash --spec-draft-model <dflash.gguf> --spec-draft-n-max 2 -fa on -ctk q8_0 -ctv q8_0 --reasoning-effort low` |
| **Muse Glimmer 纯代码补全 / 代码续写** | 1× V100 | 同上但 `--spec-draft-n-max 6`，走无思考的 `/completion` 补全请求 |
| **超长上下文显存吃紧** | 1× 或 2× V100 | 用 `-ctk q4_0 -ctv q4_0`，必要时加 `LLAMA_SM70_D256_Q4_DIRECT=1`（仅对 `head_dim=256` 模型有效；省 f16 镜像显存，预填充略慢） |

任何不满足自定义内核准入条件的张量（head_dim 不对、`f32` KV、`nc=1`、缺 mask/非因果、GQA 比不符等），**运行时都会自动回退到上游内核**，不需要手动改代码。

---

<a id="limits"></a>

## 5. 已知限制与避坑清单（全部实测核实）

下表每一项都在 2026 年 12 月这轮整理中查过源码或在本机复现过：

| 组合 / 开关 | 已核实的真实结果 | 正确做法 |
|---|---|---|
| `--spec-type draft-dflash`（或 `draft-dflash2`）**搭配** `-sm tensor` | **启动即崩溃**（退出码 `3221226505` / `0xC0000409`），断言：`ggml-backend-meta.cpp:589: GGML_ASSERT(src_ss[0].axis != GGML_BACKEND_SPLIT_AXIS_0) failed` | `draft-dflash` 只在**单卡 V100** 上用；双卡 TP2 改用 `draft-mtp`（Qwen）或 `--spec-type none` 非投机 |
| 设 `GGML_CUDA_P2P=0` 想关 P2P | **照样开启 P2P！** `ggml-cuda.cu` 里是 `getenv("GGML_CUDA_P2P") != nullptr`，只看变量在不在、不看值 | 想关 P2P 必须**彻底删掉这个环境变量**（PowerShell：`Remove-Item Env:GGML_CUDA_P2P`；bash：`unset GGML_CUDA_P2P`） |
| 手动设 `GGML_CUDA_ALLREDUCE=auto` | 当前 `ggml-cuda.cu` **不识别 `"auto"`**：会打印 `unknown GGML_CUDA_ALLREDUCE value` 警告并调用 `init_none`（**关闭 allreduce**） | TP2 想走内置 P2P allreduce 请**保持该变量不设**（Windows 默认即 `internal`），或显式设 `GGML_CUDA_ALLREDUCE=internal`（关闭 TP2 的 `none` 仅限排查专用） |
| WSL2（GPU-PV）下跑双 V100 TP2 | WSL2 的 GPU 半虚拟化看不到 V100 之间的 NVLink P2P | TP2 请在原生 Windows（TCC）或原生 Linux 下跑 |
| 在一条命令里重复写多个 `--spec-type` | `arg.cpp` 对 `--spec-type` 采用 **append（追加）** 语义，多个投机类型会被组合，冲突时报错如 `draft-dflash, draft-dflash2, draft-dspark and draft-lilicorr cannot be combined` | `--spec-type` **只传一次**（强制关闭投机用 `--spec-type none`）。GUI 只有一个 `--spec-type` 输入框，天然避开这个坑 |
| V100 处于 WDDM 模式想跑 NVLink P2P | WDDM 下 NVLink 对端访问通常不可用；旧 WDDM 文档里的拓扑与现在不同 | 用管理员权限切 TCC（`nvidia-smi -i <idx> -dm 1` 后重启；TCC 卡不能再接显示器），重启后重新跑 `--list-devices` 确认序号 |
| TP2 / 大上下文依赖 `-fit` 自动模式 | 自动 fit 启发式可能把某一层塞回 CPU，影响性能预期 | 手动规划 TP2 时加 `-fit off` 并显式指定 `-c` |
| 开 `LLAMA_SM70_SKINNY=1` / `2` 或 `LLAMA_SM70_IQ_SKINNY=1` | 默认 `0` 是刻意定的（见 `q4k-skinny.cu` 内锁定频率 A/B 注释）：模式 1 `pp512` +10% 但 `tg128` **−28%**；模式 2 在 `M > 64` 预填充 +9%、decode 不变，**但显存里要多放一整份量化的权重副本**（`IQ_SKINNY` 还要再加侧缓冲显存，且必须 `SKINNY != 0` 才生效） | 除非你明确证明自己是预填充瓶颈且显存充裕，否则保持 `0`。`SKINNY` 的 k-quant 支持集是 `Q2_K`–`Q6_K`，不含 `Q8_0` |
| 开 `LLAMA_SM70_D256_Q4_DIRECT=1` / `Q8_DIRECT=1` | 用预填充速度（`q4` 慢约 4%、`q8` 慢约 9%）换取省去 f16 KV 镜像显存。另外注意 D256 TC decode（`LLAMA_SM70_D256_DECODE`）只吃 `f16`/`q4_0` KV，不吃 `q8_0` | 除非 f16 镜像显存真的让你塞不下上下文，否则保持 `0` |
| `-kvu` + `-np > 1` 时手动设 `LLAMA_SM70_D256_MULTI_SEQ=0`（或任何非 `1` 的值） | 共享 KV 池的位置公式因果律会串到别的槽，`server.cpp` 检测到后会把整进程的 `LLAMA_SM70_D256` **强制改成 `0`**（宁可回退原版也不给错数） | 别手动设 `MULTI_SEQ`，让 server 自己设成 `1`；或者去掉 `-kvu` 走每序列独立缓存 |
| 贪心 `temp=0` 下自定义路径与原版输出分叉 | 浮点非结合性的正常表现：不同 kernel 舍入差（`l2` ~1e-4..5e-3）在 top-2 差距极小（near-tie）处会翻转 argmax | 对比基线时用 `LLAMA_SM70_D256=0 GGML_SM70_MMVQ_VOLTA=0`；多并发请求因批调度带来的 ~0.2 nat 漂移可用下面的 `LLAMA_NEAR_TIE_EPS` 处理 |
| GDN 线性注意力在 V100 上的现状（`qwen35` 模型） | **本次整理的重要发现（2026-12）**：早期移植的 TileLang GDN 分块预填充（`gdn-chunk-sm70.cu`，由 `506bc9506` 引入）在 `CMAKE_CUDA_ARCHITECTURES` 含 `70` 时仍会被编译并链接进 `ggml-cuda`，**但它在 `gated_delta_net.cu` 里的调用钩子在上游合并 `4c634bf01`（`Merge upstream/master (ce94c097b)`）时被冲掉了**，当前没有任何调用方。上游新写的 `gated-delta-net-mma.cu` 又明确只放行 Ampere/Ada/Blackwell（要求 `ampere_mma_available` 且在白名单里），**不含 Volta**。因此在今天的 V100 上，`qwen35` 的 GDN 层走的是上游 `gated_delta_net_cuda`（CUDA core）路径。 | 旧环境变量 `LLAMA_SM70_GDN_PROLOGUE` 和 `LLAMA_SM70_GDN_CHUNK` **在代码里已不存在**，已从本 README 删除。基于当前上游 GDN 重新接通或重写 Volta 分块预填充钩子，是一个真实存在、值得做的下一步优化点 |

---

<a id="env-vars"></a>

## 6. 环境变量参考

下面的默认值全部直接读自当前源码，并与 GUI 的环境变量目录（`tools/sm70gui/sm70_env.json`，已同步按源码核准）保持一致。当代码默认行为是“由 server 推导”或“不设环境变量”时，GUI 目录的默认列也对应使用空字符串（表示 GUI 不导出该变量，交由服务端/代码走默认分支）。

### 注意力 —— D256 家族

| 变量 | 代码默认值 | 作用说明 |
|---|:---:|---|
| `LLAMA_SM70_D256` | `1` | 内置 D256 注意力总开关（源码判断首字符 `e[0] == '0'`）：设 `0` 让内置 D256 预填充（及 D256 TC 解码）回落到原版 FA。它不会关闭 Volta MMVQ 或快速去量化（完整原版内核 A/B 需同时设 `GGML_SM70_MMVQ_VOLTA=0`），也不会关闭显式选择的 1Cat 引擎（见下行） |
| `LLAMA_SM70_D256_ENGINE` | 空 | 预填充引擎选择：留空 = 内置 Split-D D256；`1cat-bm96`（或别名 `1cat`）= 1CatRT BM96/BN32 引擎（`q_len>=256`）；`1cat-v37` = 1CatRT v37 128×128 Split-KV 引擎（`q_len>=64`、`kv_len>=512` 且 `q_len×GQA>=256`）。两者都走 staged f16 KV 镜像并要求 `head_dim=256` 等条件，且由本开关独立控制——在 `fattn.cu` 中先于 D256 检查，不受 `LLAMA_SM70_D256=0` 关闭 |
| `LLAMA_SM70_D256_DECODE` | `0` | 开启 D256 张量核 decode，接管满足条件的验证批（`w >= 2`、GQA 比 6 或 8、KV 为 `f16`/`q4_0`、`head_dim=256`）；`w=1` 恒走原版 |
| `LLAMA_SM70_D256_DEC_WMAX` | 由 server 推导 | 环境变量未设时，`tools/server/server.cpp` 自动设为 `min(n_parallel * (1 + draft_n_max), 8)`（投机关闭时 `drafts=0`，`-np 1` 时为 `1`；`-np 1`、`n_max=3` 时为 `4`）。绕过 server 直接在 backend 单独用时，代码内默认值是 `8`；`wmax <= 0` 表示不设上限。仅在 `LLAMA_SM70_D256_DECODE=1` 时有意义 |
| `LLAMA_SM70_D256_Q4_DIRECT` | `0` | 预填充核内直读 `q4_0` KV 块（不建 f16 镜像）；省镜像显存，预填充慢约 4% |
| `LLAMA_SM70_D256_Q8_DIRECT` | `0` | 同上针对 `q8_0` KV（舍入与 staged 镜像逐位一致）；实测形状预填充慢约 9% |
| `LLAMA_SM70_D256_DEC_Q4` | `0` | D256 decode 内核里直读 `q4_0`（与预填充的 `Q4_DIRECT` 相互独立） |
| `LLAMA_SM70_D256_SPLITS` | `0` | D256 TC decode 的 KV 切分上限覆盖（仅在 `LLAMA_SM70_D256_DECODE=1` 且满足 decode 条件时生效）：`0`（默认）按 `clamp(kv_len / 920, 1, 48)` 自适应；设 `>0` 时把上限改为 `min(该值, 256)`（下限保护为 1） |
| `LLAMA_SM70_SPLITKV3_MIN_KV` | `2048` | 启用预填充 SplitKV3 三路切分的最小 `kv_len`（设 `0` 关闭 SplitKV3） |
| `LLAMA_SM70_D256_MULTI_SEQ` | 由 server 管理 | 多槽 unified KV 提示。留空时，若 `kv_unified && n_parallel > 1`，server 设为 `1`（在符合 f16 mask 条件的节点上启用 mask 驱动路径）。用户自己设的值优先；但在 `-kvu -np>1` 下设成非 `1` 会触发 server 把 `LLAMA_SM70_D256` 强置为 `0` |
| `LLAMA_NEAR_TIE_EPS` | `0`（关） | 在 `common/sampling.cpp`（`common/sm70-near-tie.h`）实现的贪心近似平手裁决，单位 nat。当设成 `> 0` 且 `temp == 0` 且 `n_probs == 0` 时，所有与最高 logit 差距不超过 `eps` 的候选视为平手，取 **token id 最小**的那个。用于消除多并发因 batch tiling 变化引起的 ~0.2 nat 漂移（历史实测参考值 `0.25`）；它会改变临界处的贪心选择，与原版 argmax 输出不同 |

### GEMM、去量化与权重布局

| 变量 | 代码默认值 | 作用说明 |
|---|:---:|---|
| `GGML_SM70_MMVQ_VOLTA` | `1` | 启用 Volta 多列共享解码 MMVQ（`nc >= 2`），覆盖基础规则 + 101 条 `VOLTA_EXT_RULES` 精确规则。设 `0` 强制走原版 MMVQ/MMQ 派发（干净的 A/B 开关） |
| `LLAMA_SM70_DEQUANT_FAST` | `1` | `iq3_s` / `iq3_xxs` / `iq4_xs` 的 SM70 快速去量化内核（与原版逐位一致）。设 `0` 用原版去量化 |
| `LLAMA_SM70_SKINNY` | `0` | k-quant 重排（`Q2_K`–`Q6_K`）：`0` 关；`1` 原地重排（代码注释记录 `pp512` +10%、`tg128` −28%）；`2`（除 `0`/`1` 外的其它整数也归到 `2`）侧缓冲重排、仅用于 `M > 64`（显存多一整份量化权重）。同时是 `IQ_SKINNY` 的前提 |
| `LLAMA_SM70_IQ_SKINNY` | `0` | 额外把受支持的 IQ 类型也重排到侧缓冲（目录记录预填充 +2–3%、侧缓冲显存 +7.3%）。仅在 `LLAMA_SM70_SKINNY != 0` 且模型含 `IQ3_S`/`IQ3_XXS`/`IQ2_XS`/`IQ2_S` 张量时生效 |

### 多卡 / TP2 / P2P（无 NCCL 构建使用内置 CUDA allreduce）

| 变量 | 代码默认值 | 作用说明 |
|---|:---:|---|
| `GGML_CUDA_P2P` | 不设（关） | **存在即开启**（`getenv != nullptr`）：打开对端 GPU 的 `cudaDeviceEnablePeerAccess`。TCC NVLink 下设为 `1` 即可（**任意值包括 `'0'` 或空字符串都会开启**）；**关闭必须 unset 删除变量** |
| `GGML_CUDA_ALLREDUCE` | 不设 = 平台默认 | **保持不设变量**时：Linux 用 NCCL，非 Linux（如 Windows）用内置 `internal` allreduce（因此 Windows 上不用设置它）。显式可识别的值只有 `nccl`、`internal`、`none` 三个；**设成其它任何字符串（包括 GUI 目录里写的 `auto`）都会打 `unknown` 警告并落到 `none`——即关闭 allreduce**，TP2 下会算错或崩溃 |
| `GGML_CUDA_P2P_ALLGATHER` | `1` | 开启 P2P allgather 路径（`0` 回退普通路径） |
| `GGML_CUDA_P2P_AR_MAX_BYTES` | `184549376`（176 MiB） | 单发 P2P allreduce 的消息字节上限（本叉从原版 1 MiB 提到 176 MiB，以覆盖预填充的 `[n_embd × ub]` f32 partial）；`0` 关闭单发路径 |
| `GGML_CUDA_P2P_AR_NBLOCKS` | `80` | P2P allreduce 的 block 数（V100 默认 1 个/SM）。因为按 block 序号跨卡同步需要所有 block 同时驻留，代码启动时会把该值**钳制到 `[1, 各卡最小 SM 数]`** 区间，越界会打印警告并自动钳制 |
| `GGML_CUDA_P2P_AR_LL_MAX_BYTES` | `131072`（128 KiB） | 低延迟（LL）P2P allreduce 路径的字节上限 |
| `GGML_CUDA_P2P_AR_LL_PAYLOAD` | `0`（f32 载荷） | 低延迟 allreduce 链路上的数据格式：只有字面量 `f16` 或 `bf16` 会启用 16 位载荷（链路字节减半，但会对分片求和做舍入——属于 opt-in 且会改变结果），其余任何值（含 `0`、`1`）均为默认 f32 |
| `CUDA_VISIBLE_DEVICES` | 系统环境 | 按 **CUDA 运行时序号**选择并重排设备（序号不一定等于 `nvidia-smi` 序号，受驱动模式与机器内显卡组合影响）。先用 `--list-devices` 确认 |

### 调试与性能剖析（除 `D256_DEBUG` 默认打有限条摘要外，其余默认全关）

| 变量 | 默认值 | 作用说明 |
|---|:---:|---|
| `LLAMA_SM70_D256_DEBUG` | 不设 = `1`（摘要模式） | 控制 D256 `ACCEPT`/`REJECT` 探针日志（输出到 stderr）：**不设变量**为摘要模式（最多打 5 条 `real` + 20 条 `ph` 后自动安静，正常日志里看到的 `[sm70-d256] ph#` 就是它）；设 **`0`**（或任何 `<=0` 整数）= 完全静默；设任何 `>0` 整数（`1` 和 `2` 都会进此分支）= 详细模式，**每次调用都打印、不限条数**（刷屏量很大，排障完记得改回 `0` 或 unset） |
| `LLAMA_SM70_IQ_PARITY` | 不设 | 只要变量存在，首次 repack 时把侧缓冲去量化与原版去量化逐值比对并打印 `nbad` |
| `LLAMA_SM70_SKINNY_DEBUG_STOCK` | `0` | `1` 强制 IQ 类型走原版路径；`2` 强制 k-quant 类型走原版路径 |
| `LLAMA_SM70_STEP_PROF` | `0` | 逐轮 / 逐子图墙钟账本（`ggml-step-prof.h`、`sm70-ctx-prof.h`） |
| `LLAMA_SM70_TP_TIMING` | 不设 | 只要变量存在即开启（设 `0` 也会开）：打印 TP allreduce 累计墙钟时间（每次测量插入同步，有测量开销；关闭请 unset） |
| `LLAMA_SM70_KV_OCC` | 不设 | 只要变量存在即开启（设 `0` 也会开）：打印每个 ubatch 的 KV 池占用统计（`src/sm70-kv-occ.h`；关闭请 unset） |
| `SM70_DUMP` / `SM70_DUMP_KV` / `SM70_DUMP_MAX` | 不设 / 不设 / `4096` | 把注意力输出 / D256 的 K-Q-V 输入 dump 到指定文件路径，供离线比对（配合 `verify/dump_*.sh`） |

---

<a id="gui"></a>

## 7. Windows 图形界面（`sm70gui`）

仓库里已经**预编译打包好**一个开箱即用的启动器与 Web UI：`tools\sm70gui\sm70gui.exe`——目标机器**不需要装 Python，也不需要自己打包**（原生窗口使用系统自带的 WebView2 运行时）。完整手册见 [`tools/sm70gui/README.md`](tools/sm70gui/README.md)。

- **独立窗口与系统托盘**：双击打开它自己的 WebView2 窗口（默认 `http://127.0.0.1:8199/`，**不会自动弹出浏览器标签页**）。点 × 默认**最小化到右下角托盘**（可在 **关于 → 设置** 里改）；在托盘菜单点**退出**才会同时结束启动器和由它拉起的 `llama-server`。
- **命令行参数**：`--gui-port <端口>`（默认 `8199`）、`--no-browser`（只跑后台服务不开窗口）、`--autostart`（启动即加载已保存的模型）、`--no-autostart`、`--server-exe <路径\llama-server.exe>`（不传则依次找 exe 同目录、`./bin`、`<repo>\build\bin`）、`--config <配置文件路径>`。
- **仅回环监听的安全边界**：GUI 面板固定绑定 `127.0.0.1`，且会检查 HTTP `Host` 头——只要不是回环地址（`127.0.0.1`、`localhost`、`[::1]`）一律返回 **HTTP 403**，它不是给公网暴露用的 Web 服务器。它拉起的子进程 `llama-server` 的 `--host` 默认也是 `127.0.0.1`（在 Launch 设置里作为 `host` 字段暴露，定义见 `sm70_config.py`）；launcher 还会给 `llama-server` 传 `--metrics --slots` 供监控页读取。
- **全机共享一份配置**：对话、采样、API key、主题、语言存在 `sm70gui-ui.json`，启动参数存在 `sm70gui-config.json`（命名配置在 `sm70gui-profiles/`），默认都在 `llama-server.exe` 旁边（也可由 `--config` 或 `SM70GUI_CONFIG` 指定）。内嵌窗口和同地址的浏览器看到是同一份状态，输入停止 500 ms 后自动写盘。`localStorage` 只是首屏缓存。
- **Launch 页能干的事**：选本地 `.gguf`（走 `-m`）或填 `user/repo[:quant]`（走 `-hf`），可选 `mmproj` 视觉投影、草稿模型路径（`--spec-draft-model`）；**只允许勾选 SM70（cc 7.0）的卡**（`CUDA_VISIBLE_DEVICES` 按 CUDA 序号拼接，非 `nvidia-smi` 序号），其余显卡只显示不提供开关；核心 server 参数直接填表，没覆盖到的写“额外参数”；环境变量表来自 `sm70_config.py` + `sm70_env.json`，带中英双语说明和代码默认值，常用项直接展示，TP2/上游/调试项折叠在**高级**区。选了冲突组合（例如模型没有 IQ 张量却开 `IQ_SKINNY`）会提示原因，下方命令行预览导出的就是真实 `exec` 的环境。
- **日志与多开保护**：启动器日志在 `%TEMP%\sm70gui-launcher.log`，子进程 `llama-server` 日志在 `%TEMP%\sm70gui-server.log`。重复双击不会起第二个实例，而是唤起已有窗口（后台无窗口实例会提示访问 URL）。
- **维护者改 GUI 后**：修改 `tools/sm70gui/` 或 `tools/webui/` 后运行 `tools\sm70gui\build_exe.bat`（调用 PyInstaller），它会重新生成 `tools/sm70gui/sm70gui.exe`（该文件**随仓库提交**，别人 clone 下来直接能用），并在 `build\bin` 下已有 `llama-server.exe` 时同步刷新 `build\bin\sm70gui.exe`。

---

<a id="archives"></a>

## 8. 验证工具、修复档案与技术深潜

> 历史档案阅读须知：`verify/`、`bench/` 和 `docs/sm70-*.md` 里保存的是 2026 年 8–11 月期间编写的自包含测试工具、负载和详尽的工程复盘。文档里记录的历史通过率与 profile（例如当年的 `23/23` harness、174k 预填充剖析、GDN prologue 融合测试等）**反映的是它们各自提交日期时的代码与基线**，本次 README 装修**没有把这些旧 harness 全部重跑一遍**。部分旧文档里写的开关（如 GDN prologue 相关环境变量）已在后续上游合并中被删除或断连，详见[§ 5](#limits)。根目录的 `sm70-hook.patch` 只是 v1.0 管线验证的历史补丁存档，**千万不要在当前分支上再打一遍**（代码早已在树里）。

<a id="verify-tools"></a>

### 8.1 自包含验证与归因工具（[`verify/`](verify/)）

独立的 CUDA harness 都可以在测试机上直接用 `nvcc -arch=sm_70` 编译；shell 包装脚本使用 `bash` 运行（Windows 下可用 Git Bash）。

| `verify/` 内路径 | 用途 |
|---|---|
| `sm70_verify.cu`、`run.sh`、`run.ps1` | D256 内核 harness，对拍 CPU f32 参考（dense / f32 输出 / 尖峰值 / 位置优先 K,V / SplitKV3 边界 / q4-direct 用例） |
| `sm70_verify_maskmd.cu`、`run_maskmd.ps1`、`run_p2_gates.sh` | Mask 驱动 D256 统一池 harness，对拍 CPU f32 参考（多槽连续、带空洞、交错排布、尾块、空行、bounds 内核） |
| `kvu_gate.py` | `-kvu -np N` 端到端门禁：对比 `LLAMA_SM70_D256=1` 与 `=0`，并跑两遍控制组测出调度漂移基线作为 logprob 判据 |
| `sm70_dequant_parity.cu` | 真实 launch 的去量化 parity 门禁（每次 launch/拷贝查错、输出投毒、强制检查 fp16 scale 有限——专门为在旧版越界 LUT bug 上失败而设计） |
| `sm70_attn_micro.cu` | 生产几何下的独立 D256 预填充微基准（可切 SplitKV3 / q4-direct / dense，带朴素参考校验） |
| `sm70_mma_peak.cu` | 裸 `mma.sync` 吞吐探针：测 `mma` 峰值随 warp 内独立累加器链数的变化（天花板分析的核心证据） |
| `sm70_gemm_micro.cu` | 生产 GEMM 形状下 cuBLAS vs 先去量化再 cuBLAS 对比 |
| `sm70_gdn_prologue_bitexact.cu`、`sm70_gdn_prologue_microtest.cu` | 归档的 GDN l2norm prologue 融合逐位一致性与微测试工具（当前 GDN 钩子状态见上方说明） |
| `logit_ab_fixed.sh`、`logit_q4direct.sh`、`q4_ab.sh`、`q4_ab_176k.sh`、`perf_ab.sh`、`perf_ab_176k.sh`、`text_sanity.py` | 端到端 logit A/B、量化 A/B、吞吐与文本 sanity 检查脚本 |
| `ablate.py` | 不改生产头文件，生成“只计时”的内核变体（用 `if (false)` 关掉内层某个阶段做消融归因） |
| `sm70_layer_diff.py`、`sm70_variant_scan.py`、`sm70_repro.py`、`dump_*.sh` | 三方归因 / 变体扫描工具包（8/23 stride bug 就是用它定位的） |

[`bench/`](bench/) 保存标准长上下文负载（`prompt_46k.txt`、`prompt_176k.txt`）、10 月 26 日的历史扫描 CSV（`perf-2026-10-26-1gpu.csv`、`perf-2026-10-26-tp2.csv`——**属于历史数据，不是上面 12 月的新数字**）以及零第三方依赖的 HTML/SVG 画图脚本（`plot_sm70_perf.py` + `shot_chart.bat`）。根目录的 `sm70-attn-perf*.png` 就是那批 10 月旧图，文件保留在仓库里，但新 README 顶部不再引用以免误导。

设计与复盘文档（均在 `docs/` 下）：
- [`docs/sm70-attn-d256-prefill-limit.md`](docs/sm70-attn-d256-prefill-limit.md) —— D256 预填充天花板与累加器链分析
- [`docs/sm70-kvu-mask-driven.md`](docs/sm70-kvu-mask-driven.md) —— 统一 KV 池（`-kvu`）mask 驱动设计与门禁
- [`docs/sm70-determinism-findings.md`](docs/sm70-determinism-findings.md) —— 不确定性根因排查
- [`docs/sm70-perf-inventory.md`](docs/sm70-perf-inventory.md) —— 历史性能盘点
- [`docs/sm70-decode-tc-port-plan.md`](docs/sm70-decode-tc-port-plan.md) —— D256 张量核 decode 移植计划
- [`docs/sm70-gdn-prologue-fusion.md`](docs/sm70-gdn-prologue-fusion.md) —— GDN prologue 融合研究与逐轮预算剖析（历史档案）

<details>
<summary><strong>8.2 修复档案 —— 五个值得记住的根因（点击展开）</strong></summary>

**A. 上下文“失忆”/ 污染（8 月 23 日，9 行 stride 修复）**
- **症状**：23 个“失忆”特征——模型能接上最近几句，但更早的上下文全忘。
- **根因**：D256 launcher 假设 `to_fp16_nc` 去量化输出排布是 `[ne2][ne1][ne0]`（头优先），实际线性化为 `[ne1][ne2][ne0]`，即位置优先 `[ctx][hkv][D]`。按头优先 stride 去索引 K，把每次 `q4_0`-K 预填充的 K 都打乱了：每个全注意力层输出偏差约 0.69 相对误差，累积成 O(1) nat 的 logit 漂移并翻转贪心 argmax。
- **修复与钉死**：9 行 stride 修复（`284b251`）；由 `sm70_variant_scan.py` 锁定（K 转置变体把 |v−C| 从 0.69 降到 0.08）；`posK`/`posKV` 用例永久留在 `verify/sm70_verify.cu` 里。

**B. 多模态 + 投机解码崩溃（8 月 24 日，上游 issue ggml-org#27408）**
- **症状**：`--spec-type draft-dflash` 下发图片，报 `llama_decode(ctx_dft) rc=-1` → HTTP 500 `failed to process mtmd chunk`。
- **根因**：图片批里每一行的 position 是常数（空间结构在 target 的 M-RoPE 里），后续文本从 `image_pos + grid_height` 继续；草稿模型的一维 KV cache 两种位置形状都存不下。
- **修复**：`common/speculative.cpp` 三处修改——`process()` 跳过 embedding 批并在下一个 token 批到达时用零特征行补洞；`draft()` 把噪声块放在草稿缓存自己的 `pos_max + 1`；`pos_max`-vs-`N` 警告降级为调试提示。target 依然逐个验证草稿 token，输出分布不变。

**C. Skinny 模式下 `IQ3_S` 权重全零（10 月 26 日，无 `-rdc` 时的跨 TU `__device__` 符号）**
- **症状**：`SKINNY=2 + IQ_SKINNY=1` 时，超过约 128 token 的 prompt 模型都像“没看到用户说话”，短对话却正常（`M<=64` 走了原版原始字节旁路，把 bug 盖住了）。
- **根因**：`IQ3_S` design-B 展开要读一张 `__device__` f16 网格表 `iq3s_grid_f16`，表定义并初始化在 `iq-skinny.cu`，消费它的模板实例却在 `q4k-skinny.cu`。构建没开可重定位设备代码（`-rdc`）时，跨 `.cu` 文件的 `extern __device__` 绑不到定义——消费方 TU 读到的是一张全零表，所有 IQ3_S 权重被展开成 `0.0`。
- **定位与修复**：`LLAMA_SM70_IQ_PARITY=1` 直接打出 `iq3_s nbad = 52,420,257 / 52,428,800`（全零）。修复（`6cb842973`）改为表内部链接（每个 TU 各持一份），由发起 kernel 的 TU 首次使用前做逐设备懒初始化（`iq_skinny_init_lut`）。教训：**没开 `-rdc` 就别跨 `.cu` 文件共享可变 `__device__` 数组**。

**D. ≥30k 上下文不确定性（10 月 26 日，两个真把数值算错的独立 bug）**
1. **`IQ4_XS` 去量化 LUT 越界读**：高半字节写成 `(q >> 8j) >> 4`，漏了 `& 0xF` 掩码——拿一个 32 位数去索引只有 16 项的表，垃圾值取决于内存里恰好放了什么（所以进程第一次预填充和后面几次不一样）。补上 `& 0xF` 修复（`ac3c27910`），快速去量化随即与原版逐位一致。
2. **D256 因果上界取了填充后的键数**：launcher 传入的 `kv_len - q_len` 假设了未填充形状，而 `mask->ne[0]` 会为分块对齐向上填充——导致首行看到未来 token、末行读到上一个请求留下的填充列陈旧 KV。修复（`315dbb08e`）改为对 mask 末行做单调二分查找真实活键数，与 decode 内核用的是同一套探针。

**E. TP2 预填充比单卡还慢（10 月 26 日，P2P allreduce 消息窗口太小）**
- **症状**：22k 预填充 TP2 只有 739 t/s，单卡反而有 765 t/s；计时跳过 allreduce 后发现它占了整趟的 **62%**。
- **根因**：单发 P2P allreduce 的默认消息窗口只有 1 MiB。而预填充的 `[n_embd × ub]` f32 partial 在 554 token 时约 11 MB、8192 token 时约 168 MB，根本进不了 NVLink 路径，全落进主机中转的 copy-engine 归约（PCIe 往返每条消息约 122 ms，每层两次）。
- **修复链（`allreduce-p2p.cu`）**：`627961dc0` 默认窗口提到 **176 MiB**（`184549376` 字节）；`597028032` block 数 16 → **80**（V100 每 SM 一个）；`4463259d1` 只往对端暂存并从本地源发起归约（暂存流量减半）；`17cc119fc` 把切片和标志的发布从 `__threadfence_system()` 换成 `__threadfence()`（因为两者都在对端设备显存里，无需系统级刷写）。这四项默认值今天依然写在代码里。

</details>

<details>
<summary><strong>8.3 技术深潜 —— SplitKV3、D256 decode 与预填充天花板（点击展开）</strong></summary>

**SplitKV3（预填充三路 KV 切分）**
长前缀 chunk（`kv_len >= LLAMA_SM70_SPLITKV3_MIN_KV`，默认 2048）把 KV 扫描沿 `gridDim.y` 切分三路，CTA 数 ×3，避免长 chunk 在已经很满的 SM 网格上把 KV 扫描串行化；随后一个小 merge kernel 合并每行的 `(max, sum, numerator)` 三元组。本叉补上的边界保护：某行的因果窗口在某一段内可能被完全遮住，所以 SplitKV3 实例把 `row_max` 初始化为 `-1e30`（而不是 `-inf`），防止 `(-inf) - (-inf) = NaN` 污染整条 partial 链；merge 处也对分母为 0 做了保护（`1921132d8`）。

**D256 张量核 decode：为什么只接 `w >= 2`、GQA 6 或 8、`f16`/`q4_0` KV**
深上下文 decode 是延迟问题而不是带宽问题：单 token 读 KV 根本喂不满 SM，需要把 K/V 切分到多个 block 上并行。本叉的 TC decode 内核把 GQA 行（`gqa_ratio` 为 6 或 8）打包进张量核 tile，服务于 `w >= 2` 的投机验证宽度，配合自适应 KV 切分（`LLAMA_SM70_D256_SPLITS` 默认自动，上限 48）、对 mask 二分查找活键上界，并在宽度超过单 tile 时按 32 行一趟循环处理。而在 `w = 1`（纯非投机 decode）时，原版 SIMT `VEC` 解码更快（项目记录里 TC decode 在宽度 1 反而慢 `-3..-6%`），所以 **`w = 1` 永远路由到原版**。

**D256 预填充的天花板在哪（合并前旧基线上的历史 profile）**
在 10 月的生产形状上（174k 上下文、Q4 KV 配置），D256 预填充内核跑到 **48.4 TFLOP/s = V100 125 TFLOP/s 张量核峰值的 38.7%**。消融实验（`verify/ablate.py`）把每趟 358 ms 拆成 **133 ms 张量核工作 + 225 ms 完全不重叠的 staging/softmax 胶水**；裸 `mma` 探针（`verify/sm70_mma_peak.cu`）进一步解释了原因：每个 warp 需要约 8 条独立累加器链才能接近峰值 97%，而 QK GEMM 只有 4 条。这份分析（`docs/sm70-attn-d256-prefill-limit.md`）得出的结论是：再往上大幅跃迁需要改成能重叠胶水与 MMA 的双块 ping-pong 调度，而不是继续微调 `-O3` 或 `--use_fast_math`。注意这组 profile 测于 12 月 `532f04bf6` 合并之前——请把它当作架构瓶颈分析参考，不要当成当前墙钟数字。

**TP2 meta 后端的执行模型**
`-sm tensor` 跑在 llama.cpp 的 meta 后端上：按子图向不同设备派发，并在张量并行边界做由主机编排的 allreduce（每个注意力层有两个归约点）。这解释了为什么双卡 V100 每 token 解码提速（约 +42%）小于预填充吞吐增幅（32k 约 +68%），也说明为什么 NVLink P2P 与大单发窗口对 TP2 远比微调某个 kernel 更重要。

</details>

---

<a id="layout"></a>

## 9. 仓库结构与上游同步

### 关键目录与 SM70 文件分布

```text
ggml/src/ggml-cuda/
├── fattn.cu                           # 极薄 FA 派发钩子（Volta 上的 D256 / 1cat-bm96 / 1cat-v37）
├── fattn-sm70-d256.cu                 # D256 launcher、准入探测、staged KV、SplitKV3、多槽保护
├── fattn-sm70-d256-kernel.cuh         # Split-D D256 预填充内核（+ SplitKV3 + q4/q8 直读分支）
├── fattn-sm70-d256-maskmd.cuh         # 面向 -kvu 多槽池的 mask 驱动 D256 变体
├── fattn-sm70-d256-decode.cuh         # opt-in D256 张量核 decode 内核（w >= 2）
├── sm70-1cat-d256-prefill.cu          # opt-in 1CatRT BM96/BN32 预填充引擎（LLAMA_SM70_D256_ENGINE）
├── sm70-1cat-d256-v37.cu              # opt-in 1CatRT v37 128x128 Split-KV 引擎
├── mm.cu                              # 极薄钩子（约 548–557 行）调用 ggml_cuda_mul_mat_vec_q_volta
├── mmvq-volta.cu / .cuh               # Volta DP4A 多列 MMVQ + 101 条 VOLTA_EXT_RULES 扩展规则表
├── mmq-config-volta.cuh               # Volta MMQ/MMVQ 配置调整
├── convert.cu                         # LLAMA_SM70_DEQUANT_FAST 快速去量化开关
├── dequant-sm70.cuh                   # 逐位一致的 sm_70 iq3_s / iq3_xxs / iq4_xs 去量化内核
├── allreduce.cu / allreduce-p2p.cu    # 内置 allreduce + 调优的单发 P2P / 低延迟 P2P 内核
├── q4k-skinny.cu / iq-skinny.cu       # opt-in 权重重排布局（默认 0）
├── sm70-skinny.cu                     # skinny 派发辅助与 stock 调试切分
├── gdn-chunk-sm70.cu                  # TileLang GDN 分块内核 —— 含 '70' 时会被编译，但当前未挂钩子（见 § 5）
└── sm70-vendor/                       # 供 vendor 内核使用的 CuTe/CUTLASS（Apache-2.0）与 flash（BSD-3）头文件
common/sm70-near-tie.h                 # LLAMA_NEAR_TIE_EPS 贪心近似平手裁决（由 sampling.cpp 调用）
tools/server/server.cpp                # 启动时为 unified-KV 与投机设置 MULTI_SEQ / DEC_WMAX 提示
tools/sm70gui/ + tools/webui/          # 预编译 sm70gui.exe、Python 启动器源码、Web UI、环境变量目录
verify/                                # 自包含内核 harness、门禁、消融与归因工具
bench/                                 # 长上下文 prompt 负载、历史 CSV、画图脚本
docs/sm70-*.md                         # 设计说明、确定性与天花板复盘文档
```

模型定义走的上游对应文件也在树里：`src/models/qwen35.cpp` / `qwen35moe.cpp` / `qwen3next.cpp`（GDN + 全注意力混合架构），`src/models/muse-glimmer.cpp` / `muse-spark.cpp`（Muse Glimmer 家族，配合 `common/speculative.cpp` 里的 DFlash 草稿驱动）。

### 分支、同步策略与协作约定

- **`main`** 是 `fishlikeX/sm70-attn` 的主分支：上游 `ggml-org/llama.cpp` `master` + SM70 栈。最近一次追平上游的合并是 **`00444a101`**（合入上游 **`532f04bf6`**；当前 HEAD `a2119d344` 的 `llama-server --version` 输出 `1.2.0-dev (build 14020)`）。
- **`main` 是保护分支**：禁止 force-push（强推），禁止 amend 已经推送的提交；修正请追加正常的新提交。
- **新内核解耦原则**：新的 SM70 内核放进独立文件（遵循 `*-sm70*` / `mmvq-volta.cu` 的命名与组织方式），上游文件（`mm.cu`、`fattn.cu`、`mmvq.cu`、`vecdotq.cuh` 等）只留极薄钩子，**不要改动它们既有函数的内部实现**。这能让以后的 `Merge upstream/master` 冲突保持小而机械。（历史教训：合并 `4c634bf01` 时，`gated_delta_net.cu` 里那一大段 GDN 钩子就被上游重构冲掉了；尽量把逻辑放独立文件、只留几行受保护调用点。）
- **根目录的 `AGENTS.md` 是上游 llama.cpp 的贡献者规范**，文中明确写了只适用于 `ggml-org/llama.cpp`、**分叉（forks）豁免**。请不要把本分叉里的实验性改动顺手提到上游 PR/issue；本分叉自己的约定优先。
- **提交署名约定**：人类提交使用仓库 git 身份（`fishlikeX`）；本叉 AI 参与的提交在 commit message **末尾独立成段**携带以下 trailer：
  ```text
  Co-authored-by: Agent-Tianji <agent-tianji@users.noreply.github.com>
  ```
  （该约定于 2026-11-11 从旧的 `Hermes-Tianji` 变更而来；更早的历史提交使用旧名或未带 trailer。）

---

<a id="credits"></a>

## 10. 致谢与许可

- [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) —— 宿主项目与持续追平的上游底座（MIT）
- [1CatAI/1Cat-vLLM](https://github.com/1CatAI/1Cat-vLLM) —— Split-D D256 内核、SplitKV3 以及 1CatRT BM96 / v37 预填充调度的原始出处，也是早期 D256 decode 思路的来源
- [zhinianqin/flash-attention-v100](https://github.com/zhinianqin/flash-attention-v100) —— Volta FA2 基础参考工作（BSD-3）
- [NVIDIA/cutlass](https://github.com/NVIDIA/cutlass) —— `sm70-vendor/` 下 vendored 的 CuTe / CUTLASS 头文件（Apache-2.0）
- WyvernTKC/llama.cpp-4xV100 —— 单发 P2P allreduce 设计来源（MIT），在本叉做了本地化改造与调优
- llama.cpp-v100 v100-1.1.1 —— skinny 小 M GEMM 家族与 GDN 分块预填充内核的来源（MIT，见 `ggml/src/ggml-cuda/LICENSE.v100-skinny` 与 `ggml/src/ggml-cuda/gdn-chunk-sm70/LICENSE-tilelang`）

许可证：**MIT**，与上游 llama.cpp 一致（见 [`LICENSE`](LICENSE)）。vendored 的第三方代码保留各自宽松许可：

| 路径 | 许可 |
|---|---|
| 根目录 `LICENSE` | MIT（ggml authors） |
| `ggml/src/ggml-cuda/sm70-vendor/cute`、`.../cutlass` | Apache-2.0（`sm70-vendor/LICENSE-cute-cutlass`） |
| `ggml/src/ggml-cuda/sm70-vendor/flash` | BSD-3（`sm70-vendor/LICENSE-flash-attention`） |
| `ggml/src/ggml-cuda/LICENSE.v100-skinny` | MIT（skinny 小 M GEMM 与 GDN 内核移植） |
| `ggml/src/ggml-cuda/sm70-1cat-LICENSE.txt` / `sm70-1cat-NOTICE.txt` | 1CatRT 内核移植声明 |
| `ggml/src/ggml-cuda/gdn-chunk-sm70/LICENSE-tilelang` | GDN 分块模板使用的 TileLang 许可证 |
