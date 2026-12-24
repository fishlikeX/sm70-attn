<div align="center">

# sm70-attn

**Volta / Tesla V100 performance engineering for llama.cpp — SM 7.0 kernels, speculative decoding & TCC NVLink TP2**

A deep-custom fork of [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) that makes SM 7.0 (Tesla V100, 32 GB) fast and practical for modern hybrid and dense models: Qwen3.5 / 3.6 / 3.8 (`qwen35`, GDN + `head_dim=256` attention + built-in MTP), Muse Glimmer (`muse-glimmer`, `head_dim=128` + DFlash2), and other quantized models on Volta tensor cores.

![CUDA](https://img.shields.io/badge/CUDA-12.x-76B900?logo=nvidia&logoColor=white)
![SM](https://img.shields.io/badge/SM_7.0-Volta%20%7C%20Tesla%20V100-76B900?logo=nvidia&logoColor=white)
![Upstream](https://img.shields.io/badge/upstream-532f04bf6%20(b14019%2B)-3b82f6)
![MMVQ](https://img.shields.io/badge/Volta%20MMVQ-%2B101%20verify%20rules-22c55e)
![Spec](https://img.shields.io/badge/spec-MTP%20%2B%20DFlash2-8957e5)
![TP2](https://img.shields.io/badge/2%C3%97V100-TCC%20%2B%20NVLink%20P2P%20TP2-0ea5e9)
![License](https://img.shields.io/badge/license-MIT-lightgrey)

**English** · [中文](README.md)

</div>

---

## At a glance (measured on 2× Tesla V100-SXM2-32GB, TCC + NVLink, Dec 2026)

| Workload | 1× V100 | 2× V100 TP2 (TCC + P2P) | Details |
|---|---:|---:|---|
| **Qwen3.8-27B IQ3_S** chat, non-speculative | 35.6 t/s | **50.2 t/s** | [§ 3.2](#bench-qwen-mtp) |
| **Qwen3.8-27B IQ3_S** chat, built-in MTP (`draft-mtp`, `n_max=3`) | **67.3 / 62.4 t/s** (code / prose) | **87.3 / 79.4 t/s** (code / prose) | [§ 3.2](#bench-qwen-mtp) |
| **Muse Glimmer 1.5 30B IQ3_S** pure code completion, DFlash (`n_max=6`) | **99.4 t/s** (Volta MMVQ on) | Not supported yet | [§ 3.3](#bench-glimmer) |
| **Muse Glimmer 1.5 30B IQ3_S** chat with thinking, DFlash (`n_max=2`) | **64.9 / 42.3 t/s** (code / prose) | Not supported yet | [§ 3.3](#bench-glimmer) |
| NVLink P2P one-way bandwidth (UVA `cudaMemcpyAsync`) | — | **144.87 GB/s** | [§ 3.1](#bench-qwen-bench) |

> Every number in this README was re-measured on commit `a2119d344` (`llama-server` build `14020`) on the test box described in [§ 3](#bench). Older October figures (`+36.2%` / `46.9 tok/s` at 174k, `23/23 PASS` badges, etc.) were removed on purpose: they came from an older upstream baseline and a different parameter stack (`q4_0` KV, `-ub 8192`, skinny repack enabled, etc.) that has not been re-measured after catching up with current upstream. Code-completion / chat pairs below are labeled `code / prose` where two prompts were averaged separately.

## Table of contents

- [1. What this fork is](#about)
- [2. What is inside (capability matrix)](#features)
- [3. Measured performance & reproduction](#bench)
  - [3.1 `llama-bench`: Qwen3.8-27B (non-speculative)](#bench-qwen-bench)
  - [3.2 `llama-server`: Qwen3.8-27B real chat (MTP)](#bench-qwen-mtp)
  - [3.3 `llama-server`: Muse Glimmer 1.5 + DFlash on one V100](#bench-glimmer)
- [4. Quick start](#quick-start)
- [5. Known limits & pitfalls (verified)](#limits)
- [6. Environment variables](#env-vars)
- [7. Windows GUI (`sm70gui`)](#gui)
- [8. Verification, archives & deep dives](#archives)
- [9. Repository layout & upstream sync](#layout)
- [10. Credits & license](#credits)

---

<a id="about"></a>

## 1. What this fork is

Upstream llama.cpp has improved Volta support substantially over 2026 (tensor-core `mma_f16` FlashAttention is now available for SM70 for common head dimensions). This fork does **not** try to replace upstream wholesale — it adds targeted, individually switchable SM70 components on top of a current upstream tree, with upstream files kept as close to stock as possible:

- **Bespoke SM70 kernels live in their own files** (`fattn-sm70-d256*`, `mmvq-volta.cu`, `sm70-1cat-*`, `dequant-sm70.cuh`, `allreduce-p2p.cu`, `q4k-skinny.cu`, ...). Upstream files (`mm.cu`, `fattn.cu`, `convert.cu`, `ggml-cuda.cu`, `common/sampling.cpp`, `tools/server/server.cpp`) carry only thin dispatch hooks or small, guarded patches.
- **Every custom path has a runtime kill-switch.** `LLAMA_SM70_D256=0` and `GGML_SM70_MMVQ_VOLTA=0` return dispatch to stock kernels without recompiling; unsupported shapes, dtypes, masks or batch widths fall back automatically at runtime.
- **Hybrid & non-D256 models are first-class targets.** `qwen35` (Qwen3.5/3.6/3.8) mixes GDN linear-attention layers with `head_dim=256` full-attention layers and built-in MTP weights; `muse-glimmer` uses `head_dim=128` (so D256 cleanly declines and FA runs on Volta `mma_f16` tensor cores) and accelerates inference through an external DFlash draft model.

### Why the old prefill story changed

After merging upstream up to `532f04bf6` (merge commit `00444a101`), **stock Volta FA got much faster** and Qwen3.8-27B's prefill wall is no longer dominated by `head_dim=256` attention alone — much of the layer stack is GDN linear attention (see [the GDN status note](#limits)). In our current measurements, D256 prefill's clearest isolated gain is at **long context (32k: +4.1% on 1× V100, +3.3% on TP2)**; below 16k it is roughly within run-to-run noise.

Today the biggest speed levers on this hardware are:
1. **2× V100 in native Windows TCC + NVLink P2P with `-sm tensor`** (largest prefill and decode throughput jump: ~+68% prefill at 32k, ~+42–45% non-spec decode in `llama-bench`).
2. **Speculative decoding matched to the workload** (`draft-mtp` for Qwen3.8, `draft-dflash` for Muse Glimmer), with `--spec-draft-n-max` tuned for *thinking chat* vs *pure code completion* (they have very different sweet spots — see [§ 3.3](#bench-glimmer)).
3. **Volta shared-decode MMVQ for verify batches** (`GGML_SM70_MMVQ_VOLTA=1`, default on): replaces small-`nc` MMQ/vec handoffs with a DP4A multi-column MMVQ kernel on shapes that actually win.

---

<a id="features"></a>

## 2. What is inside (capability matrix)

| Component | Default | What it does & when it activates | Source / switch |
|---|:---:|---|---|
| **D256 Split-D prefill + SplitKV3** | **ON** | SM70 tensor-core FA for `head_dim=256`, single stream (`Q->ne[3]==1`), `Q->ne[1] >= 256`, `kv_len >= 256`, integer GQA ratio, K/V in `f16`/`q4_0`/`q8_0` (`f32` declined). Staged f16 mirror for quantized KV (f32 output path, SplitKV3 3-way KV split for long prefixes with NaN/zero-sum guards). Anything else falls back to Volta `mma_f16` / tile FA. | `fattn-sm70-d256.cu`, `fattn-sm70-d256-kernel.cuh` · `LLAMA_SM70_D256` |
| **D256 KV direct loads (opt-in)** | **OFF** | Read `q4_0` or `q8_0` KV blocks in-kernel instead of staging an f16 mirror. Saves mirror VRAM (~470 MB/card at 229k for `q4_0`), costs ~4% (`q4_0`) or ~9% (`q8_0`) prefill speed. `q8` direct matches staged rounding bit-for-bit. | `fattn-sm70-d256-kernel.cuh` · `LLAMA_SM70_D256_Q4_DIRECT` / `_Q8_DIRECT` |
| **Mask-driven D256 (`-kvu`, `-np > 1`)** | auto | With unified KV and multiple slots, `llama-server` sets `LLAMA_SM70_D256_MULTI_SEQ=1` so D256 reads visibility from the f16 KQ mask instead of position-only causality. Non-unified per-seq multi-stream batches fall back to stock. | `fattn-sm70-d256-maskmd.cuh`, `tools/server/server.cpp` · [docs](docs/sm70-kvu-mask-driven.md) |
| **1CatRT D256 prefill engines (opt-in)** | **OFF** | Alternative ported 1CatRT kernels: `1cat-bm96` (BM96/BN32 12-warp no-Split-D) and `1cat-v37` (128×128 Split-KV, Q resident in L1). Only eligible `head_dim=256` prefill shapes use them; decode/tails stay on standard kernels. | `sm70-1cat-d256-prefill.cu`, `sm70-1cat-d256-v37.cu` · `LLAMA_SM70_D256_ENGINE` |
| **D256 tensor-core decode (opt-in)** | **OFF** | TC decode for speculation widths `w >= 2`, `head_dim=256`, GQA ratio 6 or 8, KV in `f16`/`q4_0`. Width `w=1` always stays on stock `VEC` decode. Default off because our Dec 2026 `n_max=3` chat A/B showed it roughly tied with default (see [§ 3.2](#bench-qwen-mtp)). | `fattn-sm70-d256-decode.cuh` · `LLAMA_SM70_D256_DECODE` |
| **Volta shared-decode MMVQ + extension table** | **ON** | Multi-column DP4A MMVQ for multi-token (`nc >= 2`) verify batches: base rules for `IQ3_S`/`IQ3_XXS`/`IQ4_XS`/`Q2_K`/`Q4_K`, plus **101 exact `(type, nc, K, M)` extension rules** covering `IQ3_S` (19), `IQ3_XXS` (20), `IQ4_XS` (19), `Q4_K` (9), `Q3_K` (21), `Q8_0` (9), `Q2_K` (2), `Q6_K` (2) across `nc = 2..12`. Can win both stock-MMVQ and stock-MMQ shapes; falls back cleanly when unlisted. | `mmvq-volta.cu` (+ hook in `mm.cu`) · `GGML_SM70_MMVQ_VOLTA` |
| **Fast SM70 dequant** | **ON** | `sm_70` dequantization kernels for `iq3_s` / `iq3_xxs` / `iq4_xs`, bit-identical to stock dequant. | `dequant-sm70.cuh`, hook in `convert.cu` · `LLAMA_SM70_DEQUANT_FAST` |
| **General Volta tensor-core FA** | upstream | Non-D256 models like Muse Glimmer (`head_dim=128`) run on Volta `mma_f16` tensor-core FA with `-fa on` (upstream capability; D256 probe cleanly reports `REJECT: head_dim != 256`). | `fattn.cu` (upstream `volta_mma_available`) · `-fa on` |
| **TCC NVLink P2P TP2 + tuned P2P allreduce** | upstream + fork tuning | Built-in CUDA allreduce (`allreduce.cu` + `allreduce-p2p.cu`, selected by default on non-Linux platforms when `GGML_CUDA_ALLREDUCE` is unset) with fork-tuned one-shot P2P window (default **176 MiB**), 80 blocks (one per SM), peer-only staging and `__threadfence()` publication, plus P2P allgather. | `allreduce.cu`, `allreduce-p2p.cu` · `GGML_CUDA_P2P`, `GGML_CUDA_ALLREDUCE` |
| **Speculative decoding** | user-selected | `draft-mtp` (works on 1× V100 and on 2× V100 TP2 with Qwen3.8's built-in MTP weights), `draft-dflash` / `draft-dflash2` (DFlash family drafts such as Muse Glimmer; 1× V100 verified). | `common/speculative.cpp` · `--spec-type`, `--spec-draft-n-max`, `--spec-draft-model` |
| **Skinny weight repack (opt-in, OFF)** | **OFF** | K-quant repack (`Q2_K`..`Q6_K`): mode 1 in-place, mode 2 side-buffer copy for `M > 64`. Default OFF on purpose: mode 1 cuts decode tg (~-28% `tg128`), mode 2 adds a full second copy of quantized weights in VRAM. IQ repack (`LLAMA_SM70_IQ_SKINNY`) requires `SKINNY != 0`. | `q4k-skinny.cu`, `iq-skinny.cu`, `sm70-skinny.cu` · `LLAMA_SM70_SKINNY`, `LLAMA_SM70_IQ_SKINNY` |
| **Determinism & debugging aids** | opt-in / off | `LLAMA_NEAR_TIE_EPS` deterministic near-tie tie-break (sampling layer, `temp=0` only); D256 accept/reject probe logging; tensor/KV dump hooks; round/subgraph wall ledger; TP allreduce timer. | `common/sm70-near-tie.h`, `sm70-tp-prof.h`, `step-prof.h` · [§ 6](#env-vars) |

> [!NOTE]
> **Correctness note on determinism vs stock:** custom kernels change floating-point accumulation order relative to stock MMQ / FA (`l2` differences around `1e-4` to `5e-3` depending on quantization, comparable to the spread stock itself shows between MMQ and MMVQ). That is normal float non-associativity, not corruption — but it means greedy `temp=0` generations can occasionally pick a different near-tie token than a stock-dispatch run. Set `GGML_SM70_MMVQ_VOLTA=0 LLAMA_SM70_D256=0` for stock kernel dispatch on the same binary. For concurrent requests whose logit drift comes from batch tiling, `LLAMA_NEAR_TIE_EPS` is an opt-in deterministic sampler guard (it intentionally changes near-tie outcomes; see [§ 6](#env-vars)).

---

<a id="bench"></a>

## 3. Measured performance & reproduction

All numbers in [§ 3](#bench) were measured on the same machine, on **one binary built from commit `a2119d344`** (`version: 1.2.0-dev (build 14020, commit a2119d344)`, MSVC `19.43.34810`, CUDA `12.8`, `-DCMAKE_CUDA_ARCHITECTURES=70`, `GGML_CUDA_FA=ON`, `FA_QUANTS = q4_0-q4_0,q8_0-q8_0,f16-f16,bf16-bf16`). No skinny repack was enabled anywhere in these tables (both `LLAMA_SM70_SKINNY` and `LLAMA_SM70_IQ_SKINNY` were at their default `0`). The extra display GPU listed below is only part of the test-bench inventory — every result was measured on either one V100 or two V100s. **You do not need the same GPU mix on your machine**: single- or multi-V100 setups map directly onto the corresponding columns.

### Test platform & A/B definitions

| Item | Configuration |
|---|---|
| GPUs | 2× **Tesla V100-SXM2-32GB** (SM70, 32,626 MiB each), NVLink NV6 (6 active links at 25.781 GB/s each), **both in TCC mode** |
| Desktop GPU | 1× GeForce RTX 3080 20GB in **WDDM** mode, attached to desktop only — **never used in any benchmark** |
| CPU / OS | Windows 11 26H2, 16 CPU threads available to server (`-t 12 -tb 16` in server runs) |
| P2P / allreduce | `cudaDeviceCanAccessPeer` = 1 in both directions; measured UVA P2P copy bandwidth = **144.87 GB/s** one-way; non-NCCL build → built-in `allreduce.cu` + `allreduce-p2p.cu` |
| CUDA device order (TCC) | `llama-server --list-devices` output on this box: `CUDA0` = V100 #1, `CUDA1` = V100 #2, `CUDA2` = RTX 3080 |
| `CUDA_VISIBLE_DEVICES` in tables | On the test bench: `0` = one V100, `0,1` = both V100s (`GGML_CUDA_P2P=1` set for all TP2 runs). On your machine, substitute the indices printed by your own `--list-devices` |
| **"stock" in tables A1/A2** | **Same binary** run with `LLAMA_SM70_D256=0 GGML_SM70_MMVQ_VOLTA=0` (disables this fork's custom attention and Volta MMVQ paths so they run stock dispatch) |
| **"default / sm70" in tables A1/A2** | **Same binary** run with `LLAMA_SM70_D256=1 GGML_SM70_MMVQ_VOLTA=1` (project defaults) |

Real device listing on the test bench (`./build/bin/llama-server --list-devices`):

```text
Available devices:
  CUDA0: Tesla V100-SXM2-32GB (32626 MiB, 32308 MiB free)
  CUDA1: Tesla V100-SXM2-32GB (32626 MiB, 32308 MiB free)
  CUDA2: NVIDIA GeForce RTX 3080 (20479 MiB, 19271 MiB free)
```

> [!IMPORTANT]
> `CUDA_VISIBLE_DEVICES` uses **CUDA runtime indices**, which are not guaranteed to match `nvidia-smi` indices: driver model (WDDM vs TCC) and the other GPUs installed on the machine both affect CUDA's enumeration order. For instance, on our test bench under TCC the two V100s happened to enumerate as `CUDA0`/`CUDA1`; on a Volta-only machine or a WDDM machine, your V100s may appear at `0`, `1,2`, or another combination. **On any machine, run `./build/bin/llama-server --list-devices` first** and pick the indices that correspond to your V100s.

---

<a id="bench-qwen-bench"></a>

### 3.1 `llama-bench`: Qwen3.8-27B (non-speculative)

Model: `Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf` (`GSQ-RCO IQ3_S` quantization, built-in MTP weights; architecture `qwen35`, 65 blocks, GDN linear attention + `head_dim=256` full-attention layers with 24 Q / 4 KV heads, trained context 262,144). Speculation is not active in `llama-bench`, so `tg` measures plain `nc=1` decode.

#### Table A1 — `q8_0` KV, `-b 4096 -ub 2048`, `-r 3` (tokens/s, mean ± stddev)

| Test | 1× V100 stock (`D256=0, MMVQ=0`) | 1× V100 default (`D256=1, MMVQ=1`) | 2× V100 TP2 stock | 2× V100 TP2 default |
|---|---:|---:|---:|---:|
| `pp512` | 927.5 ± 1.5 | 917.0 ± 3.8 | 1560.9 ± 4.4 | 1566.0 ± 0.6 |
| `pp4096` | 1208.2 ± 1.6 | 1197.6 ± 0.4 | 1992.4 ± 6.0 | 2000.5 ± 3.7 |
| `pp16384` | 1090.5 ± 3.9 | **1107.9 ± 3.2** | 1846.1 ± 3.2 | 1871.1 ± 7.1 |
| `tg128` | 35.62 ± 0.11 | 35.56 ± 0.05 | 50.59 ± 0.09 | 50.53 ± 0.10 |

#### Table A2 — `f16` KV, `-b 8192 -ub 8192`, `-r 2` (tokens/s, mean ± stddev)

| Test | 1× V100 stock | 1× V100 default | 2× V100 TP2 stock | 2× V100 TP2 default |
|---|---:|---:|---:|---:|
| `pp8192` | 1170.8 ± 0.5 | 1182.0 ± 4.7 | 1976.3 ± 1.4 | 1981.1 ± 0.6 |
| `pp32768` | 1002.3 ± 0.1 | **1043.7 ± 0.4 (+4.1%)** | 1694.5 ± 0.5 | **1750.7 ± 0.2 (+3.3%)** |
| `tg64` | 36.21 ± 0.15 | 36.10 ± 0.24 | 51.75 ± 0.02 | 51.65 ± 0.03 |

For completeness, Muse Glimmer 1.5 (`GSQ-RCO IQ3_S`, `head_dim=128`) on 1× V100 with the same `llama-bench` harness, `-ctk q8_0 -ctv q8_0 -b 4096 -ub 2048 -fa 1`, `-r 3`, stock env (`LLAMA_SM70_D256=0 GGML_SM70_MMVQ_VOLTA=0`): `pp512` **886.4 ± 4.5**, `pp4096` **1189.5 ± 11.7**, `pp16384` **1063.2 ± 11.8**, `tg128` **30.04 ± 0.51** tok/s. (`llama-bench`'s back-to-back `tg` loop and `llama-server`'s HTTP chat measurements use different harnesses and contexts — compare within the same harness only.)

#### Reproduce Table A1

```bash
# bash / Git Bash syntax (PowerShell equivalents in section 4)
# Change MODEL and V100 indices to your setup (0 / 0,1 are only the test bench's example values)
MODEL=/path/to/Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf
V100_ONE=0        # CUDA index of one V100 from --list-devices
V100_TWO=0,1      # CUDA indices of two V100s from --list-devices (comma-separated)
BENCH=./build/bin/llama-bench

# 1x V100, stock kernel dispatch
CUDA_VISIBLE_DEVICES=$V100_ONE LLAMA_SM70_D256=0 GGML_SM70_MMVQ_VOLTA=0 \
  $BENCH -m "$MODEL" -ngl 99 -fa 1 -ctk q8_0 -ctv q8_0 -b 4096 -ub 2048 \
  -p 512,4096,16384 -n 128 -r 3 -o json

# 1x V100, default sm70 kernels
CUDA_VISIBLE_DEVICES=$V100_ONE LLAMA_SM70_D256=1 GGML_SM70_MMVQ_VOLTA=1 \
  $BENCH -m "$MODEL" -ngl 99 -fa 1 -ctk q8_0 -ctv q8_0 -b 4096 -ub 2048 \
  -p 512,4096,16384 -n 128 -r 3 -o json

# 2x V100 TP2 (append -sm tensor; for stock control set the LLAMA_/GGML_SM70_ vars to 0)
CUDA_VISIBLE_DEVICES=$V100_TWO GGML_CUDA_P2P=1 LLAMA_SM70_D256=1 GGML_SM70_MMVQ_VOLTA=1 \
  $BENCH -m "$MODEL" -ngl 99 -fa 1 -ctk q8_0 -ctv q8_0 -b 4096 -ub 2048 \
  -p 512,4096,16384 -n 128 -r 3 -sm tensor -o json
```

For Table A2 use `-ctk f16 -ctv f16 -b 8192 -ub 8192 -p 8192,32768 -n 64 -r 2`.

**How to read this honestly:**
- **D256 prefill helps where attention is a large fraction of wall time.** At `pp32768` it adds **+4.1%** on one V100 and **+3.3%** on TP2 consistently across repeats. At 512–16k on this hybrid model it is roughly break-even (within ±1%), partly because GDN layers are a large share of layers and currently run upstream's non-MMA path on Volta (see [§ 5](#limits)).
- **Plain `tg` (`nc=1`) is intentionally identical** between stock and default (`35.6` vs `35.6`, `50.6` vs `50.5`): `GGML_SM70_MMVQ_VOLTA` only touches `nc >= 2` verify batches and `LLAMA_SM70_D256_DECODE` is off by default.
- **2× V100 TP2 is the biggest throughput lever.** TP2 (`-sm tensor` over NVLink P2P) lifts 32k prefill from 1043.7 to **1750.7 t/s (+67.7%)** and non-spec decode by **~+43%** over 1× V100. Decode does not double because per-token tensor-parallel allreduce latency, GQA KV-head splitting (4 KV heads) and single-stream weight streaming all scale sub-linearly.

---

<a id="bench-qwen-mtp"></a>

### 3.2 `llama-server`: Qwen3.8-27B real chat (built-in MTP)

This is the recommended way to run Qwen3.8-27B on V100s: MTP (`--spec-type draft-mtp`) uses MTP layers embedded in the GGUF (no second draft model needed) and **works on both 1× V100 and 2× V100 TP2**.

**Measurement protocol:** OpenAI-compatible `POST /v1/chat/completions`, `temperature: 0`, `max_tokens: 256`, `cache_prompt: false`, server launched with `--reasoning-effort low --temp 0`, 3 runs per prompt averaged, `timings.predicted_per_second` read from server responses. Two non-repetitive user prompts (in Chinese; translate or use your own workload to re-test — chat acceptance is content-dependent):

- **Code prompt (`code`):** `请用 Python 实现一个 LRU 缓存类（支持 get 和 put，要求 O(1) 复杂度），并附带一个简单使用示例。` *(Implement an O(1) LRU cache class in Python with get/put and a simple usage example.)*
- **Prose prompt (`prose`):** `请写一段 250 字左右的短文，描写秋日傍晚山间古镇的景色与氛围，语言细腻自然。` *(Write a ~250-character prose passage about an ancient mountain town on an autumn evening.)*

| Configuration | `code` tg (t/s) | `code` vs 1× non-spec | `prose` tg (t/s) | `prose` vs 1× non-spec |
|---|---:|---:|---:|---:|
| 1× V100, non-spec (`--spec-type none`) | 35.59 | 1.00× | 35.60 | 1.00× |
| 2× V100 TP2, non-spec (`-sm tensor`, `--spec-type none`) | 50.19 | 1.41× (+41.0%) | 50.19 | 1.41× (+41.0%) |
| **1× V100, MTP `n_max=3`** (defaults, `D256_DECODE=0`) | **67.34** | **1.89× (+89.2%)** | **62.40** | **1.75× (+75.3%)** |
| **2× V100 TP2, MTP `n_max=3`** (`-sm tensor`, defaults) | **87.29** | **2.45× (+145.3%)** | **79.39** | **2.23× (+123.1%)** |
| Ref: 1× V100, MTP `n_max=3` + `LLAMA_SM70_D256_DECODE=1` | 67.42 | 1.89× | 62.46 | 1.75× |
| Ref: 2× V100 TP2, MTP `n_max=3` + `LLAMA_SM70_D256_DECODE=1` | 87.38 | 2.45× | 79.60 | 2.23× |

Notes from this data:
- **What MTP adds on the same hardware:** on 1× V100, MTP `n_max=3` adds **+89.2% / +75.3%** over non-spec; on 2× V100 TP2 it adds **+73.9% / +58.2%** over TP2 non-spec (50.19 → 87.29, 50.19 → 79.39).
- **What TP2 adds on top of 1× MTP:** +29.6% (`code`) / +27.2% (`prose`) over 1× MTP.
- **`LLAMA_SM70_D256_DECODE=1` is a wash on this workload** (67.42 vs 67.34 and 87.38 vs 87.29 — within 0.15%), which is why it stays default `0`.

#### Reproduce (Windows PowerShell)

Run one block at a time (each starts a server on port `8080`; stop it before starting the next). Set the three variables at the top of the block to your local model path and your V100 CUDA indices (query them with `llama-server --list-devices`).

```powershell
# --- 2x V100 TP2 + MTP n_max=3 (top throughput config on 2 V100s) ---
$MODEL = "C:\path\to\Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf"  # <-- change to your model path
$V100_ONE = "0"      # <-- CUDA index of one V100 (from --list-devices)
$V100_TWO = "0,1"    # <-- CUDA indices of two V100s, comma-separated

$env:CUDA_VISIBLE_DEVICES = $V100_TWO
$env:GGML_CUDA_P2P = "1"          # presence enables P2P; remove variable to disable
$env:LLAMA_SM70_D256 = "1"
$env:GGML_SM70_MMVQ_VOLTA = "1"
# LLAMA_SM70_SKINNY and LLAMA_SM70_IQ_SKINNY stay unset (default 0)

.\build\bin\llama-server.exe `
  -m $MODEL `
  -sm tensor -ngl 99 -fit off -c 32768 -b 4096 -ub 2048 `
  -fa on -ctk q8_0 -ctv q8_0 -np 1 `
  --spec-type draft-mtp --spec-draft-n-max 3 `
  --reasoning-effort low --temp 0 -t 12 -tb 16 `
  --host 127.0.0.1 --port 8080
```

For **1× V100**: replace `$env:CUDA_VISIBLE_DEVICES = $V100_TWO` with `$env:CUDA_VISIBLE_DEVICES = $V100_ONE`, run `Remove-Item Env:GGML_CUDA_P2P -ErrorAction SilentlyContinue`, and remove `-sm tensor`. For **non-spec**: replace `--spec-type draft-mtp --spec-draft-n-max 3` with `--spec-type none`.

Then send the chat requests from a second terminal:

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

### 3.3 `llama-server`: Muse Glimmer 1.5 + DFlash on one V100

Model files (put both in the same folder, or pass their full paths):
- Target: `Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S.gguf` (`muse-glimmer` arch, 52 layers, `head_dim=128`, trained context 1,048,576; uses Volta `mma_f16` tensor-core FA with `-fa on`, D256 cleanly declines)
- Draft: `dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` (official DFlash draft, `Q4_K_M`, ~1.88 GB)
- Spec flags: `--spec-type draft-dflash --spec-draft-model <draft.gguf> --spec-draft-n-max <N>`

> [!WARNING]
> **DFlash + `-sm tensor` (TP2) does not work yet** (asserts in `ggml-backend-meta.cpp`, see [§ 5](#limits)). All Glimmer DFlash numbers below are on **1× V100**.

Non-speculative Glimmer reference (server args `-ngl 99 -fit off -c 32768 -b 4096 -ub 2048 -fa on -ctk q8_0 -ctv q8_0 -np 1 -t 12 -tb 16` plus `--spec-type none`; TP2 adds `-sm tensor` and `GGML_CUDA_P2P=1`), measured on the same build:
- `/completion` with `n_predict=256`, `temperature=0` (2-run averages; `Scheduler` Python completion prompt / non-repetitive suspense-story continuation prompt): **1× V100 35.64 / 35.78 t/s**, **2× V100 TP2 (`-sm tensor`) 53.05 / 53.10 t/s** — TP2 non-spec works fine on Glimmer and gives **+48.9% / +48.4%** over one V100.
- `/v1/chat/completions` non-spec on the LRU-code / autumn-prose chat prompts of [§ 3.2](#bench-qwen-mtp) (3-run averages): **1× V100 36.35 / 36.29 t/s** (baseline row of the table in 3.3b).

#### 3.3a Pure code completion (`/completion`, non-thinking)

Measurement protocol: fixed non-repetitive Python `TTLCache` completion prompt (shown in `<details>` below), `/completion` with `n_predict=256`, `temperature=0`, `cache_prompt=false`, `n_max=6`, **4 runs averaged**, `GGML_SM70_MMVQ_VOLTA` toggled on the exact same server args (`-ngl 99 -fit off -c 32768 -b 4096 -ub 2048 -fa on -ctk q8_0 -ctv q8_0 -np 1`).

| `GGML_SM70_MMVQ_VOLTA` | tg (t/s, 4-run avg) | mean draft len (`ml`) | Relative |
|---|---:|---:|---:|
| `0` (stock MMVQ/MMQ dispatch) | 88.82 | 5.80 | baseline |
| **`1` (default: Volta MMVQ + 101-rule ext table)** | **99.35** | **6.07** | **+11.9%** |

- **Isolation vs end-to-end credit (honest breakdown):** in controlled, same-run interleaved microbenchmarks of the **101 selected `(type, nc, K, M)` rules** against stock dispatch (`ggml_cuda_mul_mat_vec_q_volta` vs stock kernel dispatch), **every rule won**, with per-kernel speedups from **1.034× (+3.4%) to 1.643× (+64.3%)**, **median 1.151× (+15.1%)**, and all 63 kernel instantiations at **0 stack bytes (`STACK:0`)**. Maximum relative L2 error across the 101 shapes was `4.88e-3` (matching stock's own Q2_K MMQ-vs-MMVQ rounding spread; non-Q2_K shapes ~`1.8e-4`).
- In the E2E run above, turning Volta MMVQ on also slightly shifted one near-tie greedy position (`mean len` 5.80 → 6.07), so the +11.9% E2E figure combines per-pass kernel gains with slightly different draft acceptance on that sample.
- Compared with non-speculative single-card V100 decode (~**35.6–36.4 t/s** across `/completion` and chat runs), `99.35 t/s` is about **2.8×** base-model decode on structured code completion.

<details>
<summary>Exact Python prompt & reproduction script for 3.3a</summary>

```python
import json, os, subprocess, time, urllib.request

# Adjust paths below to your local binary and model files:
EXE = r"./build/bin/llama-server.exe"   # Linux: "./build/bin/llama-server"
GSQ_M = r"C:\path\to\Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S.gguf"
GSQ_D = r"C:\path\to\dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf"
V100_DEV = "0"                          # CUDA index of your V100 (from --list-devices)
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

#### 3.3b Real chat with thinking (`/v1/chat/completions`)

Same chat protocol and prompts as [§ 3.2](#bench-qwen-mtp) (`--reasoning-effort low`, `temp=0`, `max_tokens=256`, 3-run averages), all with `GGML_SM70_MMVQ_VOLTA=1` (default) except the last row:

| `--spec-draft-n-max` (`n_max`) | `code` tg (t/s) | `code` vs non-spec | `prose` tg (t/s) | `prose` vs non-spec | Observed behavior |
|---:|---:|---:|---:|---:|---|
| off (`--spec-type none`) | 36.35 | 1.00× | 36.29 | 1.00× | baseline |
| **2** | **64.89** | **+78.5%** | **42.30** | **+16.6%** | **Best chat sweet spot** |
| 3 | 57.32 | +57.7% | 34.12 | −6.0% | prose starts regressing |
| 4 | 60.04 | +65.1% | 30.90 | −14.8% | wide verify wasted on thinking |
| 6 (Volta MMVQ ON, default) | 53.49 | +47.2% | **26.84** | **−26.1%** | thinking segments `ml ≈ 1.61` |
| 6 (Volta MMVQ OFF, `=0`) | 49.32 | +35.7% | 25.13 | −30.8% | Volta MMVQ still helps verify passes |

> [!TIP]
> **Why does chat want small `n_max` while pure code completion wants `n_max=6`?**
> Even with `--reasoning-effort low`, Glimmer still emits a thinking segment, and draft tokens inside that thinking segment diverge rapidly (`mean len ≈ 1.5–1.6`). A draft pass with `n_max=6` proposes 6 tokens, most of which get rejected in thinking segments, while the target pays to verify `nc = 7` columns. Code blocks and repetitive syntax accept much longer drafts (`ml ≈ 5.8–6.1`), so `n_max=6` shines in non-thinking code completion but hurts prose chat.
>
> **Recommendation:** for Glimmer chat with reasoning, use **`--spec-draft-n-max 2`** (`+78.5%` code, `+16.6%` prose in our test, no negative case). For pure non-thinking code completion / editing, use **`--spec-draft-n-max 6`** (~99 t/s on 1× V100).

> [!WARNING]
> **Beware prompt-repetition pollution when benchmarking speculative decoding.** If your test prompt contains repeated boilerplate or pastes the same paragraph twice, the draft model can copy straight from context: we observed apparent `mean len` of **12.75–14.94** and **130–153 t/s** on repeated text that collapsed to **3.3–5.4** on genuine non-repetitive prose. Always check `mean len` in server logs (`-lv 4`) alongside tok/s, and benchmark on fresh, non-templated prompts.

---

<a id="quick-start"></a>

## 4. Quick start

### 4.1 Build (Windows, CUDA 12.x, MSVC 2022)

```powershell
cmake -B build -G Ninja -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=70
cmake --build build --target llama-server llama-bench -j
```

Notes:
- **Pass `-DCMAKE_CUDA_ARCHITECTURES=70` explicitly** when building for Tesla V100s: it compiles device code only for SM 7.0 instead of generating fatbin targets for other GPU architectures you won't run on (faster builds, smaller binaries). CMake's Volta-specific build rules — such as the SM70 GDN chunked-prefill object target (`gdn-chunk-sm70.cu`) — also check for `70` in `CMAKE_CUDA_ARCHITECTURES` (see [§ 5](#limits) for that GDN target's current hook status).
- The command above uses `-G Ninja` (single-config generator), so binaries land in `build/bin/`. If you omit `-G Ninja` and use CMake's default Visual Studio multi-config generator on Windows, binaries go to `build/bin/Release/` — use `./build/bin/Release/llama-server.exe` in the run commands below.
- `llama-bench` links ggml statically — rebuild `--target llama-bench` explicitly when testing commits, otherwise an old `llama-bench.exe` can silently report stale results.
- Linux builds work the same way (`cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=70 && cmake --build build -j`); remember that **WSL2 cannot do NVLink P2P between V100s** (GPU-PV limitation) — use native Linux or native Windows TCC for NVLink TP2.

### 4.2 Check your devices before launching

```powershell
nvidia-smi --query-gpu=index,name,memory.used,driver_model.current --format=csv
.\build\bin\llama-server.exe --list-devices
```

`CUDA_VISIBLE_DEVICES` uses the **CUDA indices** printed by the second command above, which do not always match `nvidia-smi` indices (driver mode WDDM/TCC and whether other GPUs are installed both affect CUDA ordering). As an example, on our test bench `nvidia-smi` lists the desktop card first and the two TCC V100s after it, yet CUDA enumerates the two V100s as `CUDA0`/`CUDA1`. On a Volta-only machine, or a WDDM machine where a display GPU is `CUDA0`, your V100s may instead be `CUDA0` or `CUDA1,CUDA2`. Always set the variables below according to the V100 entries in your own `Available devices:` output.

### 4.3 Ready-to-run presets

| Preset | Hardware | Key settings |
|---|---|---|
| **Qwen3.8-27B MTP chat (fastest single-user chat)** | 1× or 2× V100 | `-fa on -ctk q8_0 -ctv q8_0 -fit off -c 32768 -b 4096 -ub 2048 --spec-type draft-mtp --spec-draft-n-max 3 --reasoning-effort low`, TP2 adds `-sm tensor` + `GGML_CUDA_P2P` set + `CUDA_VISIBLE_DEVICES` covering both V100s |
| **Qwen3.8-27B long-context non-spec / batch** | 2× V100 TP2 | Same minus `--spec-type` (or `--spec-type none`), TP2 gives ~1,750 t/s prefill at 32k (`f16` KV, `-b 8192 -ub 8192`) |
| **Muse Glimmer chat (with thinking)** | 1× V100 | `--spec-type draft-dflash --spec-draft-model <dflash.gguf> --spec-draft-n-max 2 -fa on -ctk q8_0 -ctv q8_0 --reasoning-effort low` |
| **Muse Glimmer code completion / FIM-style** | 1× V100 | Same with `--spec-draft-n-max 6`, non-thinking `/completion` prompt |
| **VRAM-tight KV at very long context** | 1× or 2× V100 | Add `-ctk q4_0 -ctv q4_0` and consider `LLAMA_SM70_D256_Q4_DIRECT=1` (only for `head_dim=256` models; saves the f16 mirror, slightly slower prefill) |

Everything not matching a custom kernel's exact eligibility check (wrong `head_dim`, `f32` KV, `nc=1`, non-causal/missing mask, unsupported GQA ratio, etc.) **falls back automatically to upstream kernels**.

---

<a id="limits"></a>

## 5. Known limits & pitfalls (verified)

Every item in this table was re-checked in code or reproduced on this machine during the December 2026 pass:

| Setup / knob | Verified result | What to do instead |
|---|---|---|
| `--spec-type draft-dflash` (or `draft-dflash2`) **with** `-sm tensor` | **Crashes at startup** (`0xC0000409` / exit code 3221226505): `ggml-backend-meta.cpp:589: GGML_ASSERT(src_ss[0].axis != GGML_BACKEND_SPLIT_AXIS_0) failed` | Use `draft-dflash` on **1× V100**, or use `-sm tensor` with `draft-mtp` (Qwen) / non-spec (`--spec-type none`) |
| `GGML_CUDA_P2P=0` | **Still enables P2P!** `ggml-cuda.cu` checks `getenv("GGML_CUDA_P2P") != nullptr` — presence only, value ignored | To disable P2P, **unset the variable entirely** (`Remove-Item Env:GGML_CUDA_P2P` in PowerShell, `unset GGML_CUDA_P2P` in bash) |
| Setting `GGML_CUDA_ALLREDUCE=auto` explicitly | Current `ggml-cuda.cu` **does not recognize `"auto"`**: logs `unknown GGML_CUDA_ALLREDUCE value` and calls `init_none` (**allreduce disabled**) | For built-in P2P allreduce on TP2, **leave the variable unset** (Windows defaults to `internal`) or explicitly set `GGML_CUDA_ALLREDUCE=internal` (`none` turns off collectives — troubleshooting only) |
| WSL2 / Windows GPU-PV with 2× V100 | V100s cannot see NVLink P2P under WSL2 GPU paravirtualization | Run TP2 natively on Windows (TCC) or native Linux |
| Repeating `--spec-type` multiple times on one command line | `arg.cpp` **appends** speculative types; conflicting types then fail with e.g. `draft-dflash, draft-dflash2, draft-dspark and draft-lilicorr cannot be combined` | Pass `--spec-type` **once** (`--spec-type none` to force off). Note GUI's single `--spec-type` field avoids this |
| V100 in WDDM mode + P2P | Peer access over NVLink typically unavailable under WDDM; old WDDM numbers in archived docs used different topology | Switch Teslas to TCC (admin `nvidia-smi -i <idx> -dm 1` + reboot; display cannot be attached to a TCC card), then re-check `--list-devices` |
| `-fit` auto on TP2 / large context | Fit-mode heuristics can offload layers to CPU unexpectedly | Use `-fit off` with explicit `-c` when sizing tensor-parallel runs manually |
| `LLAMA_SM70_SKINNY=1` / `2` or `LLAMA_SM70_IQ_SKINNY=1` | Default `0` is deliberate (locked-clock A/B notes in `q4k-skinny.cu`): mode 1 `+10% pp512` but `-28% tg128`; mode 2 `+9%` prefill for `M > 64` with unchanged decode, **but keeps a full second copy of quantized weights in VRAM** (`IQ_SKINNY` adds further side-buffer VRAM and only runs when `SKINNY != 0`) | Leave at `0` unless you have proven your workload is prefill-bound and has VRAM headroom to spare. `SKINNY` k-quant family covers `Q2_K`–`Q6_K`, not `Q8_0` |
| `LLAMA_SM70_D256_Q4_DIRECT=1` / `Q8_DIRECT=1` | Trades prefill speed (~4% `q4`, ~9% `q8`) to eliminate the f16 KV mirror. Also note D256 decode (`LLAMA_SM70_D256_DECODE`) accepts `f16`/`q4_0` KV, not `q8_0` | Keep `0` unless KV mirror VRAM is what stops you from fitting context |
| `-kvu` + `-np > 1` with `LLAMA_SM70_D256_MULTI_SEQ=0` (or any value ≠ `1`) | `server.cpp` detects a shared unified pool whose causality cannot be expressed by position-only kernels, and **forces `LLAMA_SM70_D256=0`** for the whole process | Leave `MULTI_SEQ` unset and let the server set it to `1`, or run without `-kvu` if you need position-based paths |
| Greedy `temp=0` output differs between custom and stock runs | Expected when near-tie logits (`~0.1–0.2 nat` drift under different batching/tiling) are crossed by float rounding differences (`l2` ~1e-4..5e-3) | Use `LLAMA_SM70_D256=0 GGML_SM70_MMVQ_VOLTA=0` for stock-dispatch A/B; see `LLAMA_NEAR_TIE_EPS` below for batch-drift tie-breaking |
| GDN linear-attention speed on Volta (`qwen35` models) | **Audit finding (Dec 2026):** our old TileLang GDN chunked-prefill port (`gdn-chunk-sm70.cu`, added in `506bc9506`) is still compiled and linked when `70` is in `CMAKE_CUDA_ARCHITECTURES`, **but its call hook in `gated_delta_net.cu` was dropped during upstream merge `4c634bf01`** (`Merge upstream/master (ce94c097b)`). Upstream's newer `gated-delta-net-mma.cu` explicitly whitelists Ampere/Ada/Blackwell (`ampere_mma_available` + arch list) and **excludes Volta**. So GDN layers currently run upstream's CUDA-core `gated_delta_net_cuda` path on V100. | Old env vars `LLAMA_SM70_GDN_PROLOGUE` and `LLAMA_SM70_GDN_CHUNK` **no longer exist** and are removed from this README. Reconnecting/re-baselining a Volta GDN chunked prefill hook on top of current upstream GDN is a real open optimization target |

---

<a id="env-vars"></a>

## 6. Environment variables

Defaults below are taken directly from current source files and match the GUI environment catalog (`tools/sm70gui/sm70_env.json`, audited against the same source). Where code default behavior is "derived by llama-server" or "variable unset", the GUI catalog also uses an empty default string (meaning the GUI does not export that variable and lets the server/code take its default branch).

### Attention — D256 family

| Variable | Default (code) | Effect |
|---|:---:|---|
| `LLAMA_SM70_D256` | `1` | Master switch for built-in D256 attention (code disables on `e[0] == '0'`): `0` routes built-in D256 prefill (and D256 TC decode) to stock FA. It does not disable Volta MMVQ or fast dequant (set `GGML_SM70_MMVQ_VOLTA=0` too for full stock-kernel A/B) and does not turn off explicitly selected 1Cat engines (next row) |
| `LLAMA_SM70_D256_ENGINE` | *(empty)* | Prefill engine selector: empty = built-in Split-D D256; `1cat-bm96` (or alias `1cat`) = 1CatRT BM96/BN32 engine (`q_len>=256`); `1cat-v37` = 1CatRT v37 128×128 Split-KV engine (`q_len>=64`, `kv_len>=512` and `q_len×GQA>=256`). Both use staged f16 KV mirror and require `head_dim=256` etc., and are gated by this switch independently of `LLAMA_SM70_D256` — checked before D256 in `fattn.cu`, so `LLAMA_SM70_D256=0` does not turn them off |
| `LLAMA_SM70_D256_DECODE` | `0` | Enable D256 tensor-core decode for eligible verify batches (`w >= 2`, GQA 6 or 8, KV `f16`/`q4_0`, `head_dim=256`). `w=1` stays stock |
| `LLAMA_SM70_D256_DEC_WMAX` | server-derived | When unset, `tools/server/server.cpp` sets it to `min(n_parallel * (1 + draft_n_max), 8)` (or `1` when spec is off, so `w>=2` won't route unless width fits; with `-np 1` and `n_max=3` → `4`). Read directly in backend standalone, fallback default is `8`. `wmax <= 0` means no ceiling. Only matters when `LLAMA_SM70_D256_DECODE=1` |
| `LLAMA_SM70_D256_Q4_DIRECT` | `0` | Prefill reads `q4_0` KV blocks in-kernel (no staged f16 mirror); trades ~4% prefill speed for mirror VRAM |
| `LLAMA_SM70_D256_Q8_DIRECT` | `0` | Same for `q8_0` KV (rounding bit-identical to staged mirror); ~9% slower prefill on tested shapes |
| `LLAMA_SM70_D256_DEC_Q4` | `0` | In-kernel `q4_0` direct loads in the D256 decode kernel (independent of prefill `Q4_DIRECT`) |
| `LLAMA_SM70_D256_SPLITS` | `0` | D256 TC decode KV-split cap override (only active when `LLAMA_SM70_D256_DECODE=1` and the decode path is eligible): `0` (default) adapts via `clamp(kv_len / 920, 1, 48)`; values `>0` replace the cap with `min(value, 256)` (split count floor 1) |
| `LLAMA_SM70_SPLITKV3_MIN_KV` | `2048` | Minimum `kv_len` for 3-way SplitKV3 prefill splitting (`0` disables SplitKV3) |
| `LLAMA_SM70_D256_MULTI_SEQ` | *(server-managed)* | Unified-KV multi-slot hint. Empty → server sets `1` when `kv_unified && n_parallel > 1` (activates mask-driven path on eligible f16-mask nodes). User-set value is respected; any value other than `1` under `-kvu -np>1` makes server force `LLAMA_SM70_D256=0` |
| `LLAMA_NEAR_TIE_EPS` | `0` (off) | Deterministic near-tie resolution in `common/sampling.cpp` (`common/sm70-near-tie.h`), in nats. When `> 0` and `temp == 0` and `n_probs == 0`, candidates within `eps` of the top logit are tied and the **smallest token id** wins. Useful when concurrent requests suffer ~0.2 nat batch-tiling drift (`0.25` was a measured reference point); changes output vs stock argmax on close calls |

### GEMM, dequant & weight layouts

| Variable | Default (code) | Effect |
|---|:---:|---|
| `GGML_SM70_MMVQ_VOLTA` | `1` | Enables Volta multi-column shared-decode MMVQ (`nc >= 2`) for base shapes + 101-rule `VOLTA_EXT_RULES` table. `0` = stock MMVQ/MMQ dispatch (clean A/B switch) |
| `LLAMA_SM70_DEQUANT_FAST` | `1` | SM70 fast dequant kernels for `iq3_s` / `iq3_xxs` / `iq4_xs` (bit-identical to stock). `0` = stock dequant |
| `LLAMA_SM70_SKINNY` | `0` | K-quant repack (`Q2_K`..`Q6_K`): `0` off; `1` legacy in-place repack everywhere (+~10% `pp512`, −28% `tg128` per code note); `2` (any other non-0/1 value also maps to 2) side-buffer repack for `M > 64` (full second quantized weight copy in VRAM). Also gates `IQ_SKINNY` |
| `LLAMA_SM70_IQ_SKINNY` | `0` | Also repack supported IQ types into side buffers (+2–3% prefill, +7.3% side-buffer VRAM per catalog notes). Only does anything when `LLAMA_SM70_SKINNY != 0` and the model contains `IQ3_S`/`IQ3_XXS`/`IQ2_XS`/`IQ2_S` tensors |

### Multi-GPU / TP2 / P2P (built-in CUDA allreduce on non-NCCL builds)

| Variable | Default (code) | Effect |
|---|:---:|---|
| `GGML_CUDA_P2P` | unset (off) | **Presence-only** switch (`getenv != nullptr`): enables `cudaDeviceEnablePeerAccess` for peer GPUs. Set to `1` on TCC NVLink setups (**any value including `'0'` or even an empty string enables it**); **unset entirely to turn off** |
| `GGML_CUDA_ALLREDUCE` | unset = platform default | **Leave unset**: Linux uses NCCL; non-Linux (e.g. Windows) uses the built-in `internal` allreduce (`allreduce.cu` / `allreduce-p2p.cu`). So on Windows you don't need to set it at all. Recognized explicit strings are only `nccl`, `internal`, `none`; **any other string (including `auto` shown in the GUI catalog) prints an `unknown GGML_CUDA_ALLREDUCE value` warning and falls back to `none` — disabling allreduce**, which breaks TP2 |
| `GGML_CUDA_P2P_ALLGATHER` | `1` | Enables P2P allgather path when peer access is available (`0` falls back) |
| `GGML_CUDA_P2P_AR_MAX_BYTES` | `184549376` (176 MiB) | Message-size ceiling for single-shot P2P allreduce (fork raised from 1 MiB to cover prefill `[n_embd × ub]` partials); `0` disables one-shot path |
| `GGML_CUDA_P2P_AR_NBLOCKS` | `80` | Block count for P2P allreduce (default 1 per SM on V100). Blocks synchronize across ranks by block index and must all be co-resident, so init **clamps this to `[1, min SM count across devices]`** with a warning if out of range |
| `GGML_CUDA_P2P_AR_LL_MAX_BYTES` | `131072` (128 KiB) | Byte ceiling for the low-latency P2P allreduce path |
| `GGML_CUDA_P2P_AR_LL_PAYLOAD` | `0` (f32 payload) | Low-latency link payload format: literal string `f16` or `bf16` enables 16-bit link payloads (halves link bytes, rounds partial sums — opt-in, changes results); any other value (`0`, `1`, unset) = default f32 |
| `CUDA_VISIBLE_DEVICES` | *(system)* | Selects and orders CUDA devices by **CUDA runtime index** (may differ from `nvidia-smi` index depending on driver mode and installed GPU mix). Use `--list-devices` to confirm |

### Debug & profiling (only `D256_DEBUG` prints a small bounded summary by default; everything else is off)

| Variable | Default | Effect |
|---|:---:|---|
| `LLAMA_SM70_D256_DEBUG` | unset = `1` (summary) | Controls D256 `ACCEPT`/`REJECT` probe lines on stderr: **unset** = summary mode (prints at most 5 `real` + 20 `ph` lines then goes quiet — this is what produces `[sm70-d256] ph#` lines in logs by default); **`0`** (or any integer `<= 0`) = completely silent; any integer `> 0` (`1` and `2` both land here) = verbose mode printing **every probe call with no cap** (very chatty — reset to `0` or unset after debugging) |
| `LLAMA_SM70_IQ_PARITY` | unset | Non-null enables side-buffer vs stock dequant parity check on first repack (prints `nbad`) |
| `LLAMA_SM70_SKINNY_DEBUG_STOCK` | `0` | `1` forces IQ types onto stock path; `2` forces k-quant types onto stock path |
| `LLAMA_SM70_STEP_PROF` | `0` | Per-round / per-subgraph wall-clock ledger (`ggml-step-prof.h`, `sm70-ctx-prof.h`) |
| `LLAMA_SM70_TP_TIMING` | unset | **Presence-only** (setting `0` still enables it): prints accumulated TP allreduce wall time (forces a sync per pass — measurement overhead; unset to turn off) |
| `LLAMA_SM70_KV_OCC` | unset | **Presence-only** (setting `0` still enables it): prints per-ubatch KV pool occupancy stats (`src/sm70-kv-occ.h`; unset to turn off) |
| `SM70_DUMP` / `SM70_DUMP_KV` / `SM70_DUMP_MAX` | unset / unset / `4096` | Dumps attention outputs / D256 K-Q-V inputs to the given file path for offline diffing (`verify/dump_*.sh` tooling) |

---

<a id="gui"></a>

## 7. Windows GUI (`sm70gui`)

A ready-to-run launcher with a built-in web UI **ships in the repository** at `tools\sm70gui\sm70gui.exe` — **no Python installation or packaging needed** on the target machine (Windows WebView2 runtime is used for its native window). Full manual: [`tools/sm70gui/README.md`](tools/sm70gui/README.md).

- **Standalone window & tray:** double-click to open its own WebView2 window (`http://127.0.0.1:8199/` by default; it never opens browser tabs on its own). Closing the window minimizes to the system tray by default (configurable in **About → Settings**); **Quit** in the tray stops both the launcher and the `llama-server` it spawned.
- **CLI flags:** `--gui-port <port>` (default `8199`), `--no-browser` (headless server only, no window), `--autostart` (load the saved model immediately), `--no-autostart`, `--server-exe <path\to\llama-server.exe>` (otherwise it searches next to itself, `./bin`, then `<repo>\build\bin`), `--config <path>`.
- **Loopback-only security:** the GUI panel binds `127.0.0.1` and rejects HTTP requests whose `Host` header is not loopback (`127.0.0.1`, `localhost`, `[::1]`) with **HTTP 403** — it is designed for local use, not as a public web server. The child `llama-server`'s `--host` is `127.0.0.1` by default and is exposed as a `host` field in Launch settings (`sm70_config.py`); the launcher also passes `--metrics --slots` to `llama-server` for its Monitor tab.
- **Single shared config on the PC:** chat/sampler/API key/theme/language live in `sm70gui-ui.json`, launch parameters in `sm70gui-config.json` (plus named profiles in `sm70gui-profiles/`), all beside `llama-server.exe` (or at `--config` / `SM70GUI_CONFIG`). The app window and a regular browser on the same address share one state. Settings auto-save 500 ms after typing stops.
- **Launch tab basics:** local `.gguf` (`-m`) or `user/repo[:quant]` (`-hf`), optional `--mmproj`, draft model path (`--spec-draft-model`), device checkboxes for **SM70 cards only** (`CUDA_VISIBLE_DEVICES` built in CUDA order, not `nvidia-smi` order), core server flags, extra free-text args, and a categorized environment-variable table sourced from `sm70_config.py` + `sm70_env.json` with bilingual descriptions. Common variables are shown directly; TP2/upstream/debug knobs sit in a collapsed **Advanced** section. Invalid combinations (e.g. `IQ_SKINNY` without IQ tensors) are flagged with a reason, and the command preview exports the exact environment the launcher will run.
- **Logs & troubleshooting:** launcher log at `%TEMP%\sm70gui-launcher.log`, child `llama-server` log at `%TEMP%\sm70gui-server.log`. A second double-click raises the existing window instead of spawning a duplicate instance.
- **For maintainers:** after editing `tools/sm70gui/` or `tools/webui/`, run `tools\sm70gui\build_exe.bat` (PyInstaller). It refreshes `tools/sm70gui/sm70gui.exe` (tracked in git so clones get it prebuilt) and `build\bin\sm70gui.exe` when `llama-server.exe` exists there.

---

<a id="archives"></a>

## 8. Verification, archives & deep dives

> Historical records notice: `verify/`, `bench/` and `docs/sm70-*.md` contain self-contained harnesses, workloads and detailed engineering post-mortems written between August and November 2026. Pass counts and profiles quoted inside them (e.g. `23/23` harness cases, 174k prefill profiles, GDN prologue fusion tests) are **records of the specific builds and baselines on their commit dates** — they were **not** re-run for this README rewrite. Some knobs described in older docs (such as the GDN prologue env vars) have since been removed or disconnected by upstream merges, as noted in [§ 5](#limits). Root-level `sm70-hook.patch` is a preserved v1.0 pipeline-validation patch (historical artifact; **do not** apply it to this branch — the code is already in the tree).

<a id="verify-tools"></a>

### 8.1 Self-contained verification & diagnostic tooling (`verify/`)

All standalone CUDA harnesses compile directly with `nvcc -arch=sm_70` on the target box; shell wrappers assume `bash` (Git Bash on Windows or Linux).

| Path in [`verify/`](verify/) | Purpose |
|---|---|
| `sm70_verify.cu`, `run.sh`, `run.ps1` | D256 kernel harness against a CPU f32 reference (dense / f32-out / spiky / position-major K,V / SplitKV3 edge / q4-direct cases; source-md5 pinning in historical runs) |
| `sm70_verify_maskmd.cu`, `run_maskmd.ps1`, `run_p2_gates.sh` | Mask-driven D256 unified-pool harness vs CPU f32 reference (contiguous multi-slot, holes, interleaved, tail tile, empty rows, bounds kernel) |
| `kvu_gate.py` | End-to-end `-kvu -np N` gate comparing `LLAMA_SM70_D256=1` vs `=0` and a run-twice control to measure scheduling drift baseline |
| `sm70_dequant_parity.cu` | Real-launch dequant parity gate (error-checked launches, poisoned output buffers, finite fp16 scale check — designed to fail on old OOB-LUT bugs) |
| `sm70_attn_micro.cu` | Standalone D256 prefill microbenchmark at production geometry (SplitKV3 / q4-direct / dense selectable, naive reference check) |
| `sm70_mma_peak.cu` | Bare `mma.sync` throughput probe vs number of independent accumulator chains per warp (the ceiling study's root evidence) |
| `sm70_gemm_micro.cu` | cuBLAS vs dequant-then-cuBLAS comparison on production GEMM shapes |
| `sm70_gdn_prologue_bitexact.cu`, `sm70_gdn_prologue_microtest.cu` | Historical bit-exactness and microtest harnesses for the archived GDN l2norm-prologue fusion study (see note above on current GDN hook status) |
| `logit_ab_fixed.sh`, `logit_q4direct.sh`, `q4_ab.sh`, `q4_ab_176k.sh`, `perf_ab.sh`, `perf_ab_176k.sh`, `text_sanity.py` | End-to-end logit A/B, quant A/B, throughput and text sanity scripts |
| `ablate.py` | Generates timing-only kernel variants (disabling individual inner-loop stages via `if (false)`) without editing production headers |
| `sm70_layer_diff.py`, `sm70_variant_scan.py`, `sm70_repro.py`, `dump_*.sh` | Three-way blame / variant-scan toolkit that found the 8/23 stride bug |

[`bench/`](bench/) holds standard long-context workloads (`prompt_46k.txt`, `prompt_176k.txt`), historical October 26 CSV sweeps (`perf-2026-10-26-1gpu.csv`, `perf-2026-10-26-tp2.csv` — **historical data, not the Dec numbers above**), and `plot_sm70_perf.py` + `shot_chart.bat` (dependency-free HTML/SVG chart generator). Root images `sm70-attn-perf*.png` are those October charts and are intentionally no longer embedded at the top of this README.

Design and post-mortem docs (all in `docs/`):
- [`docs/sm70-attn-d256-prefill-limit.md`](docs/sm70-attn-d256-prefill-limit.md) — D256 prefill ceiling & accumulator-chain analysis
- [`docs/sm70-kvu-mask-driven.md`](docs/sm70-kvu-mask-driven.md) — unified KV pool (`-kvu`) mask-driven design & gates
- [`docs/sm70-determinism-findings.md`](docs/sm70-determinism-findings.md) — determinism root-cause investigation
- [`docs/sm70-perf-inventory.md`](docs/sm70-perf-inventory.md) — historical performance inventory
- [`docs/sm70-decode-tc-port-plan.md`](docs/sm70-decode-tc-port-plan.md) — D256 tensor-core decode port plan
- [`docs/sm70-gdn-prologue-fusion.md`](docs/sm70-gdn-prologue-fusion.md) — GDN prologue fusion study & per-round profiling budget (historical)

<details>
<summary><strong>8.2 Fix archives — five root causes worth remembering (click to expand)</strong></summary>

**A. Context amnesia / contamination (Aug 23 — 9-line stride fix)**
- **Symptom:** 23 "amnesia" signatures — model continued recent tokens but forgot earlier context.
- **Root cause:** the D256 launcher assumed `to_fp16_nc` dequant output was laid out `[ne2][ne1][ne0]` (head-major), whereas it linearizes as `[ne1][ne2][ne0]` = position-major `[ctx][hkv][D]`. Head-major strides scrambled K on every `q4_0`-K prefill (~0.69 relative error per full-attn layer, compounding into O(1) nat logit drift and greedy flips).
- **Fix & pin:** 9-line stride fix (`284b251`); found with `sm70_variant_scan.py` (K-transpose variant dropped |v−C| from 0.69 to 0.08); `posK`/`posKV` cases pinned in `verify/sm70_verify.cu`.

**B. Multimodal + speculative decoding crash (Aug 24 — upstream issue ggml-org#27408)**
- **Symptom:** sending an image under `--spec-type draft-dflash` crashed with `llama_decode(ctx_dft) rc=-1` → HTTP 500 "failed to process mtmd chunk".
- **Root cause:** image batches carry a constant position across rows (spatial layout lives in target M-RoPE), and following text resumes at `image_pos + grid_height`. The draft model's 1-D KV cache could represent neither shape.
- **Fix:** three changes in `common/speculative.cpp` — `process()` skips embedding batches and zero-fills the hole on the next token batch; `draft()` places its noise block at the draft cache's own `pos_max + 1`; the `pos_max`-vs-`N` warning demoted to debug. Target still verifies every draft token, so output distribution is unchanged.

**C. All-zero `IQ3_S` weights in skinny mode (Oct 26 — cross-TU `__device__` symbol without `-rdc`)**
- **Symptom:** with `SKINNY=2 + IQ_SKINNY=1`, prompts longer than ~128 tokens behaved as if the user said nothing, while short chats were normal (the `M<=64` stock route-around used raw bytes and hid the bug).
- **Root cause:** `IQ3_S` design-B expansion reads a `__device__` f16 LUT (`iq3s_grid_f16`) defined and initialized in `iq-skinny.cu`, while its consumer kernel template was instantiated in `q4k-skinny.cu`. Without relocatable device code (`-rdc`), `extern __device__` did not bind across TUs — the consuming TU read an all-zero table, turning every IQ3_S weight into `0.0`.
- **Diagnosis & fix:** `LLAMA_SM70_IQ_PARITY=1` showed `iq3_s nbad = 52,420,257 / 52,428,800` (all zeros). Fixed (`6cb842973`) by giving the LUT internal linkage (one copy per TU) with lazy per-device init in the launching TU (`iq_skinny_init_lut`). Lesson: never share mutable `__device__` arrays across `.cu` files without `-rdc`.

**D. Nondeterminism at ≥30k context (Oct 26 — two genuine value-corrupting bugs)**
1. **`IQ4_XS` dequant LUT out-of-bounds read:** high nibble indexed as `(q >> 8j) >> 4` without `& 0xF` — a 32-bit value indexing a 16-entry LUT, so garbage depended on neighboring memory (first prefill of a process differed from later ones). Fixed with `& 0xF` (`ac3c27910`); fast dequant became bit-identical to stock.
2. **D256 causal bound from padded key count:** launcher passed `kv_len - q_len` derived from unpadded assumptions, while `mask->ne[0]` is padded up for tiling — first rows could see future tokens, last rows read stale padding columns from a previous request. Fixed by resolving the live key count from the last mask row via monotone binary search (`315dbb08e`), the same probe used by decode.

**E. TP2 prefill slower than 1× V100 (Oct 26 — P2P allreduce window too small)**
- **Symptom:** TP2 prefill at 22k measured 739 t/s vs 765 t/s on a single card; timing with allreduce skipped showed allreduce was **62%** of the pass.
- **Root cause:** single-shot P2P allreduce had a 1 MiB message window. Prefill `[n_embd × ub]` f32 partials are ~11 MB at 554 tokens and ~168 MB at 8192 tokens, so messages missed the NVLink path and fell back to host-staged copy-engine transfers over PCIe (~122 ms per message, twice per layer).
- **Fix chain (`allreduce-p2p.cu`):** `627961dc0` raised default window to **176 MiB** (`184549376` bytes); `597028032` raised blocks 16 → **80** (one per SM on V100); `4463259d1` stages into peers only and reduces from local source (halves staging traffic); `17cc119fc` switched flag/slice publication from `__threadfence_system()` to `__threadfence()` because both reside in peer device memory. Those defaults are still the values in code today.

</details>

<details>
<summary><strong>8.3 Technical deep dives — SplitKV3, D256 decode & the prefill ceiling (click to expand)</strong></summary>

**SplitKV3 (3-way KV split in prefill)**
For long-prefix chunks (`kv_len >= LLAMA_SM70_SPLITKV3_MIN_KV`, default 2048) the KV sweep is split 3 ways across `gridDim.y`, tripling CTA parallelism so long chunks don't serialize KV scanning on an already-busy grid; a merge kernel combines partial `(max, sum, numerator)` triples. Edge cases handled in the fork: a row's causal window can be completely masked inside one segment, so SplitKV3 initializes `row_max` to `-1e30` (not `-inf`) to avoid `(-inf) - (-inf) = NaN` propagating through the merge chain, and the merge guards a zero denominator (`1921132d8`).

**D256 tensor-core decode: only `w >= 2`, GQA 6 or 8, `f16`/`q4_0` KV**
Deep-context decode is latency-bound, not bandwidth-bound: one token's KV read leaves most SMs idle unless K/V is split across blocks. The fork's TC decode kernel packs GQA rows (`gqa_ratio` 6 or 8) into tensor-core tiles for speculative verify widths `w >= 2`, uses adaptive KV splits (`LLAMA_SM70_D256_SPLITS` default auto, cap 48), binary-searches live keys from the mask, and loops in 32-row passes when `w` is wider than a single tile. At `w = 1` (plain non-spec decode) stock SIMT `VEC` decoding is faster (`-3..-6%` for TC decode at width 1 in project notes), so `w = 1` is **always** routed to stock.

**Where D256 prefill hits its ceiling (historical profile on pre-merge baseline)**
On the October production shape (174k context, Q4 KV stack), the D256 prefill kernel measured **48.4 TFLOP/s = 38.7%** of V100's 125 TFLOP/s tensor-core peak. Ablation (`verify/ablate.py`) attributed 358 ms per pass to **133 ms of tensor-core work + 225 ms of non-overlapped staging/softmax glue**; a bare-`mma` probe (`verify/sm70_mma_peak.cu`) showed a warp needs ~8 independent accumulator chains to reach ~97% of peak while the QK GEMM only has 4. That analysis (`docs/sm70-attn-d256-prefill-limit.md`) concluded further big kernel-only jumps require a two-block ping-pong schedule overlapping glue with MMA, not more `-O3` / `--use_fast_math` tweaking. Note this profile predates the December `532f04bf6` merge — treat it as architectural analysis, not a current wall-clock guarantee.

**TP2 meta-backend execution model**
`-sm tensor` runs on llama.cpp's meta backend: per-subgraph dispatch across devices plus host-orchestrated allreduce at tensor-parallel boundaries (two reduction points per attention layer). That orchestration cost is why per-token decode speedup on 2× V100 (~+42%) is smaller than prefill throughput scaling (~+68% at 32k), and why P2P NVLink + large one-shot window settings matter far more than micro-tuning kernels.

</details>

---

<a id="layout"></a>

## 9. Repository layout & upstream sync

### Key directories and SM70 files

```text
ggml/src/ggml-cuda/
├── fattn.cu                           # thin FA dispatch hooks (D256 / 1cat-bm96 / 1cat-v37 on Volta)
├── fattn-sm70-d256.cu                 # D256 launcher, eligibility probe, staged KV, SplitKV3, multi-seq guard
├── fattn-sm70-d256-kernel.cuh         # Split-D D256 prefill kernel (+ SplitKV3 + q4/q8 direct branches)
├── fattn-sm70-d256-maskmd.cuh         # mask-driven D256 variant for -kvu multi-slot pools
├── fattn-sm70-d256-decode.cuh         # opt-in D256 tensor-core decode kernel (w >= 2)
├── sm70-1cat-d256-prefill.cu          # opt-in 1CatRT BM96/BN32 prefill engine (LLAMA_SM70_D256_ENGINE)
├── sm70-1cat-d256-v37.cu              # opt-in 1CatRT v37 128x128 Split-KV engine
├── mm.cu                              # thin hook (lines ~548-557) calling ggml_cuda_mul_mat_vec_q_volta
├── mmvq-volta.cu / .cuh               # Volta DP4A multi-column MMVQ + 101-rule VOLTA_EXT_RULES table
├── mmq-config-volta.cuh               # Volta MMQ/MMVQ config adjustments
├── convert.cu                         # LLAMA_SM70_DEQUANT_FAST gate for sm_70 dequant
├── dequant-sm70.cuh                   # bit-exact sm_70 iq3_s / iq3_xxs / iq4_xs dequant kernels
├── allreduce.cu / allreduce-p2p.cu    # built-in allreduce + tuned one-shot P2P / low-latency P2P kernels
├── q4k-skinny.cu / iq-skinny.cu       # opt-in weight repack layouts (default 0)
├── sm70-skinny.cu                     # skinny dispatch helpers / stock debug split
├── gdn-chunk-sm70.cu                  # TileLang GDN chunk kernels — BUILT when '70' in arch list, CURRENTLY UNHOOKED (see § 5)
└── sm70-vendor/                       # CuTe/CUTLASS (Apache-2.0) + flash headers (BSD-3) for vendor kernels
common/sm70-near-tie.h                 # LLAMA_NEAR_TIE_EPS greedy near-tie tie-break (called from sampling.cpp)
tools/server/server.cpp                # sets MULTI_SEQ / DEC_WMAX env hints for unified-KV & spec launches
tools/sm70gui/ + tools/webui/          # prebuilt sm70gui.exe, Python launcher source, web UI, env catalog
verify/                                # self-contained kernel harnesses, gates, ablation & blame tools
bench/                                 # long-context prompt workloads, historical CSVs, chart scripts
docs/sm70-*.md                         # design notes, determinism & ceiling post-mortems
```

Also upstream-tracked model definitions used by this fork live in `src/models/`: `qwen35.cpp` / `qwen35moe.cpp` / `qwen3next.cpp` (hybrid GDN + full attention), `muse-glimmer.cpp` / `muse-spark.cpp` (Muse Glimmer family, with DFlash draft support in `common/speculative.cpp`).

### Branches, sync policy & contribution conventions

- **`main`** is the active branch of `fishlikeX/sm70-attn`: upstream `ggml-org/llama.cpp` `master` + the SM70 stack. Last upstream catch-up merge: **`00444a101`** (merging upstream **`532f04bf6`**; `llama-server --version` reports `1.2.0-dev (build 14020)` at current HEAD `a2119d344`).
- **`main` is a protected branch**: no force-pushes and no amending already-pushed commits; push normal follow-up commits.
- **Decoupling rule for new kernels:** put new SM70 kernels in dedicated files (`*-sm70*` / `mmvq-volta.cu` style) and keep upstream files (`mm.cu`, `fattn.cu`, `mmvq.cu`, `vecdotq.cuh`, ...) limited to thin hooks — do not rewrite existing upstream functions. This keeps future `Merge upstream/master` conflicts small and mechanical. (Historical lesson: merge `4c634bf01` dropped a large GDN hook inside `gated_delta_net.cu`; prefer hook files and small guarded call sites.)
- **`AGENTS.md` in root is upstream's contributor policy** and explicitly states it applies to `ggml-org/llama.cpp` only and **forks are exempt**. Do not open unsolicited PRs/issues to upstream from this fork; fork-local conventions take precedence.
- **Commit attribution:** human commits use the repo's git identity (`fishlikeX`); AI-assisted commits on this fork use the trailer (in its own paragraph at the end of the commit message):
  ```text
  Co-authored-by: Agent-Tianji <agent-tianji@users.noreply.github.com>
  ```
  (This replaced the earlier `Hermes-Tianji` trailer on 2026-11-11; commits before that date used the old name or had no trailer.)

---

<a id="credits"></a>

## 10. Credits & license

- [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) — host project and continuous upstream base (MIT)
- [1CatAI/1Cat-vLLM](https://github.com/1CatAI/1Cat-vLLM) — upstream origin of the Split-D D256 kernel, SplitKV3 and 1CatRT BM96 / v37 prefill schedules, and early D256 decode ideas
- [zhinianqin/flash-attention-v100](https://github.com/zhinianqin/flash-attention-v100) — FA2 on Volta reference work (BSD-3)
- [NVIDIA/cutlass](https://github.com/NVIDIA/cutlass) — CuTe / CUTLASS headers vendored under `sm70-vendor/` (Apache-2.0)
- WyvernTKC/llama.cpp-4xV100 — one-shot P2P allreduce design origin (MIT), adapted and tuned for this fork
- llama.cpp-v100 v100-1.1.1 — skinny small-M GEMM family and GDN chunked-prefill kernel sources (MIT, see `ggml/src/ggml-cuda/LICENSE.v100-skinny` and `ggml/src/ggml-cuda/gdn-chunk-sm70/LICENSE-tilelang`)

License: **MIT**, same as upstream llama.cpp (see [`LICENSE`](LICENSE)). Vendored third-party code keeps its own permissive license:

| Path | License |
|---|---|
| Root `LICENSE` | MIT (ggml authors) |
| `ggml/src/ggml-cuda/sm70-vendor/cute`, `.../cutlass` | Apache-2.0 (`sm70-vendor/LICENSE-cute-cutlass`) |
| `ggml/src/ggml-cuda/sm70-vendor/flash` | BSD-3 (`sm70-vendor/LICENSE-flash-attention`) |
| `ggml/src/ggml-cuda/LICENSE.v100-skinny` | MIT (skinny small-M GEMM & GDN kernel port) |
| `ggml/src/ggml-cuda/sm70-1cat-LICENSE.txt` / `sm70-1cat-NOTICE.txt` | 1CatRT kernel port notices |
| `ggml/src/ggml-cuda/gdn-chunk-sm70/LICENSE-tilelang` | TileLang license for GDN chunk templates |
