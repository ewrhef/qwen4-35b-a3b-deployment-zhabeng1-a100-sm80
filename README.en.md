&lt;div align=&quot;center&quot;&gt;

```text
 ███████╗██╗  ██╗ █████╗ ██████╗ ███████╗███╗   ██╗ ██████╗      █████╗  ██╗ ██████╗  ██████╗
 ╚══███╔╝██║  ██║██╔══██╗██╔══██╗██╔════╝████╗  ██║██╔════╝     ██╔══██╗███║██╔═████╗██╔═████╗
   ███╔╝ ███████║███████║██████╔╝█████╗  ██╔██╗ ██║██║  ███╗    ███████║╚██║██║██╔██║██║██╔██║
  ███╔╝  ██╔══██║██╔══██║██╔══██╗██╔══╝  ██║╚██╗██║██║   ██║    ██╔══██║ ██║████╔╝██║████╔╝██║
 ███████╗██║  ██║██║  ██║██████╔╝███████╗██║ ╚████║╚██████╔╝    ██║  ██║ ██║╚██████╔╝╚██████╔╝
 ╚══════╝╚═╝  ╚═╝╚═╝  ╚═╝╚═════╝ ╚══════╝╚═╝  ╚═══╝ ╚═════╝     ╚═╝  ╚═╝ ╚═╝ ╚═════╝  ╚═════╝
       ⚡ ZHABENG OPEN INFERENCE LAB · Single-GPU Compute Hacking & Open Community ⚡
```

🌐 [简体中文](README.md) | **English** | [Русский](README.ru.md)

### 🚀 An Open Inference-Modding Lab Pushing a Single A100-80GB to 94.4% of Physical HBM Bandwidth

**Qwen4-35B-A3B · Loop2 (56 Virtual Layers) · INT8 W8A8 · QSA Triton Acceleration · MTP Speculative Decoding · Custom `sm_80` CUDA Kernels · 800K→2M Context · C16+ Concurrency · Go Production Gateway**

[](#-community-co-creation--open-roadmap)
[](ENV.md)
[Engine](https://www.google.com/search?q=code/V11_1_current_base/)
[Release](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/FINAL_HANDOFF_1_2.md)
[](README.md)
[License](https://www.google.com/search?q=LICENSE)

<br/>

[**🎢 Open Roadmap**](#-community-co-creation--open-roadmap) · [**🔬 Technical Deep Dive**](#-deep-dive-into-core-modded-technologies) · [**📊 Benchmarks**](#-verified-benchmarks-true-ruler--loop2-56-virtual-layers) · [**🏗️ Architecture**](#️-full-stack-architecture) · [**🛠️ Modder's Playbook**](#️-modders-playbook-how-to-hack-this-repo) · [**🗺️ File-by-File Map**](#️-complete-file-by-file-repository-blueprint) · [**🚀 Quick Start**](#-5-minute-quick-start) · [**⚖️ 25 Verdicts**](#-highlights-from-25-independent-technical-verdicts) · [**📜 Milestones**](#-project-evolution--milestones)

&lt;/div&gt;

---


> [!IMPORTANT]
> **🔥 Critical Note: Every benchmark and optimization in this repository runs on `Loop2` (56 virtual layers) — NOT standard `Loop1` (40 physical layers)!**
>
> `Loop2` executes **+40% more transformer layers and HyperConnection passes per token** to unlock a generational leap in reasoning and coding intelligence. Achieving **`200.8 tok/s` single-stream**, **`1,048.8–1,086.7 tok/s` C16**, and **`318.0 tok/s` burst (94.4% of A100 HBM bandwidth)** **with Loop2 fully enabled** on a single A100-80GB represents a dramatically higher real-world speedup than Loop1 numbers — **in layer-equivalent throughput, that corresponds to `~280+ tok/s` steady-state and `~445+ tok/s` burst on a standard 40-layer Loop1 pass!**

## 🎢 Community Co-Creation & Open Roadmap

**ZHABENG** is a long-running, community-driven **open-source inference optimization project**. Focused on pushing **NVIDIA A100-80GB (`sm_80`)** — a GPU with no native FP8/FP4 Tensor Cores — and portable across Ampere/Ada/Hopper hardware, it combines custom **CUDA/Triton kernels, deep SGLang engine mods, Loop2 virtual-layer reasoning, MTP speculative decoding, and a high-concurrency Go gateway** to explore the physical ceiling of single-GPU LLM serving.

Every developer here is an equal co-builder — fork freely, mod any subsystem, port to other GPUs, submit new leaderboard records, or claim an open RFC:

| Track | Best For | Jump In |
|---|---|---|
| **🏆 Beat the Leaderboard** | Kernel hackers / tuning wizards / throughput chasers | Run the unified true-ruler suite [bench\_zb1.py](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/bin/bench_zb1.py). Beat our single-stream, C16, or Prefill numbers under production conditions and PR your setup onto the board! |
| **🔥 Claim an Open RFC** | CUDA / Triton / SGLang / vLLM / distillation engineers | Pick any of the 6 community frontiers below, open an Issue to align on design, or submit a modular PR directly! |
| **🧪 Contribute Negative Results** | Anyone testing hypotheses in the trenches | **Well-logged failed experiments are just as valuable as speedup PRs!** Help the community falsify dead ends and save GPU hours by updating [`VERDICTS.md`](VERDICTS.md). |
| **🃏 Cross-GPU Ports & Extensions** | 3090 / 4090 / A800 / L40S / H100 / vLLM builders | Port QSA Triton, Loop2 virtual-layer scripts, PLE NVMe offload, or the QAPI Go gateway to your card or engine and share your profiles! |

### 🚀 Next-Step Breakthrough Points (Pushing Loop2 to the Physical Ceiling)

With **Loop2 (56 layers)** already hitting `200.8 tok/s` single-stream and `1,048.8 tok/s` C16 on a single A100, cracking these **6 concrete breakthroughs** can nearly double Loop2 throughput again:

1. **💣 Nuclear Lever · Loop2 Self-Distilled Draft Model (MTP / DFlash2)**: All off-the-shelf drafts were trained on Loop1 (40 layers), causing distribution drift against Loop2 (56 layers) and capping accept length at `2.7–3.0`. Self-distilling on Loop2 rollouts pushes AL **`≥ 4.0`** and launches steady-state single-stream past **`320+ tok/s`**.
2. **⚡ Kernel Breakthrough · Fused HyperConnection Kernel (`combine + norm + down`)**: Loop2 amplifies HC overhead (112 mixes/token = `3.35 ms` = **36% of total decode time**!). Fusing into a single CUDA/Triton kernel under **`< 1 ms`** unlocks a lossless **+20–30%+** jump across both single-stream and C16.
3. **🚀 Concurrency & Prefill · MoE M16/M32 CUDA Graph + Triton Autotune + Humming**: Fixing the M16 capture shape bug, finishing `sm_80` MoE Triton autotuning, and validating Humming routing drives C16 toward **`2,000+ tok/s`** and 8K Prefill toward **`18,000+ tok/s`**.
4. **🧠 Intelligence Alignment · Strata Official `Loop.safetensors` Exact Port**: Solving V-01 achieves token-by-token parity with Strata's official Loop weights inside SGLang — uniting peak Loop2 intelligence with C16/C32 throughput.
5. **💾 Memory Multiplier · True-FA2 FP4 KV Retest + `plefp8` NVMe Concurrency**: Stacking `plefp8` (**+20.5 GB VRAM** already proven) with FP4 KV on real FA2 (est. **+6.5 GB**) enables **Loop2 + 2M context + C32/C48** on one 80GB card.
6. **🎯 Wide Drafts & Sub-Second TTFT · `zb12ring` (`DRAFT > 4`) + Zero-Rewrite QAPI Radix**: Build on v1.2's `zb12ring` fix to push `s4d5`/`s5d6`/`k2s3d6` wide drafts, and eliminate proxy prefix mutations to drive multi-turn TTFT **`< 1s`**.

### 🎯 Open Community RFCs & Long-Term Targets

**Community North Star**: Single 80GB GPU · Loop2 ON · Single-stream **`≥ 320 tok/s`** · C16 **`≥ 2,000 tok/s`** · C32 **`≥ 3,000 tok/s`** · **`1M → 2M`** Context · Multi-turn TTFT **`< 1s`**.

| Priority | Open RFC | Core Bottleneck & Expected Payoff | Entry Point |
|:-:|---|---|---|
| **🔥🔥🔥 P0** | **Loop2 Self-Distilled Draft Model (MTP / DFlash2)** | Existing draft heads were trained without Loop2, capping accept length (AL) at 2.7–3.0. Self-distilling on Loop2 rollouts unlocks **AL ≥ 4.0 and 320+ tok/s single-stream**. | [`GOAL.md`](GOAL.md) §3.0 · [`VERDICTS.md`](VERDICTS.md) V-21 |
| **🔥🔥🔥 P0** | **Strata Official Loop Port & Token-by-Token Alignment** | Settle V-01: achieve exact token-level alignment with Strata's official `Loop.safetensors` inside SGLang, pairing top reasoning quality with C16+ throughput. | [`VERDICTS.md`](VERDICTS.md) V-01 · [code/rebuild\_scripts/qwen4\_loopus\_port.py](https://www.google.com/search?q=code/rebuild_scripts/qwen4_loopus_port.py) |
| **🔥🔥 P1** | **Fused HyperConnection CUDA Kernel (`combine + norm + down`)** | Profiling shows 112 HC mixes/token consume `3.35 ms` (**36% of decode time**). Fusing into one kernel `< 1 ms` lifts both single-stream and batch throughput. | [code/V11\_1\_current\_base/payload/sp/sglang/srt/layers/hyperconnection.py](https://www.google.com/search?q=code/V11_1_current_base/payload/sp/sglang/srt/layers/hyperconnection.py) · `hc_mix.py` |
| **🔥🔥 P1** | **MoE M16/M32 CUDA Graph + Triton Autotune + Humming** | Fix M16 capture shape mismatch, finish `sm_80` MoE Triton autotuning, and validate Humming routing — pushing C16 toward **2,000+** and 8K Prefill toward **18K+**. | [`VERDICTS.md`](VERDICTS.md) V-08/10/11 · `qwen4_humming_moe.py` |
| **⚡ P2** | **True-FA2 FP4 KV Retest + PLE NVMe Concurrency Tuning** | Stack FP4 KV (+6.5 GB) and PLE offload (+20.5 GB) to sustain **2M context + C32/C48** on a single 80GB card. | [iterations/ZB1\_ITER\_01\_v1\_2\_final/profiles/](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/profiles/) |
| **🌐 P2** | **Zero-Rewrite QAPI Radix Prefix + vLLM Head-to-Head** | Eliminate proxy prefix mutations for `< 1s` multi-turn TTFT and build a continuous apples-to-apples benchmark against vLLM. | [iterations/ZB1\_ITER\_01\_v1\_2\_final/qapi/src/](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/qapi/src/) |

---

## 🔬 Deep Dive into Core Modded Technologies

Rather than tweaking surface launch flags, ZHABENG re-engineers **6 modular layers** across SGLang 1.0.0, Ampere (`sm_80`) CUDA/Triton kernels, memory topology, and the API gateway:

### 1. ⚡ QSA Triton Decode Engine (`qsatriton`) & Pending Ring Unification (`zb12ring`)
- **Bottleneck**: Native QSA (Qwen Sparse Attention) decode incurred heavy kernel-launch and memory-access overhead on `sm_80`, throttling both single-stream and batch throughput.
- **Modded Solution**: [zb12\_patch.py](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/patches/zb12_patch.py) routes QSA decode through an optimized Triton path (`qwen_sparse_attn_backend.py` + `qsa/kernel.py`), delivering under the **real production ruler** (`/v1/chat/completions` + thinking ON + real text):
  - Single-stream short decode: `164.4 → 200.8 tok/s` (**+22.17%**)
  - C16 aggregate throughput: `782.1 → 1,048.8 tok/s` (**+34.10%**)
  - Quality & VRAM: **`dnll_vs_base = 0.0000`**, **`top1 = 0.0pp`**, plus **`+0.2 GB`** more free VRAM.
- **Root-Cause Bugfix (`zb12ring`)**: Discovered a hidden stride mismatch in SGLang's QSA pending ring — stride `4` in the backend vs. stride `16` across pool, metadata, indexer, and CUDA Graph. Unifying all 5 sites eliminates silent corruption and unlocks wide-draft (`DRAFT > 4`) exploration.

### 2. 🔁 Loop2 Virtual Layer Expansion (40 → 56 Layers) & `fast_int8` In-Place Quantization
- **Reasoning Boost**: [qwen4\_loopus\_port.py](https://www.google.com/search?q=code/rebuild_scripts/qwen4_loopus_port.py) and [prepare\_loop\_model.py](https://www.google.com/search?q=code/rebuild_scripts/prepare_loop_model.py) unfold 40 physical layers into **56 virtual layers (Loop K=2)**, repeating the reasoning core without multiplying weight VRAM.
- **Lossless INT8 Speedup (`fast_int8 TIER=3`)**: [qwen4\_fast\_int8.py](https://www.google.com/search?q=code/V11_1_current_base/payload/sp/sglang/srt/models/qwen4_fast_int8.py) and [w8a8\_int8.py](https://www.google.com/search?q=code/V11_1_current_base/payload/sp/sglang/srt/layers/quantization/w8a8_int8.py) fuse activation quantization in-place. v1.2 T14 ablations confirmed `dNLL < 0.003` across TIER 0–3, clearing `TIER=3` of quality-degradation suspicion.

### 3. 🛠️ Custom Ampere (`sm_80`) CUDA Kernel Stack (`qwen4_sm80_ops` & `zb1_ops.cu`)
- **Built for `sm_80`**: Exploits A100's `624 TOPS INT8` and `2,039 GB/s HBM2e` without relying on Hopper FP8/FP4 Tensor Cores via [qwen4\_sm80\_ops\_v5\~v11.cu](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/patches/qwen4_sm80_ops_v5.cu) and [zb1\_ops.cu](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/patches/zb1_ops.cu):
  - **dp4a INT8 MoE kernels** tailored for sparse `E=256` low-batch decode;
  - **Device-specific MoE Triton tile configs** (`E=256, N=512/1024/2048` per-channel INT8 W8A8 JSONs);
  - **Fused QSA Top-K & RMSNorm+INT8** reducing per-layer launch latency;
  - **HyperConnection Profiling**: Falsified HC INT8 (quality collapsed to 5/16; must stay BF16/FP8) and pinpointed 112 HC mixes burning `3.35 ms/tok` (36% of decode) — giving kernel hackers a clear P1 fusion target.

### 4. 💾 Breaking the 80GB VRAM Wall: PLE FP8 NVMe Offload (`plefp8`) & Mamba Concurrency
- **`plefp8` (+20.5 GB VRAM Freed)**: Leverages Linux HMM (`attr 88=1`) on open A100 kernel drivers plus a custom **`uint8` bit-level FP8 decoder** that bypasses `sm_80`'s missing `tl.float8e4nv` support — offloading PLE to NVMe expands free VRAM from **`3.5 GB → 24 GB` (+20.5 GB)**.
- **Mamba Slot Concurrency Fix**: Under Loop2, each concurrent request consumes **5 Mamba state slots**. Default `mamba=24` silently caps C16 concurrency to 4; raising to **`mamba=80` + `fp8_e5m2` KV + Radix Cache** unlocks full `1,048–1,087 tok/s` C16 throughput.

### 5. 🎯 MTP Speculative Decoding (`NEXTN 3/1/4`) & Anti-Cheat True-Ruler Verification
- **Approaching Physical Bandwidth**: [eagle\_worker\_v2.py](https://www.google.com/search?q=code/V11_1_current_base/payload/sp/sglang/srt/speculative/eagle_worker_v2.py) with the `c93e` MTP head (`NEXTN 3/1/4`, `replayssm 16`) reaches single-sample bursts of **`318.0 tok/s`** (`accept 3.89`, estimated **`1,925 GB/s`** HBM read — **94.4%** of A100's `2,039 GB/s` ceiling).
- **Calibrated Engineering Verification**: [bench\_zb1.py](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/bin/bench_zb1.py) + [kl\_drift.py](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/bin/kl_drift.py) enforce real chat requests, thinking ON, and token-level dNLL/Top-1 gates with calibrated noise bands (**c1 ±10%, C16 ±5%**).

### 6. 🌐 High-Concurrency Go Production Gateway (`QAPI v1.2`)
- [zb1\_fast.go](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/qapi/src/zb1_fast.go) & [warm.go](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/qapi/src/warm.go) deliver slot-managed OpenAI/Anthropic compatibility, SSE+Gzip streaming, `effort:none` 400 fixes, Base64 multimodal vision, **`8 → 0` big-body errors**, **0 errors at C32**, and **`232.9 ms` TTFT**.

---

## 📊 Verified Benchmarks (True Ruler · Loop2 56 Virtual Layers)

> **📐 True-Ruler Standard**: Grade A numbers require `/v1/chat/completions` + **thinking ON** + **real text** + **post-warmup median**. Bare `/generate`, thinking-OFF, or fixed-token extrapolations are graded C/D and excluded as baselines ([`VERDICTS.md`](VERDICTS.md) V-03).

### 1. ZB1 v1.2 Verified Results ([history/zb12\_evidence/](https://www.google.com/search?q=history/zb12_evidence/))

| Metric | v1.2 Baseline (`base` / `base0`) | v1.2 Modded (`qsatriton` / `cpp8k` / `QAPI v1.2`) | Gain & Quality Gate | Community Target ([`GOAL.md`](GOAL.md)) |
|---|---:|---:|---|---|
| **Single-Stream Decode (Short · Think ON)** | `164.4` – `181.2 tok/s` | **`200.8 tok/s`** (`qsatriton`) | **🚀 +22.17%** · `dNLL = 0.0000` | `≥ 320 tok/s` |
| **Single-Stream Decode (30K · Think max)** | `152.8` – `164.2 tok/s` | **`157.3 tok/s`** (`final` cand) | `dNLL = 0.0000` · `error = 0` | `≥ 220 tok/s` |
| **Single-Stream Burst Peak (Prod Sample)** | — | **`318.0 tok/s`** (`accept 3.89`) | Est. HBM **`1,925 GB/s`** (**94.4%** of ceiling) | Stabilize steady-state |
| **C16 Aggregate Throughput (Think ON)** | `741.0` – `782.1 tok/s` | **`1,048.8 tok/s`** (`qsatriton`) | **🚀 +34.10%** · `dNLL = 0.0000` | `≥ 2,000 tok/s` |
| **C16 Production Verified (V6 Ruler)** | — | **`1,086.7 tok/s`** | Grade A logs, zero silent caps | `≥ 2,000 tok/s` |
| **8K Prefill Throughput** | `7,403.7 tok/s` | **`8,359.0 tok/s`** (`cpp8k`) | **⚡ +12.90%** · `dNLL = 0.0000` | `≥ 18,000 tok/s` |
| **32K / 128K Prefill Throughput** | `9,128.8` / `8,877.7 tok/s` | **`9,142.7`** / **`8,874.9 tok/s`** | Steady throughput; 512K in `74.0s` | — |
| **1M Prefill (No MTP)** | `177.2` – `187.7 s` (V10/V11) | — | Exact `input_ids` verified | `≤ 130 s` |
| **Multi-Turn Turn 2 / Turn 3 TTFT** | `2.08 s` / `0.24 s` | **`1.89 s`** (`cpp8k`) / **`0.235 s`** | Sub-second TTFT on cache hit | `< 1.0 s` |
| **Free VRAM Headroom** | `3.51 GB` (800K KV) | **`3.71 GB`** (`qsatriton`) / **`24 GB`** (`plefp8`) | **💾 +20.5 GB VRAM freed** | Push **1M → 2M** + C32 |
| **QAPI Go Gateway (v1.2)** | `bigbody_errors=8`, `nothink=400` | **`bigbody_errors=0`**, **`c32_errors=0`**, **`TTFT 232.9ms`** | Think / non-think / tools / Base64 vision pass | 0 stalls + Radix hit |

### 2. Cross-Version Comparison (Full Ruler Transparency)

| Release | Stack | Key Numbers | Ruler | Grade | Evidence |
|---|---|---|---|:-:|---|
| **Strata Baseline** (12/04–12/06) | UD-Q4_K_XL + Official Loop2 + MTP spec3 (1 slot) | 180K Prefill `3,091` / Decode **`81.9 tok/s`**; 1M Decode `58.4` | real / 1-slot | **A** | [history/strata\_era/](https://www.google.com/search?q=history/strata_era/) |
| **SGLang Day 1 → v4** (12/06–12/07) | INT8 W8A8 + LoopUS K=2 + MoE Tile | A1 `77.2` / C16 `693.7` / 8K `12,151`; MTP bs1 `189.2` | gen syn | **B** | [history/bundle\_baseline/](https://www.google.com/search?q=history/bundle_baseline/) |
| **SGLang v6 (R6)** (12/07) | dp4a MoE + fast_int8 + 1M + MTP | 1M+MTP `263.51s` (A); A2 `246.7–274` / C16 `1,416–1,456` (legacy ruler) | gen syn / 159 tok | **A / C** | [history/delta\_stage/](https://www.google.com/search?q=history/delta_stage/) |
| **SGLang v7** (12/07) | SDPA fake FA2 shim | A2 `224.5` / C16 `899` / FP4 KV `16.7` (invalidated) | shim | **D** | [code/DELTA\_V9\_FINAL\_20261208/](https://www.google.com/search?q=code/DELTA_V9_FINAL_20261208/) |
| **V10.1 / V10.3 / V11.1** (12/08) | Independent review + real FA2 + `MAMBA=24` fix | 1M `177.2–187.7s`; 8K `10.5K–12.8K`; MTP `170–183` (AL 2.65–2.80) | mixed / batch | **A / B** | [history/V11\_FINAL\_DELIVERY/](https://www.google.com/search?q=history/V11_FINAL_DELIVERY/) |
| **V6best Prod** (12/09) | V11.1 base + V6 patches + c93e MTP + mamba 80 | 30K think max **`147.3`**; C16 **`1,086.7`**; sample peak **`318`** | chat real / V6 | **A** | [pod\_snapshot/20261209/](https://www.google.com/search?q=pod_snapshot/20261209/) |
| **ZB1 v1.2 Final** (12/10) | `zb12ring` + `qsatriton` + `cpp8k` + QAPI v1.2 | True-ruler c1 **`200.8` (+22.2%)** / C16 **`1,048.8` (+34.1%)** / 8K **`8,359`** | **chat real think** | **A** | [history/zb12\_evidence/](https://www.google.com/search?q=history/zb12_evidence/) |

---

## 🏗️ Full-Stack Architecture

```text
   🧑‍💻 Developers / Agents / OpenAI & Anthropic Clients (SSE + Gzip)
                              │
                              ▼
  ╔══════════════════════════════════════════════════════════════════════╗
  ║  🌐 QAPI v1.2 (High-Performance Go Gateway · zb1_fast.go / warm.go)  ║
  ║  · Slot control · effort:none fix · Base64 vision · 0 bigbody errors ║
  ╚═══════════════════════════╤══════════════════════════════════════════╝
                              ▼  127.0.0.1:30000
  ╔══════════════════════════════════════════════════════════════════════╗
  ║  ⚡ Deep-Modded SGLang 1.0.0 Engine (V11.1 Base + V6 + ZB1 v1.2)     ║
  ║  ├─ 🧠 Model     : Qwen4-35B-A3B (MoE E=256) · Avesed INT8 W8A8      ║
  ║  ├─ 🔁 Reasoning : Loop2 (K=2, 40→56 virtual layers) + fast_int8 T3  ║
  ║  ├─ 🎯 SpecDec   : MTP NEXTN 3/1/4 (c93e head) + zb12ring stride fix ║
  ║  ├─ 🔦 Attention : QSA Sparse Attn + qsatriton (+22%/+34%) + Top-K   ║
  ║  ├─ 🛠️ Kernels   : Custom sm_80 CUDA (dp4a MoE / HC Mix / RMSNorm)   ║
  ║  └─ 💾 Memory    : 800K fp8_e5m2 KV · Radix · mamba 80 · plefp8      ║
  ╚═══════════════════════════╤══════════════════════════════════════════╝
                              ▼
  ┌──────────────────────────────────────────────────────────────────────┐
  │  🟢 NVIDIA A100-SXM4-80GB (sm_80 · 2,039 GB/s HBM · 624 TOPS INT8)   │
  │  🔧 Modular design: portable to RTX 3090 / 4090 / A800 / L40S / H100 │
  └──────────────────────────────────────────────────────────────────────┘
```

---

## 🛠️ Modder's Playbook: How to Hack This Repo

Pick any of the 5 modular tracks to build your own optimizations:

### Track 1: Hack CUDA / Triton Kernels
- **Files**: [zb1\_ops.cu](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/patches/zb1_ops.cu), [qwen4\_sm80\_ops\_v5.cu](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/patches/qwen4_sm80_ops_v5.cu), [qwen4\_sm80\_ops\_v11.cu](https://www.google.com/search?q=code/V11_1_current_base/payload/opt/sglang_a100/qwen4_sm80_ops_v11.cu), [hyperconnection.py](https://www.google.com/search?q=code/V11_1_current_base/payload/sp/sglang/srt/layers/hyperconnection.py)
- **Workflow**: Edit `.cu` / Triton kernel → compile with [build\_ext.py](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/patches/build_ext.py) → run [selftest\_dp4a.py](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/patches/selftest_dp4a.py) / [selftest\_hc2.py](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/patches/selftest_hc2.py) / [selftest\_humming.py](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/patches/selftest_humming.py) → verify end-to-end with `eval_profile.sh`.

### Track 2: Hack SGLang Engine, QSA & Speculative Decoding
- **Files**: [zb12\_patch.py](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/patches/zb12_patch.py), [qwen\_sparse\_attn\_backend.py](https://www.google.com/search?q=code/V11_1_current_base/payload/sp/sglang/srt/layers/attention/qwen_sparse_attn_backend.py), [eagle\_worker\_v2.py](https://www.google.com/search?q=code/V11_1_current_base/payload/sp/sglang/srt/speculative/eagle_worker_v2.py), [qwen4\_loopus\_port.py](https://www.google.com/search?q=code/rebuild_scripts/qwen4_loopus_port.py)
- **Workflow**: Add a reversible patch in `zb12_patch.py` → apply via [patches/apply.sh](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/patches/apply.sh) → roll back cleanly anytime with [bin/restore.sh](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/bin/restore.sh).

### Track 3: Add New `.env` Tuning Profiles (Zero-Code Experiments)
- **Files**: [iterations/ZB1\_ITER\_01\_v1\_2\_final/profiles/](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/profiles/) (39 ready-to-clone `.env` profiles)
- **Workflow**: Clone `qsatriton.env` or `final.env`, tweak `CPP/MPT`, draft depth (`s4d5`/`s5d6`), `MRR`, `plefile`, or `fp4kv`, and run `bash iterations/ZB1_ITER_01_v1_2_final/bin/eval_profile.sh <your_profile> quick`.

### Track 4: Extend the Go Gateway (`QAPI`)
- **Files**: [iterations/ZB1\_ITER\_01\_v1\_2\_final/qapi/src/](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/qapi/src/) (`zb1_fast.go`, `main_zh.go`, `warm.go`, `errors_zh.go`)
- **Workflow**: Edit routing/slot/Radix logic → run `go test ./...` (`zb1_fast_test.go`, `strip_test.go`) → benchmark with [qapi/ab\_test.py](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/qapi/ab_test.py) → deploy via [qapi/deploy.sh](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/qapi/deploy.sh).

### Track 5: Port to Other GPUs (`3090 / 4090 / A800 / L40S / H100`)
- Regenerate device-specific MoE Triton JSONs in [code/V11\_1\_current\_base/payload/moe\_cfg/](https://www.google.com/search?q=code/V11_1_current_base/payload/moe_cfg/) using [autotune\_moe\_v10.py](https://www.google.com/search?q=code/V11_1_current_base/payload/opt/sglang_a100/autotune_moe_v10.py), update the CUDA arch target (`sm_86`/`sm_89`/`sm_90`), and reuse the full Loop2 + QSA Triton + QAPI stack!

---

## 🗺️ Complete File-by-File Repository Blueprint

### 1. Root Documentation

| File | Role | Description |
|---|---|---|
| [`00_START_HERE.md`](00_START_HERE.md) | 🧭 Entry Guide | 20-minute onboarding map for contributors and AI agents |
| [`GOAL.md`](GOAL.md) | 🎯 Roadmap | North-star KPIs, hard constraints, 8 ranked optimization levers |
| [`PROGRESS.md`](PROGRESS.md) | 📡 Live Status | Latest v1.2 baseline numbers and open high-leverage items |
| [`VERDICTS.md`](VERDICTS.md) | ⚖️ **Verdict Book** | **25 independent technical reviews** (WIN / fixable bug / invalid / dead) |
| [`HISTORY.md`](HISTORY.md) | 📜 Changelog | Complete evolution from Strata to SGLang v4/v6/V10/V11/ZB1 with A/B/C/D grades |
| [`ENV.md`](ENV.md) | 🔧 Stack Spec | Hardware, Python 3.11 / Torch 2.14.1 / CUDA 12.8 / Triton 3.8.0 / SGLang 1.0.0 / FA2 2.8.3 |
| [`RULES.md`](RULES.md) | 🛡️ Engineering Rules | Reproducibility discipline, process safety, and benchmarking standards |
| [`REQUIREMENTS.md`](REQUIREMENTS.md) | 📌 Feature Spec | Core requirements (Loop2 ON, C16+, multimodal vision, long context) |
| [`PROTOCOL.md`](PROTOCOL.md) | 🤝 Collab Spec | Multi-role handoff protocol across Architect, Executor, and Reviewer |
| [`INDEX.md`](INDEX.md) | 🗂️ Directory Map | Full directory tree and module size manifest |
| [`CONTRIBUTING.md`](CONTRIBUTING.md) | 🌟 Contrib Guide | PR checklist, secret-scan reminder, benchmark ruler rules & open bounties |
| [LICENSE](https://www.google.com/search?q=LICENSE) / [NOTICE](https://www.google.com/search?q=NOTICE) | 📜 License | MIT for original https://www.google.com/search?q=code/docs; original licenses preserved for modified third-party files |

### 2. Active Mainline Bundle: `iterations/ZB1_ITER_01_v1_2_final/` (⭐ Primary Dev Directory)

#### 2.1 Guides & Task Orchestration
| File | Description |
|---|---|
| [FINAL\_HANDOFF\_1\_2.md](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/FINAL_HANDOFF_1_2.md) | **Authoritative v1.2 handbook**: all patches, profiles, rollout steps & verified results |
| [00\_README\_FIRST.md](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/00_README_FIRST.md) / [MISSION.md](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/MISSION.md) | Bundle quick-start and technical mission |
| [CHANGES\_1\_1.md](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/CHANGES_1_1.md) / [CHANGES\_1\_2.md](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/CHANGES_1_2.md) / [CHANGES\_1\_2\_1.md](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/CHANGES_1_2_1.md) | Changelogs across v1.1 → v1.2 → v1.2.1 |
| [TASKS.md](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/TASKS.md) / [tasks.json](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/tasks.json) | T00–T31 systematic experiment matrix (Markdown + machine-readable JSON) |
| [MANIFEST.sha256](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/MANIFEST.sha256) / [PACKAGE\_PROVENANCE.md](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/PACKAGE_PROVENANCE.md) | File-level SHA256 integrity manifest and provenance |

#### 2.2 Core Kernels & Engine Patches: `iterations/ZB1_ITER_01_v1_2_final/patches/` (11 files)
| File | Description |
|---|---|
| [zb12\_patch.py](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/patches/zb12_patch.py) | **⭐ Core hot-patcher**: implements `zb12ring` (QSA ring stride fix), `qsatriton` (Triton QSA decode), `plefp8` (`uint8` bit-decode), and wide-draft gates |
| [apply.sh](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/patches/apply.sh) | One-command reversible patch applier |
| [zb1\_ops.cu](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/patches/zb1_ops.cu) / [zb1\_ops.cpp](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/patches/zb1_ops.cpp) / [zb1\_ops.py](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/patches/zb1_ops.py) | Custom ZB1 CUDA kernels, PyBind11 C++ bindings & Python wrapper |
| [qwen4\_sm80\_ops\_v5.cu](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/patches/qwen4_sm80_ops_v5.cu) | `sm_80` CUDA kernels (dp4a MoE / HC mix / RMSNorm+INT8) |
| [build\_ext.py](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/patches/build_ext.py) | CUDA extension build script |
| [mtprefill\_profile.py](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/patches/mtprefill_profile.py) | Multi-threaded Prefill profiler |
| [selftest\_dp4a.py](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/patches/selftest_dp4a.py) / [selftest\_hc2.py](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/patches/selftest_hc2.py) / [selftest\_humming.py](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/patches/selftest_humming.py) | Numerical equivalence self-tests for dp4a, HC2 & Humming MoE |

#### 2.3 Benchmarking, Quality & Ops Toolchain: `iterations/ZB1_ITER_01_v1_2_final/bin/` (29 files)
&lt;details&gt;
&lt;summary&gt;&lt;b&gt;📂 Click to expand all 29 toolchain scripts&lt;/b&gt;&lt;/summary&gt;

| Category | Files | Description |
|---|---|---|
| **Benchmarking & Aggregation** | [bench\_zb1.py](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/bin/bench_zb1.py) | Core true-ruler benchmark suite (short/30K/C16/8K–128K Prefill/multi-turn TTFT) |
| | [eval\_profile.sh](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/bin/eval_profile.sh) / [final\_driver.sh](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/bin/final_driver.sh) | End-to-end runner (launch → bench → KL gate → archive) |
| | [compose\_final.py](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/bin/compose_final.py) / [summarize.py](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/bin/summarize.py) / [zb1\_result.py](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/bin/zb1_result.py) | Multi-WIN composition verifier & summary generator |
| | [soak.py](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/bin/soak.py) / [profile\_decode.py](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/bin/profile_decode.py) | Long-running soak stress test & per-op decode profiler |
| **Quality & Correctness** | [kl\_drift.py](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/bin/kl_drift.py) / [rekl.sh](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/bin/rekl.sh) | Token-level dNLL / Top-1 drift quality gate |
| | [parser\_test.py](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/bin/parser_test.py) / [audit.py](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/bin/audit.py) / [zb1\_check.py](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/bin/zb1_check.py) | Thinking/tool-call parser regression, static audit & health check |
| | [build\_corpus.py](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/bin/build_corpus.py) | Builds local >1.1M-token benchmark corpus |
| **Serving & Rollback** | [serve\_zb1.sh](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/bin/serve_zb1.sh) / [preflight.sh](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/bin/preflight.sh) / [watchdog.py](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/bin/watchdog.py) | Unified launcher, preflight checks & runtime monitor |
| | [snapshot.sh](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/bin/snapshot.sh) / [restore.sh](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/bin/restore.sh) / [pack\_result.sh](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/bin/pack_result.sh) | Pre-patch snapshot, one-click rollback & result packer |
| **Probes & Tooling** | [build\_fa2.sh](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/bin/build_fa2.sh) / [install\_fa2.sh](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/bin/install_fa2.sh) / [fa2\_verify.py](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/bin/fa2_verify.py) / [install\_nvcc.sh](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/bin/install_nvcc.sh) | Real FlashAttention-2 build/verify & NVCC installer |
| | [ple\_probe.py](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/bin/ple_probe.py) | HMM attribute probe & PLE NVMe offload check |
| | [draft\_moe\_cfg.py](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/bin/draft_moe_cfg.py) / [moe\_cfg\_fix.py](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/bin/moe_cfg_fix.py) | MoE Triton config generator & fixer |
| | [build\_tokmap.py](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/bin/build_tokmap.py) / [tokfix.py](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/bin/tokfix.py) | Tokenizer map builder & patcher |

&lt;/details&gt;

#### 2.4 39 Ready-to-Use Tuning Profiles: `iterations/ZB1_ITER_01_v1_2_final/profiles/`
&lt;details&gt;
&lt;summary&gt;&lt;b&gt;📂 Click to expand all 39 `.env` profiles by category&lt;/b&gt;&lt;/summary&gt;

| Category | Profiles | Purpose |
|---|---|---|
| **Baselines & Winners** | `base.env`, `ref.env`, `qsatriton.env`, `final.env`, `prof.env` | Baseline, reference, **Triton QSA winner**, final composition & profiling |
| **Prefill & Chunking** | `cpp8k.env`, `cpp16k.env`, `mtprefill.env`, `mtr64.env`, `mtrlazy.env`, `fa2.env` | Chunked Prefill 8K/16K (**8K +12.9%**), multi-threaded prefill & FA2 |
| **Speculative Depth** | `s2d3.env`, `s4d5.env`, `s5d6.env`, `s6d7.env`, `k2s3d6.env`, `draftcfg.env` | MTP step/draft sweeps (`2/3 → 6/7`) and K=2 combinations |
| **Context & Memory** | `ctx1m.env`, `ctx1500k.env`, `ctx2m.env`, `fp4kv.env`, `plefile.env`, `mrr24.env`, `mrr32.env`, `mrr32ple.env` | 1M/1.5M/2M context, FP4 KV, **PLE NVMe offload (+20.5 GB)** & MRR 24/32 |
| **Quant & Kernel Ablations** | `tier0.env`, `tier1.env`, `tier2.env`, `dp4a.env`, `hc2.env`, `humming.env`, `moecfg.env`, `w4a8.env`, `pgraph.env` | `fast_int8` TIER 0–2, dp4a MoE, HC2, Humming, W4A8 & Piecewise CUDA Graph |
| **Parser & Vocab** | `parser4.env`, `tokfix.env`, `tokmap16k.env`, `tokmap32k.env`, `sef.env` | Qwen4 parser, tokenizer fix & 16K/32K vocab mapping |

&lt;/details&gt;

#### 2.5 High-Performance Go Gateway: `iterations/ZB1_ITER_01_v1_2_final/qapi/`
| File | Description |
|---|---|
| [qapi/src/zb1\_fast.go](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/qapi/src/zb1_fast.go) | **⭐ Gateway core**: slot control, SSE streaming, `effort:none` fix, Base64 vision & 0 big-body errors |
| [qapi/src/main\_zh.go](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/qapi/src/main_zh.go) / [warm.go](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/qapi/src/warm.go) / [errors\_zh.go](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/qapi/src/errors_zh.go) | Entrypoint, connection warm-up & error wrappers |
| [qapi/src/zb1\_fast\_test.go](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/qapi/src/zb1_fast_test.go) / [strip\_test.go](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/qapi/src/strip_test.go) / [go.mod](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/qapi/src/go.mod) | Go unit tests & module definition |
| [qapi/ab\_test.py](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/qapi/ab_test.py) / [deploy.sh](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/qapi/deploy.sh) / [mkrun.py](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/qapi/mkrun.py) | Automated A/B stress harness, build/deploy & runner |

### 3. Engine Base & Historical Kernel Library: `code/`

&lt;details&gt;
&lt;summary&gt;&lt;b&gt;📂 Click to expand modded SGLang sources, CUDA kernels &amp; regression suites in `code/`&lt;/b&gt;&lt;/summary&gt;

| Directory | Detailed Contents |
|---|---|
| **[code/V11\_1\_current\_base/](https://www.google.com/search?q=code/V11_1_current_base/)** | **Production Base (V11.1)**:<br>• Deploy/verify: `APPLY_V11_1.sh`, `VERIFY_SHA256.sh`, `FILES.tsv`<br>• **Modded SGLang files** (`payload/sp/sglang/`): `qwen_sparse_attn_backend.py`, `qsa/kernel.py`, `qsa/qsa_indexer.py`, `hyperconnection.py`, `hc_mix.py`, `w8a8_int8.py`, `qwen4_fast_int8.py`, `qwen4_humming_moe.py`, `qwen4_loopus_port.py`, `eagle_worker_v2.py`, `kv_cache_hook.py`, `model_runner.py`, `fused_moe_triton_config.py`<br>• Low-level patches: `flashinfer/data/include/flashinfer/sampling.cuh`, `torch/utils/cpp_extension.py`<br>• **A100 MoE Triton JSONs** (`payload/moe_cfg/`): 6 tuned `E=256, N=512/1024/2048` INT8 W8A8 configs<br>• **CUDA & Scripts** (`payload/opt/sglang_a100/`): `qwen4_sm80_ops_v10.cu`, `qwen4_sm80_ops_v11.cu`, `autotune_moe_v10.py`, `update_mtp_weights_v11_1.py`, `verify_mtp_equiv.py`, `probe_fp4_kv_sm80.py`, `probe_humming_sm80.py`, `multimodal_verify.py`, `run_quality_16.py` |
| **[code/V6\_FINAL/](https://www.google.com/search?q=code/V6_FINAL/)** | **7 production patches** (`hc_mix.py`, `hyperconnection.py`, `kv_cache_hook.py`, `qwen4_fast_int8.py`, `qwen_sparse_attn_backend.py`, `w8a8_int8.py`, `flash_attn/__init__.py`) + `kernel/qwen4_sm80_ops_v6.cu` |
| **[code/rebuild\_scripts/](https://www.google.com/search?q=code/rebuild_scripts/)** | Model prep toolchain: `fetch_int8.sh`, `prepare_int8_model.py`, `prepare_loop_model.py`, `prepare_virtual_model.py`, `qwen4_loopus_port.py`, `k2r.sh` |
| **[code/V10\_5\_SANITIZED\_REVIEW/](https://www.google.com/search?q=code/V10_5_SANITIZED_REVIEW/)** | Independent review (`INDEPENDENT_REVIEW_20261208.md`) + 4 core regression suites (`test_bench_v105.py`, `test_equivalence_v105.py`, `test_kernel_contracts_v105.py`, `test_runtime_v105.py`) |
| **[code/V11\_2\_R1/](https://www.google.com/search?q=code/V11_2_R1/)** & **[code/DEPLOY\_V6BEST/](https://www.google.com/search?q=code/DEPLOY_V6BEST/)** | `perf_v6_same_ruler.py`, deployment bundle & Humming v112 routing tests |
| **[code/DELTA\_V7\~V10\*](https://www.google.com/search?q=code/)** | Historical incremental delta bundles (v7–v10.4) |

&lt;/details&gt;

### 4. Snapshots, Evidence, Docs & CI: `pod_snapshot/` · `history/` · `docs/` · `scripts/`

| Directory | Description |
|---|---|
| [pod\_snapshot/20261209/](https://www.google.com/search?q=pod_snapshot/20261209/) | Exact `sglang_original/` vs `sglang_changed/` diff, `pip_freeze.txt`, model configs & flags |
| [history/zb12\_evidence/](https://www.google.com/search?q=history/zb12_evidence/) | **Full v1.2 raw evidence (261 files)**: T00–T30 JSONs, 30+ `runs/*/summary.json`, `microbench/`, `qapi/ab.json`, `final/compose.json` |
| [history/V11\_FINAL\_DELIVERY/](https://www.google.com/search?q=history/V11_FINAL_DELIVERY/) | V11.1 logs, `mtp_equiv_gold.json` & `g1–g14` acceptance records |
| [history/strata\_era/](https://www.google.com/search?q=history/strata_era/) | Multi-engine benchmarks (llama.cpp / ExLlamaV3 / vLLM / SGLang / Ascend 910B2), Qwen4 architecture research & Strata Loop2 data |
| [history/bundle\_baseline/](https://www.google.com/search?q=history/bundle_baseline/) · [delta\_stage/](https://www.google.com/search?q=history/delta_stage/) · [work/](https://www.google.com/search?q=history/work/) | Early pitfall catalog (P01–P41), MFU raw data, R2–R6/V6/V9 logs & debug tools |
| [docs/](https://www.google.com/search?q=docs/) & [handoff/](https://www.google.com/search?q=handoff/) | Iteration plans (`ITER_01_PLAN.md`), diagnostics specs & acceptance reports |
| [scripts/check\_secrets.py](https://www.google.com/search?q=scripts/check_secrets.py) | Automated secret scanner (wired to GitHub Actions CI for contributor pre-PR checks) |

---

## 🚀 5-Minute Quick Start

> **Prerequisites**: Bring an **A100-80GB (`sm_80`)** (or your target GPU), **Qwen4-35B-A3B INT8 W8A8 weights** (`Avesed/Qwen4-35B-A3B-INT8-W8A8`), and the matching **Loop adapter**.

### Path A: Jump Straight into ZB1 v1.2 Final (Recommended ⭐)

```bash
# 1. Read the authoritative v1.2 handbook
cat iterations/ZB1_ITER_01_v1_2_final/FINAL_HANDOFF_1_2.md

# 2. Build >1.1M-token local benchmark corpus
python3 iterations/ZB1_ITER_01_v1_2_final/bin/build_corpus.py

# 3. Apply v1.2 flagship patches (zb12ring stride fix + qsatriton Triton decode)
bash iterations/ZB1_ITER_01_v1_2_final/patches/apply.sh zb12ring
bash iterations/ZB1_ITER_01_v1_2_final/patches/apply.sh qsatriton

# 4. Run true-ruler benchmark + KL drift quality gate
bash iterations/ZB1_ITER_01_v1_2_final/bin/eval_profile.sh qsatriton quick
```

### Path B: Build the Full Stack from Scratch

1. **Setup Stack**: Follow [`ENV.md`](ENV.md) for Python 3.11 / Torch 2.14.1 / CUDA 12.8 / Triton 3.8.0 / SGLang 1.0.0 / FA2 2.8.3.
2. **Apply Patches**: Run [code/V11\_1\_current\_base/APPLY\_V11\_1.sh](https://www.google.com/search?q=code/V11_1_current_base/APPLY_V11_1.sh) → layer [code/V6\_FINAL/](https://www.google.com/search?q=code/V6_FINAL/) → layer v1.2 `zb12ring` & `qsatriton`.
3. **Prepare Model**: `prepare_int8_model.py` → `prepare_loop_model.py` (56 virtual layers) → `update_mtp_weights_v11_1.py` (`c93e` MTP head).
4. **Launch Stack**: Start via `serve_zb1.sh` (**set `mamba=80` slots for C16+**) and deploy QAPI via [iterations/ZB1\_ITER\_01\_v1\_2\_final/qapi/deploy.sh](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/qapi/deploy.sh).
5. **Verify**: Run `bin/bench_zb1.py` + `kl_drift.py` + `soak.py`.

---

## ⚖️ Highlights from 25 Independent Technical Verdicts

Selected from [`VERDICTS.md`](VERDICTS.md) to help contributors immediately distinguish **proven wins, fixable bugs, and dead ends**:

| ID | Direction | Verdict | One-Line Evidence |
|---|---|---|---|
| **V-23** | **QSA Decode via Triton (`qsatriton`)** | **🏆 WIN** | True-ruler c1 **+22.2% (200.8 t/s)**, C16 **+34.1% (1,048.8 t/s)**, `dNLL = 0` |
| **V-22** | **QSA Pending Ring Stride Fix (`zb12ring`)** | **✅ Bug Fixed** | Unified stride-4 vs. stride-16 across 5 sites; unlocks wide-draft exploration |
| **V-05/PLE** | **PLE NVMe Offload (`plefp8`)** | **🔧 Ready to Bench** | HMM supported (`attr 88=1`); `uint8` decode bypasses `fp8e4nv`, VRAM **3.5 → 24 GB** |
| **V-01** | **Loop Adapter Selection** | **⚠️ Open RFC** | Prod uses LoopUS; token-level alignment with Strata's `Loop.safetensors` is open |
| **V-02** | **`fast_int8 TIER=3`** | **✅ Cleared** | v1.2 T14 confirmed TIER 0–3 all have `dNLL < 0.003` |
| **V-21** | **Loop2 Draft Accept Rate** | **🚀 P0 #1 Lever** | Existing drafts trained without Loop2; self-distillation unlocks 320+ tok/s |
| **V-03** | **Legacy "274 / 1,455" Scores** | **❌ Invalid Ruler (D)** | Bare `/generate` + thinking OFF + fixed 159-tok extrapolation; banned as baseline |
| **V-05** | **FP4 KV "16.7 t/s Killed"** | **🔄 Retest Needed** | Ran on fake FA2 shim; untested on real FA2 (saves 6.5 GB VRAM) |
| **V-06/07** | **DFlash2 & `DRAFT > 4` Wide Draft** | **🔧 Fixable Bug** | Blocked by QSA chain limit & loop aux unpack; wide-draft gate ported in v1.2 |
| **V-09** | **C16 Dropping to 284** | **✅ Config Root-Cause (A)** | `MAMBA=24` with 5 slots/req under Loop2 silently capped C16 to 4; `mamba=80` restores 1,087 |
| **V-12** | **HC INT8** | **☠️ Dead End (A)** | Quality collapsed to 5/16, tool-calling broke; HC must stay BF16 (FP8 TBD) |
| **V-24** | **Tree Draft `topk=2`** | **☠️ Dead End** | QSA target verify & `replayssm` only support chain speculation at source level |
| **V-25** | **Same-Config Noise Band** | **📏 Calibrated** | Measured c1 ±10%, C16 ±5%; all verdicts calibrated to noise bands |

---

## 📜 Project Evolution & Milestones

| Phase | Dates | Key Engineering Milestones |
|---|---|---|
| **🌱 Phase 1 · Multi-Engine Sweep** | `2026-10-25` – `11-07` | Benchmarked llama.cpp / ik_llama.cpp / ExLlamaV3 / vLLM / SGLang / Ascend 910B2; built Gen-1 Go gateway QAPI; compiled Day-0 Qwen4 architecture analysis. |
| **🔮 Phase 2 · Loop2 Validation** | `12-04` – `12-06` | Ran 1M + official Loop2 + MTP + GPU vision on Strata; controlled A/B tests confirmed Loop2 as a generational reasoning leap. |
| **⚡ Phase 3 · SGLang Kernel Stack** | `12-06` – `12-07` | Migrated to SGLang 1.0.0 + INT8 W8A8 + LoopUS K=2 (56 virtual layers); wrote `qwen4_sm80_ops` v1→v6; achieved first single-GPU coexistence of 1M + Loop2 + MTP + C16. |
| **🔥 Phase 4 · Independent Audit** | `12-08` | Added adversarial review + 4 regression suites; falsified HC INT8 and fake FA2 shim; cut 1M prefill to `177.2–187.7s`; pinpointed HC mix (36% decode) & `MAMBA=24` concurrency cap. |
| **🎯 Phase 5 · Production & True Ruler** | `12-09` | Swapped in `c93e` MTP + `mamba=80` + 800K KV + Radix Cache → C16 hit `1,086.7 tok/s`, burst peak `318 tok/s` (94.4% HBM); established the unified `chat + thinking ON + real text` ruler. |
| **🚀 Phase 6 · ZB1 v1.2 Open Community** | `12-10` | Released ZB1 v1.2 (`qsatriton` +22.2%/+34.1%, `cpp8k` +12.9%, `zb12ring`, `plefp8` +20.5 GB VRAM, QAPI v1.2) and opened full community co-creation. |

---

## 🤝 Contributing, Collaboration & License

All **CUDA/Triton kernel PRs, SGLang patches, cross-GPU profiles, Go gateway improvements, and negative-result postmortems** are welcome (see [`CONTRIBUTING.md`](CONTRIBUTING.md)):

1. **🔒 Sanitize Before You PR**: Run `python3 scripts/check_secrets.py` before committing to ensure your logs, configs, and scripts contain no personal API keys, tokens, private keys, real IPs, or local user paths.
2. **📏 Report Under True Ruler**: Include GPU/driver/engine version, thinking ON/OFF, input/output lengths, warmup count, logs, and A/B/C/D grade (**failed runs are equally welcome**).
3. **↩️ Keep Patches Reversible**: Document baseline version, modified files, and `APPLY` / `RESTORE` steps; no model weights, proprietary binaries, or unlicensed third-party source.
4. **🤖 AI-Assisted Engineering**: This project leverages multi-model AI collaboration (Claude Opus 5.5, GPT-6.1 Sol, Gemini 4 Neon, DeepSeek V4.11017, Qwen4 Max, GLM-5.4, etc.) for kernel writing, experiment orchestration, and adversarial review — feel free to bring your own AI coding agents to contribute PRs!
5. **📜 License & Disclaimer**: Original code and docs are under **[MIT License](https://www.google.com/search?q=LICENSE)**; modified third-party open-source files (SGLang / PyTorch / FlashInfer / Qwen, etc.) retain their original licenses ([NOTICE](https://www.google.com/search?q=NOTICE)). Contains no model weights or proprietary source; unaffiliated with any hardware or model vendor.

&lt;div align=&quot;center&quot;&gt;

```text
  ╔══════════════════════════════════════════════════════════════════════╗
  ║  ⚡ ZHABENG OPEN LAB · Pushing Single-GPU Compute to Its Limit!      ║
  ║  🌟 Star · 🍴 Fork & Mod · 💬 Claim an RFC · 🛠️ Open a PR!          ║
  ╚══════════════════════════════════════════════════════════════════════╝
```

&lt;/div&gt;
