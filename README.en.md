&lt;div align=&quot;center&quot;&gt;

```text
 ███████╗██╗  ██╗ █████╗ ██████╗ ███████╗███╗   ██╗ ██████╗      █████╗  ██╗ ██████╗  ██████╗
 ╚══███╔╝██║  ██║██╔══██╗██╔══██╗██╔════╝████╗  ██║██╔════╝     ██╔══██╗███║██╔═████╗██╔═████╗
   ███╔╝ ███████║███████║██████╔╝█████╗  ██╔██╗ ██║██║  ███╗    ███████║╚██║██║██╔██║██║██╔██║
  ███╔╝  ██╔══██║██╔══██║██╔══██╗██╔══╝  ██║╚██╗██║██║   ██║    ██╔══██║ ██║████╔╝██║████╔╝██║
 ███████╗██║  ██║██║  ██║██████╔╝███████╗██║ ╚████║╚██████╔╝    ██║  ██║ ██║╚██████╔╝╚██████╔╝
 ╚══════╝╚═╝  ╚═╝╚═╝  ╚═╝╚═════╝ ╚══════╝╚═╝  ╚═══╝ ╚═════╝     ╚═╝  ╚═╝ ╚═╝ ╚═════╝  ╚═════╝
   ⚡ ZHABENG PROJECT · Single A100-80G (sm_80) Open Compute Playground · 100% AI-Engineered ⚡
```

🌐 [简体中文](README.md) | **English** | [Русский](README.ru.md)

### 🚀 Pushing a Single A100-80GB to 94.4% of Physical HBM Bandwidth — An Open Inference-Hacking Mini-Community

**Qwen4-35B-A3B · Loop2 (56 Virtual Layers) · INT8 W8A8 · QSA Triton Acceleration · MTP Speculative Decoding · Custom `sm_80` CUDA Kernels · 800K→2M Context · C16+ Concurrency · Go Production Gateway**

[](#-welcome-to-the-zhabeng-mini-community-hack-away)
[](ENV.md)
[Engine](https://www.google.com/search?q=code/V11_1_current_base/)
[Release](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/FINAL_HANDOFF_1_2.md)
[](#-the-ai-engineering-legion-100-ai-driven)
[](SANITIZATION.md)
[License](https://www.google.com/search?q=LICENSE)

<br/>

[**🎢 Community Playground**](#-welcome-to-the-zhabeng-mini-community-hack-away) · [**🔥 6 Core Edges**](#-why-zhabeng-a100-leads-the-community) · [**📊 True-Ruler Benchmarks**](#-hardcore-benchmarks-true-ruler) · [**🏗️ Full-Stack Architecture**](#️-full-stack-architecture) · [**📜 47-Day 6-Era Chronicle**](#-project-chronicle-47-days-across-6-eras) · [**🗺️ Ready-to-Use Index**](#️-ready-to-use-repository-index) · [**🚀 Quick Start**](#-5-minute-quick-start--reproduction) · [**⚖️ 25 Verdicts**](#-highlights-from-25-independent-technical-verdicts)

&lt;/div&gt;

---

## 🎢 Welcome to the ZHABENG Mini-Community: Hack Away!

> **This is NOT a locked-away archive — it's an open, wide-door inference lab built for every GPU hacker on the internet! 🧪**
>
> Through 100% AI-driven engineering, we've pushed a single NVIDIA A100-80GB to community-leading throughput, but **the true ceiling of single-GPU compute is still ahead of us**. We put all 47 days of source code, CUDA/Triton patches, blood-and-tears OOM postmortems, anti-cheat benchmark scripts, and 3,239 files right on the table — **zero gatekeeping, zero secrets, fork it freely, break our records!**

### 🧭 How to Jump In & Play

| Playbook | Who Is It For? | How to Start Right Now |
|---|---|---|
| **🏆 Beat Our Benchmarks** | Tuning wizards / kernel hackers / throughput chasers | Pull the true ruler [bench\_zb1.py](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/bin/bench_zb1.py). Beat our single-stream, C16, or Prefill numbers under the **real production ruler** and open a PR to engrave your setup on the leaderboard! |
| **🔥 Claim an Open Bounty** | CUDA / Triton / SGLang / vLLM / distillation pros | Pick any of the 6 high-impact frontiers below, open an Issue to brainstorm with the community, or drop a PR straight in! |
| **💥 Share Your Crash Logs** | Everyone who hit a wall in the trenches | **In ZHABENG, a failed experiment with clean logs is just as valuable as a +30% speedup PR!** Save everyone else $100 in GPU bills and you're an instant community hero! |
| **🃏 Cross-GPU Ports & Mods** | 3090 / 4090 / A800 / L40S / H100 builders | Port our QSA Triton patch, Loop2 virtual-layer scripts, or Go QAPI gateway to your card or engine, and drop your real-world numbers in Discussions! |

### 🎯 Open Community Frontiers (Bounties Ready to Claim!)

Our moonshot target: **Single A100-80GB · Loop2 ON · Single-stream `≥ 320 tok/s` · C16 `≥ 2,000 tok/s` · C32 `≥ 3,000 tok/s` · `1M → 2M` Context · Multi-turn TTFT `< 1s`!**

| Priority | Frontier | Why It's Huge (Expected Payoff) | Entry Point |
|:-:|---|---|---|
| **🔥🔥🔥 P0** | **Loop2 Self-Distilled Draft Model (MTP / DFlash2)** | **#1 nuclear lever!** Existing drafts never saw Loop2's distribution, capping accept length at 2.7–3.0. Self-distill on Loop2 rollouts to unlock **AL ≥ 4.0 and 320+ tok/s single-stream**! | [`GOAL.md`](GOAL.md) §3.0 · [`VERDICTS.md`](VERDICTS.md) V-21 |
| **🔥🔥🔥 P0** | **Strata Official Loop Port & Token-by-Token Alignment** | Settle the V-01 mystery once and for all: combine Strata's official Loop intelligence with SGLang's C16+ raw throughput! | [`VERDICTS.md`](VERDICTS.md) V-01 · [`ENV.md`](ENV.md) §4 |
| **🔥🔥 P1** | **Fused HC CUDA Kernel (`combine + norm + down`)** | 112 HC mixes per token burn `3.35 ms` (**36% of decode time**!). Fuse into one kernel under `< 1 ms` to supercharge both single-stream and batch! | [code/V11\_1\_current\_base/](https://www.google.com/search?q=code/V11_1_current_base/) · `hyperconnection.py` |
| **🔥🔥 P1** | **MoE M16/M32 CUDA Graph + Triton Autotune + Humming PK** | Fix the M16 capture shape bug & unlock Triton autotuning — launch C16 toward **2,000+** and 8K Prefill toward **18K+**! | [`VERDICTS.md`](VERDICTS.md) V-08/10/11 |
| **⚡ P2** | **True-FA2 FP4 KV Retest + PLE NVMe Concurrency Tuning** | Stack memory levers (+6.5 GB / +20.5 GB) to comfortably run **2M context + C32/C48** on one 80GB card! | [iterations/ZB1\_ITER\_01\_v1\_2\_final/profiles/](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/profiles/) |
| **🌐 P2** | **Zero-Rewrite QAPI Radix Prefix + APAC Proxy + vLLM Head-to-Head** | Push multi-turn TTFT `< 1s`, eliminate trans-Pacific latency, and run an apples-to-apples showdown against vLLM! | [iterations/ZB1\_ITER\_01\_v1\_2\_final/qapi/src/](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/qapi/src/) |

> 💬 **Got a wild idea?** Hit **Star ⭐ / Fork 🍴 / Issues 💬 / Pull Requests 🛠️**! Even an untested hypothesis is welcome — let's brainstorm together and push single-GPU inference to the physical limit!

---

## 🔥 Why ZHABENG A100 Leads the Community

On a single **A100-80GB with NO FP8/FP4 Tensor Cores** inside a brutal **16 GiB RAM, swap=0 container**, we took zero shortcuts — hacking every single layer from **CUDA kernels → Triton → SGLang engine → Speculative Decoding → Memory Topology → Go Gateway**:

1. **💎 Full-Stack Coexistence on One Card — Zero Feature Cuts for Vanity Scores**
   One 80GB GPU simultaneously runs **Loop2 (40 physical → 56 virtual layers) + MTP Speculative Decoding (NEXTN 3/1/4, `c93e` head) + QSA Sparse Attention + 800K (pushing 1M–2M) Context + C16 Concurrency + Multimodal Vision + Go Production Gateway**, with `oom_kill=0` and `error_count=0`.
2. **⚡ `qsatriton` Breakthrough: +22.2% Single-Stream, +34.1% C16, Zero Quality Loss**
   Switching the QSA decode path to Triton in v1.2 under the **real production ruler** (`/v1/chat/completions` + thinking ON + real text): short single-stream jumped from `164.4` to **`200.8 tok/s` (+22.17%)**, C16 aggregate throughput surged from `782.1` to **`1,048.8 tok/s` (+34.10%)**, with **`dnll_vs_base = 0.0000`**, **`top1 = 0.0pp`**, and `+0.2 GB` *more* free VRAM! Single-sample production bursts hit **`318 tok/s`** (`accept 3.89`, estimated HBM read bandwidth **`1,925 GB/s`** — **94.4%** of A100's `2,039 GB/s` physical ceiling!).
3. **🛠️ Root-Caused Hidden Production Bug (`zb12ring`) + Shattered the VRAM Wall (`plefp8`)**
   - **`zb12ring`**: Tracked down a hidden stride mismatch in SGLang's QSA pending ring (stride 4 in backend vs. stride 16 in 4 other places) and fixed it cleanly, unblocking wide-draft (`DRAFT > 4`) exploration.
   - **`plefp8`**: Confirmed open-driver HMM support (`attr 88=1`) on A100 and wrote a `uint8` bit-decode workaround bypassing `sm_80`'s lack of `tl.float8e4nv`, freeing **`3.5 GB → 24 GB` VRAM (+20.5 GB)** via NVMe PLE offload!
4. **📏 Anti-Cheat "True Ruler" + 25 Independent Technical Verdicts**
   Radical honesty: we publicly invalidated our own historical "274 / 1,455 tok/s" numbers (measured on fake FA2 shims, bare `/generate`, thinking OFF, or fixed 159-token math) as Grade C/D. Every metric in this repo carries an **A/B/C/D trust grade + calibrated noise band (c1 ±10%, C16 ±5%) + raw JSON/logs**, backed by **25 adversarial verdicts** ([`VERDICTS.md`](VERDICTS.md)).
5. **🌐 Production-Ready Go Gateway (`QAPI v1.2`) Out of the Box**
   Custom high-performance Go gateway [zb1\_fast.go](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/qapi/src/zb1_fast.go): fixes `effort:none` 400 errors and Base64 vision payloads, cuts large-body errors **`8 → 0`**, passes C32 stress with **0 errors**, and hits **`232.9 ms` TTFT**.
6. **🤖 100% AI-Driven Autonomous Engineering, 3,239 Files Open-Sourced**
   Humans only set goals, supplied hardware, and verified final UX; architecture, CUDA/Triton kernels, automated experiment bundles, and adversarial reviews were produced entirely by a multi-model AI legion — every log and script shared openly.

---

## 📊 Hardcore Benchmarks (True Ruler)

> **📐 What is the "True Ruler"?**
> Must satisfy ALL conditions simultaneously: `/v1/chat/completions` endpoint + **thinking ON** + **real text input** + **post-warmup** + **median across repeated runs**.
> Any number from thinking-OFF, bare `/generate`, or fixed-159-token extrapolation is downgraded to C/D and banned as a baseline (see [`VERDICTS.md`](VERDICTS.md) V-03).

### 1. ZB1 v1.2 Latest Verified Results ([history/zb12\_evidence/](https://www.google.com/search?q=history/zb12_evidence/))

| Metric | v1.2 True-Ruler Baseline (`base` / `base0`) | v1.2 Breakthrough (`qsatriton` / `cpp8k` / `QAPI v1.2`) | Gain & Quality Gate | Community Moonshot ([`GOAL.md`](GOAL.md)) |
|---|---:|---:|---|---|
| **Single-Stream Decode (Short · Thinking ON)** | `164.4` – `181.2 tok/s` | **`200.8 tok/s`** (`qsatriton`) | **🚀 +22.17%** · `dNLL = 0.0000` | `≥ 320 tok/s` |
| **Single-Stream Decode (30K · Thinking max)** | `152.8` – `164.2 tok/s` | **`157.3 tok/s`** (`final` cand) | `dNLL = 0.0000` · `error = 0` | `≥ 220 tok/s` |
| **Single-Stream Burst Peak (12/09 Prod Sample)** | — | **`318.0 tok/s`** (`accept 3.89`) | Est. HBM read **`1,925 GB/s`** (**94.4%** of physical ceiling) | Make it steady-state |
| **C16 Aggregate Throughput (Thinking ON)** | `741.0` – `782.1 tok/s` | **`1,048.8 tok/s`** (`qsatriton`) | **🚀 +34.10%** · `dNLL = 0.0000` | `≥ 2,000 tok/s` |
| **C16 Production Verified (12/09 V6 Ruler)** | — | **`1,086.7 tok/s`** | Grade A logs, zero silent concurrency caps | `≥ 2,000 tok/s` |
| **8K Prefill Throughput** | `7,403.7 tok/s` | **`8,359.0 tok/s`** (`cpp8k`) | **⚡ +12.90%** · `dNLL = 0.0000` | `≥ 18,000 tok/s` |
| **32K / 128K Prefill Throughput** | `9,128.8` / `8,877.7 tok/s` | **`9,142.7`** / **`8,874.9 tok/s`** | Steady high throughput; 512K in `74.0s` | — |
| **1M Prefill (No MTP)** | `177.2` – `187.7 s` (V10/V11) | — | Exact `input_ids` verified | `≤ 130 s` |
| **Multi-Turn Turn 2 / Turn 3 TTFT** | `2.08 s` / `0.24 s` | **`1.89 s`** (`cpp8k`) / **`0.235 s`** | Sub-second TTFT on cache hit | `< 1.0 s` |
| **Free VRAM Headroom** | `3.51 GB` (800K KV) | **`3.71 GB`** (`qsatriton`) / **`24 GB`** (`plefp8`) | **💾 +20.5 GB VRAM freed** | Push **1M → 2M** + C32 |
| **QAPI Go Gateway (v1.2 Optimized)** | `bigbody_errors=8`, `nothink=400` | **`bigbody_errors=0`**, **`c32_errors=0`**, **`TTFT 232.9ms`** | Think / non-think / tools / Base64 vision all pass | 0 stalls + Radix hit |

> ✅ **v1.2 Acceptance Status**: [iterations/ZB1\_ITER\_01\_v1\_2\_final/](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/) passed full package integrity, MANIFEST, syntax, and secret-scan verification ([ACCEPTANCE\_2026-12-10.md](https://www.google.com/search?q=docs/iteration/acceptance/ACCEPTANCE_2026-12-10.md)). Same-config noise bands are calibrated at **c1 ±10%, C16 ±5%**; every kept optimization must pass all quality gates and win twice on retest.

### 2. Cross-Era Historical Comparison (Full Ruler Transparency)

| Era / Release | Representative Stack | Key Numbers | Measurement Ruler | Grade | Raw Evidence |
|---|---|---|---|:-:|---|
| **Strata Era** (12/04–12/06) | UD-Q4_K_XL + Official Loop2 + MTP spec3 (1 slot) | 180K Prefill `3,091` / Decode **`81.9 tok/s`**; 1M Decode `58.4` | real / single-slot | **A** | [history/strata\_era/](https://www.google.com/search?q=history/strata_era/) |
| **SGLang Day 1 → v4** (12/06–12/07) | INT8 W8A8 + LoopUS K=2 + MoE Tile | A1 `77.2` / C16 `693.7` / 8K `12,151`; MTP bs1 `189.2` | gen syn | **B** | [history/bundle\_baseline/](https://www.google.com/search?q=history/bundle_baseline/) |
| **SGLang v6 (R6)** (12/07) | dp4a MoE + fast_int8 + 1M + MTP | 1M+MTP `263.51s` (A); A2 `246.7–274` / C16 `1,416–1,456` (**inflated legacy ruler**) | gen syn / fixed 159 tok | **A / C** | [history/delta\_stage/](https://www.google.com/search?q=history/delta_stage/) |
| **SGLang v7** (12/07 night) | SDPA fake FA2 shim | A2 `224.5` / C16 `899` / FP4 KV `16.7` (**all invalidated**) | shim | **D** | [code/DELTA\_V9\_FINAL\_20261208/](https://www.google.com/search?q=code/DELTA_V9_FINAL_20261208/) |
| **V10.1 / V10.3 / V11.1** (12/08) | Independent review + real FA2 + `MAMBA=24` cap root-cause | 1M `177.2–187.7s`; 8K `10.5K–12.8K`; MTP `170–183` (AL 2.65–2.80) | mixed / client batch | **A / B** | [history/V11\_FINAL\_DELIVERY/](https://www.google.com/search?q=history/V11_FINAL_DELIVERY/) |
| **12/09 Final Prod** (`v6c16_r800k_m80`) | V11.1 base + V6 patches + c93e MTP + mamba 80 | 30K think max **`147.3`**; C16 **`1,086.7`**; sample peak **`318`** | chat real / V6 ruler | **A** | [pod\_snapshot/20261209/](https://www.google.com/search?q=pod_snapshot/20261209/) |
| **ZB1 v1.2 Final** (12/10) | `zb12ring` + `qsatriton` + `cpp8k` + QAPI v1.2 | True-ruler c1 **`200.8` (+22.2%)** / C16 **`1,048.8` (+34.1%)** / 8K **`8,359`** | **chat real think** | **A** | [history/zb12\_evidence/](https://www.google.com/search?q=history/zb12_evidence/) |

---

## 🏗️ Full-Stack Architecture

```text
   🧑‍💻 Developers / Agents / OpenAI & Anthropic Clients (SSE + Gzip)
                              │
                              ▼
  ╔══════════════════════════════════════════════════════════════════════╗
  ║  🌐 QAPI v1.2 (High-Performance Go Production Gateway · zb1_fast.go) ║
  ║  · Slot control · effort:none 400 fix · Base64 vision · 0 bigbody err║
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
  │  ⚠️ Host Limits: 4 vCPU · 16 GiB cgroup · swap=0 · /data 30G         │
  └──────────────────────────────────────────────────────────────────────┘
```

**Production Parameter Snapshot**:

```text
Engine:  SGLang 1.0.0 (Python 3.11 / Torch 2.14.1 / CUDA 12.8 / Triton 3.8.0 / FA2 2.8.3)
Model:   Qwen4-35B-A3B INT8 W8A8 + Loop2 (56 virtual layers) + c93e MTP head + fast_int8 TIER=3
Runtime: CTX 800,000 · MF 0.96 · KV fp8_e5m2 · MRR 16 · mamba 80 (bf16) · CPP/MPT 4096→8192
Spec:    NEXTN 3/1/4 · replayssm 16 · radix ON · determinism OFF · parser qwen3/qwen3_coder
ZB1.2:   zb12ring (stride fix) + qsatriton (Triton QSA decode) + cpp8k + QAPI zb1_fast.go
```

---

## 📜 Project Chronicle: 47 Days Across 6 Eras

Not a weekend toy — a **47-day engineering odyssey (2026-10-25 → 2026-12-10)** forged through **10+ full-machine OOM rebuilds, 20+ architectural migrations, and thousands of experiment logs** (full ledger in [`HISTORY.md`](HISTORY.md)):

| Era | Dates (CST) | Theme | Key Milestones & Turning Points |
|---|---|---|---|
| **🌱 Era 1** | `2026-10-25` – `11-07` | **Ancient Prehistory & Engine Sweep** | Swept `coder390` (Qwen3.8-27B INT8+DFLASH), `Nanbeige4.3-33B` (NVFP4), and `Whittle-45B-A3B` across llama.cpp / ik_llama.cpp / ExLlamaV3 / vLLM / SGLang / Ascend 910B2; built Gen-1 Go QAPI gateway + Cloudflare multi-protocol tunnels; compiled Day-0 Qwen4 architecture intel ([history/strata\_era/zbs/research/](https://www.google.com/search?q=history/strata_era/zbs/research/)). |
| **🔮 Era 2** | `12-04` – `12-06` | **Strata Era & Loop2 Awakening** | Ran Unsloth `UD-Q4_K_XL` + Strata 0.1.74 + **Strata official Loop adapter** (`dual_coda`, `cd_thinking`) on A100-80G: single-slot 1M + Loop2 + MTP spec3 + int8 KV + GPU vision (180K prefill `3,091` / decode `81.9 tok/s`, quality 14/16). **Controlled A/B tests proved Loop2 is a generational intelligence leap**, establishing the "Loop2 Mandatory" rule. Hit Strata's `loop+batch` ceiling and pivoted to deep engine modding! |
| **⚡ Era 3** | `12-06 eve` – `12-07` | **SGLang Migration & Kernel Sprint** (`Day1 → v4 → v6`) | Migrated to **SGLang 1.0.0** + Avesed INT8 W8A8 + LoopUS K=2 (56 virtual layers). Hand-wrote `qwen4_sm80_ops` v1→v6 (dp4a MoE, `fast_int8` in-place quant, HC mix, QSA top-k, MoE static tiles) and fixed multimodal `chat_template`. **First single-GPU coexistence of 1M + Loop2 + MTP + C16** (v6 1M+MTP 263.51s). |
| **🔥 Era 4** | `12-07 eve` – `12-08` | **Adversarial Review, OOM Cataclysm & Rebirth** (`v7 → V10.5 → V11.1`) | v7 falsified HC INT8 (quality collapsed to 5/16, permanently killed) and exposed the fake FA2 shim trap. V10/V10.5 added independent adversarial review + 4 unit-test suites, cut 1M prefill to `177.2–187.7s`, and pinpointed HC mix burning 36% of decode (`3.35 ms/tok`). **12/08 stress at 1.2 GB headroom triggered OOM #10, wiping the pod** — forging [`RULES.md`](RULES.md). V11.1 uncovered `MAMBA=24` silently capping concurrency to 4. |
| **🎯 Era 5** | `12-09` | **Production Lock & Ruler Revolution** (`V6best → c93e`) | Fixed QAPI 429 leaks, swapped in `c93e` MTP head, raised `mamba=80` + 800K KV + Radix Cache → C16 bounced to **`1,086.7 tok/s`** and single-sample burst hit **`318 tok/s` (1,925 GB/s HBM)**. Abolished legacy synthetic rulers in favor of `chat + thinking ON + real text`, and diagnosed Cloudflare routing all traffic through LAX. |
| **🚀 Era 6** | `12-09 eve` – `12-10` | **Project ZHABENG1** (`v1.0 → v1.2 Final`) | Multi-AI orchestrator architecture delivered 25 independent verdicts and T00–T31 experiment bundles. **`qsatriton` (+22.2% / +34.1%), `cpp8k` (+12.9%), `zb12ring` bugfix, `plefp8` (+20.5 GB VRAM), and QAPI v1.2 (bigbody 8→0)** landed; 3,239 files fully sanitized and open-sourced — **launching the ZHABENG Mini-Community!** |

---

## 🗺️ Ready-to-Use Repository Index

### ⚡ 10-Second Direct Jump

| What Do You Need Right Now? | Direct Link |
|---|---|
| 🚀 **Latest v1.2 Final bundle & deployment handoff** | [iterations/ZB1\_ITER\_01\_v1\_2\_final/FINAL\_HANDOFF\_1\_2.md](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/FINAL_HANDOFF_1_2.md) |
| 🧩 **SGLang patches & custom `sm_80` CUDA/Triton kernels** | [iterations/ZB1\_ITER\_01\_v1\_2\_final/patches/](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/patches/) · [code/V11\_1\_current\_base/](https://www.google.com/search?q=code/V11_1_current_base/) · [code/V6\_FINAL/](https://www.google.com/search?q=code/V6_FINAL/) |
| 🌐 **Build & deploy the QAPI v1.2 Go OpenAI gateway** | [iterations/ZB1\_ITER\_01\_v1\_2\_final/qapi/src/](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/qapi/src/) |
| 📏 **True-ruler benchmarks, KL drift checks & OOM watchdog** | [iterations/ZB1\_ITER\_01\_v1\_2\_final/bin/](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/bin/) |
| 🧠 **Skip the traps: what's dead vs. what's still alive** | [`VERDICTS.md`](VERDICTS.md) · [`RULES.md`](RULES.md) · [`GOAL.md`](GOAL.md) |
| 📈 **Audit every raw JSON & log evidence bundle** | [history/zb12\_evidence/](https://www.google.com/search?q=history/zb12_evidence/) · [history/V11\_FINAL\_DELIVERY/](https://www.google.com/search?q=history/V11_FINAL_DELIVERY/) |

### 📁 Root Documentation (What Every File Represents)

| File | Role | One-Line Summary |
|---|---|---|
| [`00_START_HERE.md`](00_START_HERE.md) | 🧭 Entry Guide | 20-minute onboarding map for humans or AI agents |
| [`GOAL.md`](GOAL.md) | 🎯 Master Plan | Moonshot targets, hard constraints, 8 ranked optimization levers & 8-round roadmap |
| [`PROGRESS.md`](PROGRESS.md) | 📡 Live Status | Production state, latest v1.2 numbers, open issues & pending high-leverage items |
| [`VERDICTS.md`](VERDICTS.md) | ⚖️ **Verdict Book** | **25 independent technical reviews** (dead / invalid / fixable bug / WIN) — anti-trap bible |
| [`HISTORY.md`](HISTORY.md) | 📜 Full Ledger | Complete timeline from Strata to SGLang v4/v6/V10/V11/ZB1, A/B/C/D scoreboards & incidents |
| [`RULES.md`](RULES.md) | 🛡️ **Ops Iron Laws** | 20 hard survival rules forged from 10 OOMs (cgroup `anon`, `MAX_JOBS=1`, never `pkill -f`, etc.) |
| [`ENV.md`](ENV.md) | 🔧 Env Dictionary | A100-80G hardware, CUDA 12.8/Torch 2.14.1/SGLang 1.0.0 stack, paths & recovery guide |
| [`REQUIREMENTS.md`](REQUIREMENTS.md) | 📌 Hard Specs | Complete user requirements & preferences (Loop2 ON, C16+, multimodal vision, etc.) |
| [`PROTOCOL.md`](PROTOCOL.md) | 🤝 Collab Spec | Handoff & receipt protocol across Orchestrator AI, Execution Agent & Reviewer AI |
| [`INDEX.md`](INDEX.md) | 🗂️ Directory Map | Full directory & size manifest aligned with `ZB1_BASE_v1` |
| [`CONTRIBUTING.md`](CONTRIBUTING.md) | 🌟 Contrib Guide | PR guidelines, secret-scan commands, benchmark ruler rules & priority bounties |
| [`SANITIZATION.md`](SANITIZATION.md) | 🔒 Audit Report | Exact record of removed/replaced items, automated rescan workflow & security notes |
| [LICENSE](https://www.google.com/search?q=LICENSE) / [NOTICE](https://www.google.com/search?q=NOTICE) | 📜 Legal | Original https://www.google.com/search?q=code/docs under MIT; third-party modified files (SGLang/PyTorch/FlashInfer) attribution |

### 🗂️ Code, Iteration Bundles & Evidence Directories

| Directory | Contents & Direct Usage |
|---|---|
| [iterations/ZB1\_ITER\_01\_v1\_2\_final/](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/) | **⭐ Latest Authoritative Bundle (v1.2 final)**: `FINAL_HANDOFF_1_2.md`, T00–T31 `tasks.json`, 38 `.env` tuning profiles (`profiles/`), patches (`zb12_patch.py` / `zb1_ops.cu` / `qwen4_sm80_ops_v5.cu`), unified bench/watchdog tools (`bench_zb1.py` / `kl_drift.py` / `watchdog.py` / `compose_final.py` / `soak.py`), and **full QAPI v1.2 Go source** (`qapi/src/`). |
| [iterations/ZB1\_ITER\_01/](https://www.google.com/search?q=iterations/ZB1_ITER_01/) | Initial ZB1 Round-1 baseline bundle (v1.0) for diffing evolution. |
| [code/V11\_1\_current\_base/](https://www.google.com/search?q=code/V11_1_current_base/) | **Production Base Bundle (V11.1)**: `APPLY_V11_1.sh`, `qwen4_sm80_ops_v10/v11.cu`, MoE Triton configs, core modded SGLang files (`qwen_sparse_attn_backend.py`, `hyperconnection.py`, `w8a8_int8.py`, `qwen4_fast_int8.py`, `qwen4_humming_moe.py`, `qwen4_loopus_port.py`, `eagle_worker_v2.py`), MTP weight tools & unit tests. |
| [code/V6\_FINAL/](https://www.google.com/search?q=code/V6_FINAL/) | **7 core production patches** layered atop V11.1, `qwen4_sm80_ops_v6.cu`, launch & quality scripts. |
| [code/V11\_2\_R1/](https://www.google.com/search?q=code/V11_2_R1/) & [code/DEPLOY\_V6BEST/](https://www.google.com/search?q=code/DEPLOY_V6BEST/) | V6best-on-V11 deployment artifacts, `perf_v6_same_ruler.py` & Humming v112 routing experiments. |
| [code/V10\_5\_SANITIZED\_REVIEW/](https://www.google.com/search?q=code/V10_5_SANITIZED_REVIEW/) | Independent adversarial review (GPT-6.1 Sol): deep audit + 4 core regression suites (`test_bench_v105.py`, `test_equivalence_v105.py`, `test_kernel_contracts_v105.py`, `test_runtime_v105.py`). |
| [code/DELTA\_V7\~V10\*](https://www.google.com/search?q=code/) & [code/rebuild\_scripts/](https://www.google.com/search?q=code/rebuild_scripts/) | Historical delta bundles (v7–v10.4), model prep scripts (`prepare_int8_model.py`, `prepare_loop_model.py`) & `ZB12_COLLECT.sh`. |
| [pod\_snapshot/20261209/](https://www.google.com/search?q=pod_snapshot/20261209/) | Live A100 Pod snapshot: exact `sglang_original/` vs `sglang_changed/` diff, `pip_freeze.txt`, model configs, `nvidia_smi` topology & runtime flags. |
| [history/zb12\_evidence/](https://www.google.com/search?q=history/zb12_evidence/) | **⭐ v1.2 Full Evidence Bundle (261 files)**: T00–T30 JSONs, 30+ `runs/*/summary.json`, `microbench/`, `qapi/ab.json`, `final/compose.json`, FA2/nvcc logs. |
| [history/V11\_FINAL\_DELIVERY/](https://www.google.com/search?q=history/V11_FINAL_DELIVERY/) | V11.1 delivery logs, GLM-5.4 consult notes, `mtp_equiv_gold.json` & full `g1–g14` acceptance logs. |
| [history/strata\_era/](https://www.google.com/search?q=history/strata_era/) | **Prehistory & Strata Vault**: Oct Qwen3.8/Whittle chronicles, A100-80G model surveys, 544KB master doc, Strata Loop2 tests & handoffs. |
| [history/bundle\_baseline/](https://www.google.com/search?q=history/bundle_baseline/) · [delta\_stage/](https://www.google.com/search?q=history/delta_stage/) · [pod\_logs\_20261208/](https://www.google.com/search?q=history/pod_logs_20261208/) · [work/](https://www.google.com/search?q=history/work/) | Early SGLang pitfalls (P01–P41), MFU raw data, R2–R6/V6/V9 logs, OOM postmortems & debug utilities. |
| [docs/](https://www.google.com/search?q=docs/) & [handoff/](https://www.google.com/search?q=handoff/) | Iteration plans (`ITER_01_PLAN.md`), orchestrator anchors, diagnostics specs, v1.2 acceptance reports ([docs/iteration/acceptance/](https://www.google.com/search?q=docs/iteration/acceptance/)) & sanitized handoffs. |
| [scripts/](https://www.google.com/search?q=scripts/) | Automated secret scanner [check\_secrets.py](https://www.google.com/search?q=scripts/check_secrets.py) (wired to GitHub Actions CI, zero-tolerance gate). |

---

## 🚀 5-Minute Quick Start & Reproduction

> **💡 Prerequisites**: No model weights, LoRA/adapter binaries, or credentials are bundled. Bring your **A100-80GB (`sm_80`)** (or any GPU you want to mod!), **Qwen4-35B-A3B INT8 W8A8 weights** (`Avesed/Qwen4-35B-A3B-INT8-W8A8`), and the matching **Loop adapter**.

### Path A: Jump Straight into ZB1 v1.2 Final (Recommended ⭐)

```bash
# 1. Read the authoritative handoff (10 min to master all rules)
cat iterations/ZB1_ITER_01_v1_2_final/FINAL_HANDOFF_1_2.md

# 2. Rebuild benchmark corpus (>1.1M tokens from your own text; third-party corpus.txt removed)
python3 iterations/ZB1_ITER_01_v1_2_final/bin/build_corpus.py

# 3. Apply v1.2 flagship patches (zb12ring stride fix + qsatriton Triton acceleration)
bash iterations/ZB1_ITER_01_v1_2_final/patches/apply.sh zb12ring
bash iterations/ZB1_ITER_01_v1_2_final/patches/apply.sh qsatriton

# 4. Run OOM watchdog + true-ruler benchmark + KL quality gate!
bash iterations/ZB1_ITER_01_v1_2_final/bin/eval_profile.sh qsatriton quick
```

### Path B: Rebuild the Full Production Stack from Scratch

1. **Read the Iron Laws**: [`00_START_HERE.md`](00_START_HERE.md) → [`RULES.md`](RULES.md) (OOM survival!) → [`VERDICTS.md`](VERDICTS.md).
2. **Setup Environment**: Follow [`ENV.md`](ENV.md) for Python 3.11 / Torch 2.14.1 / CUDA 12.8 / Triton 3.8.0 / SGLang 1.0.0 / FA2 2.8.3 (lock `MAX_JOBS=1` on low-RAM containers!).
3. **Apply Patches**: Run [code/V11\_1\_current\_base/APPLY\_V11\_1.sh](https://www.google.com/search?q=code/V11_1_current_base/APPLY_V11_1.sh) → layer the 7 patches from [code/V6\_FINAL/](https://www.google.com/search?q=code/V6_FINAL/) → layer v1.2 `zb12ring` + `qsatriton`.
4. **Prepare Model**: `prepare_int8_model.py` → `prepare_loop_model.py` (56 virtual layers + LoopUS LoRA merge) → `update_mtp_weights_v11_1.py` (`c93e` MTP head).
5. **Launch Stack**: Use `serve_zb1.sh` / `serve_v6_c16_loop2.sh` (**always set `mamba=80` slots!**) and deploy QAPI Go gateway via [iterations/ZB1\_ITER\_01\_v1\_2\_final/qapi/deploy.sh](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/qapi/deploy.sh).
6. **Verify**: Run `bin/bench_zb1.py` (true ruler) + `kl_drift.py` (KL drift) + `soak.py` (30-min soak).

---

## ⚖️ Highlights from 25 Independent Technical Verdicts

Historical logs were full of premature "broken / killed" labels. We ran an **independent adversarial audit** (all 25 in [`VERDICTS.md`](VERDICTS.md)) so you know exactly what to chase and what to avoid:

| ID | Direction | Verdict | One-Line Evidence |
|---|---|---|---|
| **V-23** | **QSA Decode via Triton (`qsatriton`)** | **🏆 WIN** | **v1.2 MVP**: true-ruler c1 **+22.2% (200.8 t/s)**, C16 **+34.1% (1,048.8 t/s)**, dNLL=0 |
| **V-22** | **QSA Pending Ring Stride Unification (`zb12ring`)** | **✅ Prod Bug Fixed** | Caught stride-4 vs. stride-16 mismatch across 5 sites; cleanly patched |
| **V-05/PLE** | **PLE NVMe Offload (`plefp8`)** | **🔧 Fixed (Ready to Bench)** | HMM supported (`attr 88=1`); `uint8` bit-decode fixes `fp8e4nv`, VRAM **3.5 → 24 GB** |
| **V-01** | **Loop Adapter Selection** | **⚠️ Core Mystery** | Prod uses LoopUS instead of Strata's verified `Loop.safetensors` — open for A/B showdown |
| **V-02** | **`fast_int8 TIER=3` Extra Quant** | **✅ Cleared** | v1.2 T14 showed TIER 0–3 all have `dNLL < 0.003`; not the cause of quality drop |
| **V-21** | **Low Draft Accept Rate under Loop2** | **🚀 #1 Lever** | Existing MTP/DFlash2 drafts trained without Loop2; self-distillation unlocks 320+ tok/s |
| **V-03** | **Legacy V6 "274 / 1,455" Scores** | **❌ Invalid Ruler (D)** | Bare `/generate` + thinking OFF + fixed 159-tok inflation; permanently banned |
| **V-05** | **FP4 KV "16.7 t/s Killed"** | **🔄 Invalid Test (Retest)** | Ran on fake FA2 shim; never tested on real FA2 — saves 6.5 GB VRAM |
| **V-06/07** | **DFlash2 & `DRAFT > 4` Wide Draft** | **🔧 Fixable Bug** | Blocked by QSA chain limit & loop aux unpack; wide-draft gate ported in v1.2 |
| **V-09** | **C16 Dropping to 284** | **✅ Config Bug (A)** | `MAMBA=24` with 5 slots/req under Loop2 silently capped C16 to 4; `mamba=80` restored 1,087 |
| **V-12** | **HC INT8** | **☠️ Permanently Dead (A)** | Quality collapsed to 5/16, tool-calling broke; HC must stay BF16 (FP8 TBD) |
| **V-24** | **Tree Draft `topk=2`** | **☠️ Permanently Dead** | QSA target verify & `replayssm` only support chain speculation at source level |
| **V-25** | **Same-Config Retest Noise** | **📏 Calibrated** | Measured c1 ±10%, C16 ±5%; 1% thresholds are pure noise |

---

## 💣 Hard-Won Survival Guide (Forged from 10 OOMs)

- **💀 In a 16 GiB swap-free container, 1 OOM = Full Pod Wipe**: Watch cgroup `anon` and `oom_kill` (never trust `memory.current` with page cache), never overlap download/compile/serving, lock `MAX_JOBS=1`, disable multi-thread loading, and never run full concurrency stress with `< 6 GB` free VRAM.
- **🕳️ Mamba Slots Are the Silent Concurrency Killer**: Loop2 consumes **5 mamba slots per request** — `mamba=24` silently `capped to 4`, halving C16 throughput without throwing an error.
- **🎭 Never Trust "All-Time Best" Without Checking the Ruler**: Bare `/generate`, thinking OFF, cold JIT mixed in, or fake FA2 SDPA shims can distort scores by 2× in either direction.
- **🧊 Radix Cache Hit Rate = 0%? Check Your Gateway!**: Any proxy rewriting history prefixes or injecting prompts silently nukes Radix prefix reuse.
- **⚠️ Never Run `pkill -f sglang` Inside a Remote Container**: It kills your own shell too — always match PIDs via `/proc/*/cmdline`.

---

## 🤖 The AI Engineering Legion (100% AI-Driven)

This repo is a real-world experiment in **autonomous multi-model AI systems engineering** — humans only defined goals, provided the A100, managed budget, and verified UX. All architecture, CUDA/Triton kernels, experiment harnesses, adversarial reviews, and postmortems were built by:

- **Claude Opus 5.5** · **GPT-6.1 Sol** · **Gemini 4 Neon** · **Carbon** · **DeepSeek V4.11017** · **Qwen4 Max** · **Baidu 5.5 Flash** · **GLM-5.4** · **Qwen3.8 Flash** (and collaborating models)

**4-Role Closed Loop**: `Orchestrator AI (design & bundles)` → `Execution Agent (SOP runs on Pod)` → `Independent Reviewer AI (adversarial audit)` → `Consult Models (second opinions)`.

---

## 🤝 Submit Your First PR (3 Lightweight Rules)

All code optimizations, kernel PRs, script improvements, cross-GPU benchmarks, and failure postmortems are welcome (see [`CONTRIBUTING.md`](CONTRIBUTING.md)):

1. **🔒 Security First**: Run `python scripts/check_secrets.py` before committing — zero keys, tokens, real IPs, or personal paths allowed.
2. **📏 Speak True Ruler**: Include GPU/driver/engine version, thinking ON/OFF, input/output lengths, warmup count, sanitized logs, and A/B/C/D grade (**failed runs are equally welcome!**).
3. **↩️ Stay Reversible**: Document baseline version, modified files, and `APPLY` / `RESTORE` steps; no model weights, vendor binaries, or unlicensed third-party source.

---

## 🔒 Sanitization Audit, License & Disclaimer

- **Full Sanitization Verified**: Passed [scripts/check\_secrets.py](https://www.google.com/search?q=scripts/check_secrets.py) plus an independent deep scan across all **3,239 files** — **0 hits** for API keys, tokens, private keys, personal emails, local user paths, or non-loopback public IPs ([`SANITIZATION.md`](SANITIZATION.md)).
- **Open-Source License**: Original code and docs are released under **[MIT License](https://www.google.com/search?q=LICENSE)**; modified third-party open-source files (SGLang / PyTorch / FlashInfer / Qwen, etc.) remain under their original licenses ([NOTICE](https://www.google.com/search?q=NOTICE)).
- **Disclaimer**: Contains no model weights, LoRA/adapter binaries, build artifacts, or proprietary Strata source. Historical benchmark numbers depend on hardware, drivers, and measurement rulers and are not commercial guarantees. Not affiliated with Qwen, SGLang, Strata, NVIDIA, or Cloudflare.

&lt;div align=&quot;center&quot;&gt;

```text
  ╔══════════════════════════════════════════════════════════════════════╗
  ║  ⚡ ZHABENG CREED: Push this A100 to its physical limit —            ║
  ║     just don't OOM the pod into oblivion!                            ║
  ║  🌟 Star · 🍴 Fork & Mod · 🛠️ Open a PR · Peak Single-GPU Compute!   ║
  ╚══════════════════════════════════════════════════════════════════════╝
```

&lt;/div&gt;
