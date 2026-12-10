&lt;div align=&quot;center&quot;&gt;

```text
 ███████╗██╗  ██╗ █████╗ ██████╗ ███████╗███╗   ██╗ ██████╗      █████╗  ██╗ ██████╗  ██████╗
 ╚══███╔╝██║  ██║██╔══██╗██╔══██╗██╔════╝████╗  ██║██╔════╝     ██╔══██╗███║██╔═████╗██╔═████╗
   ███╔╝ ███████║███████║██████╔╝█████╗  ██╔██╗ ██║██║  ███╗    ███████║╚██║██║██╔██║██║██╔██║
  ███╔╝  ██╔══██║██╔══██║██╔══██╗██╔══╝  ██║╚██╗██║██║   ██║    ██╔══██║ ██║████╔╝██║████╔╝██║
 ███████╗██║  ██║██║  ██║██████╔╝███████╗██║ ╚████║╚██████╔╝    ██║  ██║ ██║╚██████╔╝╚██████╔╝
 ╚══════╝╚═╝  ╚═╝╚═╝  ╚═╝╚═════╝ ╚══════╝╚═╝  ╚═══╝ ╚═════╝     ╚═╝  ╚═╝ ╚═╝ ╚═════╝  ╚═════╝
      ⚡ ZHABENG OPEN INFERENCE LAB · Открытый проект и сообщество разгона 1 GPU ⚡
```

🌐 [简体中文](README.md) | [English](README.en.md) | **Русский**

### 🚀 Открытая лаборатория моддинга LLM-инференса: 94,4% физической полосы HBM на одной A100-80GB

**Qwen4-35B-A3B · Loop2 (56 виртуальных слоёв) · INT8 W8A8 · Ускорение QSA Triton · Спекулятивный декодинг MTP · Кастомные `sm_80` CUDA-ядра · Контекст 800K→2M · Конкурентность C16+ · Продакшн-шлюз на Go**

[](#-сообщество-и-открытый-роадмап)
[](ENV.md)
[Engine](https://www.google.com/search?q=code/V11_1_current_base/)
[Release](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/FINAL_HANDOFF_1_2.md)
[](README.md)
[License](https://www.google.com/search?q=LICENSE)

<br/>

[**🎢 Открытый роадмап**](#-сообщество-и-открытый-роадмап) · [**🔬 Разбор технологий**](#-глубокий-разбор-модифицированных-технологий) · [**📊 Бенчмарки**](#-честные-бенчмарки-true-ruler--loop2-56-виртуальных-слоёв) · [**🏗️ Архитектура**](#️-полная-архитектура-стека) · [**🛠️ Гайд по моддингу**](#️-гайд-для-разработчиков-как-модифицировать-проект) · [**🗺️ Карта всех файлов**](#️-подробная-карта-всех-файлов-репозитория) · [**🚀 Быстрый старт**](#-быстрый-старт-за-5-минут) · [**⚖️ 25 вердиктов**](#-главное-из-25-независимых-вердиктов) · [**📜 Вехи**](#-этапы-эволюции-проекта)

&lt;/div&gt;

---


> [!IMPORTANT]
> **🔥 Важное примечание: все бенчмарки и оптимизации в этом репозитории работают поверх `Loop2` (56 виртуальных слоёв), а НЕ обычного `Loop1` (40 физических слоёв)!**
>
> `Loop2` выполняет на **+40% больше слоёв и проходов HyperConnection на каждый токен**, обеспечивая качественный скачок в сложных рассуждениях и коде. Поэтому **`200.8 tok/s` в один поток**, **`1 048.8–1 086.7 tok/s` на C16** и **пик `318.0 tok/s` (94,4% физической полосы HBM)** на одной A100-80GB **при полностью включённом Loop2** — это радикально более высокий реальный прирост, чем на Loop1: **в пересчёте на эквивалент 40 слоёв Loop1 это соответствует `~280+ tok/s` в стабильном режиме и `~445+ tok/s` в пике!**

## 🎢 Сообщество и открытый роадмап

**ZHABENG** — долгосрочный **open-source проект и сообщество по экстремальной оптимизации LLM-инференса на одной видеокарте**. Проект сосредоточен на выжимании физического максимума из **NVIDIA A100-80GB (`sm_80`)** (без аппаратных FP8/FP4 Tensor Core) с модульной переносимостью на Ampere/Ada/Hopper через связку **кастомных CUDA/Triton-ядер, глубокого моддинга SGLang 1.0.0, виртуальных слоёв Loop2, спекулятивного декодинга MTP и быстрого Go-шлюза**.

Здесь каждый участник — равноправный соавтор: форкай, модифицируй любой модуль, портируй на свою GPU, приноси новые рекорды или бери открытый RFC:

| Направление | Кому подойдёт? | Как включиться |
|---|---|---|
| **🏆 Побить рекорд (Leaderboard)** | Спецам по ядрам, тюнингу и выжиманию TPS | Запусти единую честную линейку [bench\_zb1.py](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/bin/bench_zb1.py). Побил наш результат в single-stream, C16 или Prefill — приноси PR в таблицу лидеров! |
| **🔥 Взять открытый RFC** | Разработчикам CUDA / Triton / SGLang / vLLM / дистилляции | Выбери один из 6 приоритетных RFC ниже, открой Issue для обсуждения дизайна или сразу кидай модульный PR! |
| **🧪 Опубликовать отрицательный опыт** | Всем, кто проверял гипотезы на практике | **Задокументированный неудачный эксперимент так же ценен, как PR с ускорением!** Помоги сообществу не тратить часы GPU и пополни [`VERDICTS.md`](VERDICTS.md). |
| **🃏 Порты на другие GPU и движки** | Владельцам 3090 / 4090 / A800 / L40S / H100 / vLLM | Переноси QSA Triton, скрипты Loop2, вынос PLE на NVMe или Go-шлюз QAPI на своё железо и делись профилями! |

### 🚀 Следующие точки прорыва (от текущего Loop2 к физическому пределу)

На **Loop2 (56 слоёв)** одна A100 уже выдаёт `200.8 tok/s` в один поток и `1 048.8 tok/s` на C16. Взятие этих **6 конкретных точек прорыва** способно почти удвоить скорость Loop2 ещё раз:

1. **💣 Ядерный рычаг · Самодистилляция draft-модели под Loop2 (MTP / DFlash2)**: все готовые draft-головы обучены на Loop1 (40 слоёв), из-за чего на Loop2 (56 слоёв) accept length застрял на `2.7–3.0`. Самодистилляция на траекториях Loop2 поднимет AL **`≥ 4.0`** и выведет single-stream на **`320+ tok/s`**.
2. **⚡ Прорыв на уровне ядер · Fused HyperConnection (`combine + norm + down`)**: Loop2 увеличивает число вызовов HC (112 раз/токен = `3.35 мс` = **36% всего декодинга**!). Слияние в одно CUDA/Triton-ядро **`< 1 мс`** даст **+20–30%+** без потерь качества в single-stream и C16.
3. **🚀 Конкурентность и Prefill · MoE M16/M32 CUDA Graph + Triton Autotune + Humming**: починка бага формы M16 capture, автотюнинг Triton MoE под `sm_80` и валидация Humming выведут C16 к **`2 000+ tok/s`**, а 8K Prefill к **`18 000+ tok/s`**.
4. **🧠 Максимум интеллекта · Точный порт официального `Loop.safetensors` из Strata**: закрытие V-01 даст по-токенную эквивалентность с официальным Loop из Strata внутри SGLang — лучший интеллект Loop2 плюс C16/C32.
5. **💾 Умножитель VRAM · Перетест FP4 KV на реальном FA2 + тюнинг `plefp8` NVMe**: связка `plefp8` (**+20.5 ГБ VRAM** уже доказано) и FP4 KV на реальном FA2 (ещё **~+6.5 ГБ**) откроет **Loop2 + 2M контекст + C32/C48** на одной 80GB карте.
6. **🎯 Широкие драфты и TTFT `< 1 с` · `zb12ring` (`DRAFT > 4`) + QAPI Radix без перезаписи**: развиваем `s4d5`/`s5d6`/`k2s3d6` поверх фикса `zb12ring` и убираем правки префикса в шлюзе ради мульти-тёрн TTFT **`< 1 с`**.

### 🎯 Открытые RFC и долгосрочные цели сообщества

**Долгосрочная цель**: одна 80GB GPU · Loop2 ВКЛ · Single-stream **`≥ 320 tok/s`** · C16 **`≥ 2 000 tok/s`** · C32 **`≥ 3 000 tok/s`** · Контекст **`1M → 2M`** · Мульти-тёрн TTFT **`< 1 с`**.

| Приоритет | Открытый RFC | Узкое место и ожидаемый эффект | Точка входа |
|:-:|---|---|---|
| **🔥🔥🔥 P0** | **Самодистилляция draft-модели под Loop2 (MTP / DFlash2)** | Готовые draft-головы обучены без Loop2, из-за чего accept length (AL) упирается в 2.7–3.0. Самодистилляция на выходах Loop2 откроет **AL ≥ 4.0 и 320+ tok/s в один поток**. | [`GOAL.md`](GOAL.md) §3.0 · [`VERDICTS.md`](VERDICTS.md) V-21 |
| **🔥🔥🔥 P0** | **Порт официального Loop из Strata и по-токенная сверка** | Закрыть V-01: добиться точного совпадения по токенам с `Loop.safetensors` из Strata внутри SGLang, объединив топовый интеллект и C16+ пропускную способность. | [`VERDICTS.md`](VERDICTS.md) V-01 · [code/rebuild\_scripts/qwen4\_loopus\_port.py](https://www.google.com/search?q=code/rebuild_scripts/qwen4_loopus_port.py) |
| **🔥🔥 P1** | **Fused HyperConnection CUDA-ядро (`combine + norm + down`)** | Профилировка показала: 112 HC mix на токен едят `3.35 мс` (**36% декодинга**). Слияние в одно ядро `< 1 мс` ускорит и single-stream, и батчи. | [code/V11\_1\_current\_base/payload/sp/sglang/srt/layers/hyperconnection.py](https://www.google.com/search?q=code/V11_1_current_base/payload/sp/sglang/srt/layers/hyperconnection.py) · `hc_mix.py` |
| **🔥🔥 P1** | **MoE M16/M32 CUDA Graph + Triton Autotune + Humming** | Починить баг формы в M16 capture, завершить Triton autotune под `sm_80` и проверить Humming — выведет C16 к **2 000+** и 8K Prefill к **18K+**. | [`VERDICTS.md`](VERDICTS.md) V-08/10/11 · `qwen4_humming_moe.py` |
| **⚡ P2** | **Перетест FP4 KV на реальном FA2 + тюнинг PLE NVMe** | Сложить FP4 KV (+6.5 ГБ) и вынос PLE (+20.5 ГБ), чтобы стабильно держать **2M контекст + C32/C48** на одной 80GB GPU. | [iterations/ZB1\_ITER\_01\_v1\_2\_final/profiles/](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/profiles/) |
| **🌐 P2** | **QAPI без перезаписи Radix-префикса + баттл с vLLM** | Убрать любые правки префикса в прокси ради TTFT `< 1 с` и наладить постоянное честное сравнение с vLLM. | [iterations/ZB1\_ITER\_01\_v1\_2\_final/qapi/src/](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/qapi/src/) |

---

## 🔬 Глубокий разбор модифицированных технологий

Сила ZHABENG — не в подборе пары флагов запуска, а в **6 глубоких модульных переработках** на уровне SGLang 1.0.0, CUDA/Triton-ядер для `sm_80`, топологии памяти и API-шлюза:

### 1. ⚡ Декодер QSA на Triton (`qsatriton`) и фикс шага Pending Ring (`zb12ring`)
- **Проблема**: штатный путь декодинга разреженного внимания QSA создавал лишние накладные расходы на запуск ядер и доступ к памяти на `sm_80`.
- **Решение**: патч [zb12\_patch.py](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/patches/zb12_patch.py) переводит decode-ветку QSA на оптимизированный Triton-бэкенд (`qwen_sparse_attn_backend.py` + `qsa/kernel.py`). На **честной продакшн-линейке** (`/v1/chat/completions` + thinking ON + живой текст):
  - Короткий single-stream: `164.4 → 200.8 tok/s` (**+22.17%**)
  - Суммарный C16: `782.1 → 1 048.8 tok/s` (**+34.10%**)
  - Качество и память: **`dnll_vs_base = 0.0000`**, **`top1 = 0.0pp`**, плюс **`+0.2 ГБ`** свободной VRAM.
- **Исправление скрытого бага (`zb12ring`)**: найден рассинхрон шага в QSA pending ring внутри SGLang — шаг `4` в backend против шага `16` в pool, metadata, indexer и CUDA Graph. Выравнивание всех 5 мест устранило скрытые сбои и открыло путь к широким драфтам `DRAFT > 4`.

### 2. 🔁 Виртуальные слои Loop2 (40 → 56 слоёв) и квантизация `fast_int8`
- **Усиление рассуждений**: [qwen4\_loopus\_port.py](https://www.google.com/search?q=code/rebuild_scripts/qwen4_loopus_port.py) и [prepare\_loop\_model.py](https://www.google.com/search?q=code/rebuild_scripts/prepare_loop_model.py) разворачивают 40 физических слоёв в **56 виртуальных (Loop K=2)**, повышая качество сложных рассуждений и кода без увеличения объёма весов в VRAM.
- **Ускорение INT8 без потерь (`fast_int8 TIER=3`)**: [qwen4\_fast\_int8.py](https://www.google.com/search?q=code/V11_1_current_base/payload/sp/sglang/srt/models/qwen4_fast_int8.py) и [w8a8\_int8.py](https://www.google.com/search?q=code/V11_1_current_base/payload/sp/sglang/srt/layers/quantization/w8a8_int8.py) выполняют квантизацию активаций на месте. Абляция T14 в v1.2 подтвердила `dNLL < 0.003` для TIER 0–3.

### 3. 🛠️ Стек кастомных CUDA-ядер для `sm_80` (`qwen4_sm80_ops` и `zb1_ops.cu`)
- **Заточено под Ampere**: использует `624 TOPS INT8` и `2 039 ГБ/с HBM2e` без аппаратных FP8/FP4 Tensor Core в [qwen4\_sm80\_ops\_v5\~v11.cu](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/patches/qwen4_sm80_ops_v5.cu) и [zb1\_ops.cu](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/patches/zb1_ops.cu):
  - **dp4a INT8 MoE ядра** для разреженных экспертов `E=256` на малых батчах;
  - **Тюнингованные Triton-тайлы MoE** (`E=256, N=512/1024/2048` JSON-конфиги под A100 INT8 W8A8);
  - **Слияние QSA Top-K и RMSNorm+INT8**, снижающее задержки запуска мелких ядер;
  - **Профиль HyperConnection**: доказана непригодность HC INT8 (качество 5/16; строго BF16/FP8) и точно измерена стоимость 112 HC mix (`3.35 мс/ток` = 36% декодинга) — идеальная цель для P1-слияния.

### 4. 💾 Пробой потолка 80 ГБ VRAM: вынос PLE FP8 на NVMe (`plefp8`) и слоты Mamba
- **`plefp8` (+20.5 ГБ свободной VRAM)**: задействован Linux HMM (`attr 88=1`) на открытом драйвере A100 плюс собственный **побитовый декодер на `uint8`**, обходящий отсутствие `tl.float8e4nv` на `sm_80` — вынос PLE на NVMe расширяет свободную VRAM с **`3.5 ГБ → 24 ГБ` (+20.5 ГБ)**.
- **Снятие скрытого лимита Mamba**: в режиме Loop2 каждый запрос занимает **5 слотов Mamba**. Стандартное `mamba=24` молча режет C16 до 4 потоков; расширение до **`mamba=80` + `fp8_e5m2` KV + Radix Cache** раскрывает полные `1 048–1 087 tok/s` на C16.

### 5. 🎯 Спекулятивный декодинг MTP (`NEXTN 3/1/4`) и честный контроль качества
- **Вплотную к пределу полосы HBM**: [eagle\_worker\_v2.py](https://www.google.com/search?q=code/V11_1_current_base/payload/sp/sglang/srt/speculative/eagle_worker_v2.py) с головой `c93e` (`NEXTN 3/1/4`, `replayssm 16`) выдаёт пики до **`318.0 tok/s`** (`accept 3.89`, расчётное чтение HBM **`1 925 ГБ/с`** — **94,4%** от физического потолка A100 `2 039 ГБ/с`).
- **Строгие гейты**: [bench\_zb1.py](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/bin/bench_zb1.py) + [kl\_drift.py](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/bin/kl_drift.py) фиксируют живой чат, thinking ON, по-токенный dNLL/Top-1 и откалиброванную полосу шума (**c1 ±10%, C16 ±5%**).

### 6. 🌐 Высоконагруженный продакшн-шлюз на Go (`QAPI v1.2`)
- [zb1\_fast.go](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/qapi/src/zb1_fast.go) и [warm.go](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/qapi/src/warm.go): управление слотами, совместимость с OpenAI/Anthropic, SSE+Gzip, фикс `effort:none` (400), Base64-зрение, снижение ошибок больших тел **`8 → 0`**, **0 ошибок на C32**, TTFT **`232.9 мс`**.

---

## 📊 Честные бенчмарки (True Ruler · Loop2, 56 виртуальных слоёв)

> **📐 Стандарт True Ruler**: грейд A присваивается только при одновременном выполнении `/v1/chat/completions` + **thinking ON** + **живые тексты** + **медиана после прогрева**. Голый `/generate`, thinking OFF и пересчёт по фикс. токенам отнесены к C/D и запрещены как бейзлайн ([`VERDICTS.md`](VERDICTS.md) V-03).

### 1. Проверенные результаты ZB1 v1.2 ([history/zb12\_evidence/](https://www.google.com/search?q=history/zb12_evidence/))

| Метрика | Бейзлайн v1.2 (`base` / `base0`) | Модификация v1.2 (`qsatriton` / `cpp8k` / `QAPI v1.2`) | Прирост и гейт качества | Цель сообщества ([`GOAL.md`](GOAL.md)) |
|---|---:|---:|---|---|
| **Single-Stream Decode (короткий · Think ON)** | `164.4` – `181.2 tok/s` | **`200.8 tok/s`** (`qsatriton`) | **🚀 +22.17%** · `dNLL = 0.0000` | `≥ 320 tok/s` |
| **Single-Stream Decode (30K · Think max)** | `152.8` – `164.2 tok/s` | **`157.3 tok/s`** (`final` cand) | `dNLL = 0.0000` · `error = 0` | `≥ 220 tok/s` |
| **Пик на одиночном сэмпле (прод)** | — | **`318.0 tok/s`** (`accept 3.89`) | Оценка HBM **`1 925 ГБ/с`** (**94,4%** потолка) | Сделать стабильным |
| **C16 Суммарный Throughput (Think ON)** | `741.0` – `782.1 tok/s` | **`1 048.8 tok/s`** (`qsatriton`) | **🚀 +34.10%** · `dNLL = 0.0000` | `≥ 2 000 tok/s` |
| **C16 Продакшн (линейка V6)** | — | **`1 086.7 tok/s`** | Логи грейда A, без скрытых лимитов | `≥ 2 000 tok/s` |
| **8K Prefill Throughput** | `7 403.7 tok/s` | **`8 359.0 tok/s`** (`cpp8k`) | **⚡ +12.90%** · `dNLL = 0.0000` | `≥ 18 000 tok/s` |
| **32K / 128K Prefill Throughput** | `9 128.8` / `8 877.7 tok/s` | **`9 142.7`** / **`8 874.9 tok/s`** | Стабильный поток; 512K за `74.0 с` | — |
| **1M Prefill (без MTP)** | `177.2` – `187.7 с` (V10/V11) | — | Точный тест `input_ids` | `≤ 130 с` |
| **TTFT 2-го / 3-го хода диалога** | `2.08 с` / `0.24 с` | **`1.89 с`** (`cpp8k`) / **`0.235 с`** | Субсекундный TTFT при кэш-хите | `< 1.0 с` |
| **Свободный запас VRAM** | `3.51 ГБ` (800K KV) | **`3.71 ГБ`** (`qsatriton`) / **`24 ГБ`** (`plefp8`) | **💾 +20.5 ГБ VRAM** | Идём на **1M → 2M** + C32 |
| **Go-шлюз QAPI (v1.2)** | `bigbody_errors=8`, `nothink=400` | **`bigbody_errors=0`**, **`c32_errors=0`**, **`TTFT 232.9 мс`** | Think / non-think / tools / Base64 vision OK | 0 зависаний + Radix hit |

### 2. Сравнение по версиям (полная прозрачность методик)

| Версия | Стек | Ключевые цифры | Линейка | Грейд | Сырые логи |
|---|---|---|---|:-:|---|
| **Strata Baseline** (12/04–12/06) | UD-Q4_K_XL + офиц. Loop2 + MTP spec3 (1 слот) | 180K Prefill `3 091` / Decode **`81.9 tok/s`**; 1M Decode `58.4` | real / 1 слот | **A** | [history/strata\_era/](https://www.google.com/search?q=history/strata_era/) |
| **SGLang Day 1 → v4** (12/06–12/07) | INT8 W8A8 + LoopUS K=2 + MoE Tile | A1 `77.2` / C16 `693.7` / 8K `12 151`; MTP bs1 `189.2` | gen syn | **B** | [history/bundle\_baseline/](https://www.google.com/search?q=history/bundle_baseline/) |
| **SGLang v6 (R6)** (12/07) | dp4a MoE + fast_int8 + 1M + MTP | 1M+MTP `263.51 с` (A); A2 `246.7–274` / C16 `1 416–1 456` (старая линейка) | gen syn / 159 tok | **A / C** | [history/delta\_stage/](https://www.google.com/search?q=history/delta_stage/) |
| **SGLang v7** (12/07) | Фейковый SDPA FA2-шим | A2 `224.5` / C16 `899` / FP4 KV `16.7` (аннулировано) | shim | **D** | [code/DELTA\_V9\_FINAL\_20261208/](https://www.google.com/search?q=code/DELTA_V9_FINAL_20261208/) |
| **V10.1 / V10.3 / V11.1** (12/08) | Аудит + реальный FA2 + фикс `MAMBA=24` | 1M `177.2–187.7 с`; 8K `10.5K–12.8K`; MTP `170–183` (AL 2.65–2.80) | смешанная / batch | **A / B** | [history/V11\_FINAL\_DELIVERY/](https://www.google.com/search?q=history/V11_FINAL_DELIVERY/) |
| **V6best Prod** (12/09) | V11.1 + V6 + MTP c93e + mamba 80 | 30K think max **`147.3`**; C16 **`1 086.7`**; пик **`318`** | chat real / V6 | **A** | [pod\_snapshot/20261209/](https://www.google.com/search?q=pod_snapshot/20261209/) |
| **ZB1 v1.2 Final** (12/10) | `zb12ring` + `qsatriton` + `cpp8k` + QAPI v1.2 | True-ruler c1 **`200.8` (+22.2%)** / C16 **`1 048.8` (+34.1%)** / 8K **`8 359`** | **chat real think** | **A** | [history/zb12\_evidence/](https://www.google.com/search?q=history/zb12_evidence/) |

---

## 🏗️ Полная архитектура стека

```text
   🧑‍💻 Разработчики / Агенты / Клиенты OpenAI & Anthropic (SSE + Gzip)
                              │
                              ▼
  ╔══════════════════════════════════════════════════════════════════════╗
  ║  🌐 QAPI v1.2 (Быстрый Go-шлюз · zb1_fast.go / warm.go)              ║
  ║  · Слоты · фикс effort:none · Base64 vision · 0 ошибок bigbody       ║
  ╚═══════════════════════════╤══════════════════════════════════════════╝
                              ▼  127.0.0.1:30000
  ╔══════════════════════════════════════════════════════════════════════╗
  ║  ⚡ Модифицированный SGLang 1.0.0 (V11.1 + V6 + ZB1 v1.2)            ║
  ║  ├─ 🧠 Модель    : Qwen4-35B-A3B (MoE E=256) · Avesed INT8 W8A8      ║
  ║  ├─ 🔁 Интеллект : Loop2 (K=2, 40→56 вирт. слоёв) + fast_int8 TIER=3 ║
  ║  ├─ 🎯 SpecDec   : MTP NEXTN 3/1/4 (голова c93e) + фикс zb12ring     ║
  ║  ├─ 🔦 Внимание  : QSA Sparse Attn + qsatriton (+22%/+34%) + Top-K   ║
  ║  ├─ 🛠️ Ядра      : Свои sm_80 CUDA (dp4a MoE / HC Mix / RMSNorm)     ║
  ║  └─ 💾 Память    : 800K fp8_e5m2 KV · Radix · mamba 80 · plefp8      ║
  ╚═══════════════════════════╤══════════════════════════════════════════╝
                              ▼
  ┌──────────────────────────────────────────────────────────────────────┐
  │  🟢 NVIDIA A100-SXM4-80GB (sm_80 · 2 039 ГБ/с HBM · 624 TOPS INT8)   │
  │  🔧 Модульный дизайн: портируется на 3090 / 4090 / A800 / L40S / H100│
  └──────────────────────────────────────────────────────────────────────┘
```

---

## 🛠️ Гайд для разработчиков: как модифицировать проект

5 готовых модульных треков, чтобы сразу включиться в разработку:

### Трек 1: Моддинг CUDA / Triton-ядер
- **Файлы**: [zb1\_ops.cu](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/patches/zb1_ops.cu), [qwen4\_sm80\_ops\_v5.cu](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/patches/qwen4_sm80_ops_v5.cu), [qwen4\_sm80\_ops\_v11.cu](https://www.google.com/search?q=code/V11_1_current_base/payload/opt/sglang_a100/qwen4_sm80_ops_v11.cu), [hyperconnection.py](https://www.google.com/search?q=code/V11_1_current_base/payload/sp/sglang/srt/layers/hyperconnection.py)
- **Цикл**: правка `.cu` / Triton → сборка через [build\_ext.py](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/patches/build_ext.py) → юнит-тесты [selftest\_dp4a.py](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/patches/selftest_dp4a.py) / [selftest\_hc2.py](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/patches/selftest_hc2.py) / [selftest\_humming.py](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/patches/selftest_humming.py) → прогон `eval_profile.sh`.

### Трек 2: Моддинг SGLang, QSA и спекулятивного декодинга
- **Файлы**: [zb12\_patch.py](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/patches/zb12_patch.py), [qwen\_sparse\_attn\_backend.py](https://www.google.com/search?q=code/V11_1_current_base/payload/sp/sglang/srt/layers/attention/qwen_sparse_attn_backend.py), [eagle\_worker\_v2.py](https://www.google.com/search?q=code/V11_1_current_base/payload/sp/sglang/srt/speculative/eagle_worker_v2.py), [qwen4\_loopus\_port.py](https://www.google.com/search?q=code/rebuild_scripts/qwen4_loopus_port.py)
- **Цикл**: добавь обратимый патч в `zb12_patch.py` → накати через [patches/apply.sh](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/patches/apply.sh) → откатывай в один клик через [bin/restore.sh](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/bin/restore.sh).

### Трек 3: Новые `.env`-профили без правки кода
- **Файлы**: [iterations/ZB1\_ITER\_01\_v1\_2\_final/profiles/](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/profiles/) (39 готовых `.env`-профилей)
- **Цикл**: скопируй `qsatriton.env` или `final.env`, настрой `CPP/MPT`, глубину драфта (`s4d5`/`s5d6`), `MRR`, `plefile` или `fp4kv`, и запусти `bash iterations/ZB1_ITER_01_v1_2_final/bin/eval_profile.sh <your_profile> quick`.

### Трек 4: Развитие Go-шлюза (`QAPI`)
- **Файлы**: [iterations/ZB1\_ITER\_01\_v1\_2\_final/qapi/src/](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/qapi/src/) (`zb1_fast.go`, `main_zh.go`, `warm.go`, `errors_zh.go`)
- **Цикл**: правка маршрутизации/слотов/Radix → `go test ./...` (`zb1_fast_test.go`, `strip_test.go`) → A/B-тест [qapi/ab\_test.py](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/qapi/ab_test.py) → деплой [qapi/deploy.sh](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/qapi/deploy.sh).

### Трек 5: Порт на другие GPU (`3090 / 4090 / A800 / L40S / H100`)
- Перегенерируй JSON-тайлы MoE в [code/V11\_1\_current\_base/payload/moe\_cfg/](https://www.google.com/search?q=code/V11_1_current_base/payload/moe_cfg/) через [autotune\_moe\_v10.py](https://www.google.com/search?q=code/V11_1_current_base/payload/opt/sglang_a100/autotune_moe_v10.py), поменяй целевую архитектуру CUDA (`sm_86`/`sm_89`/`sm_90`) — и весь стек Loop2 + QSA Triton + QAPI твой!

---

## 🗺️ Подробная карта всех файлов репозитория

### 1. Корневые документы

| Файл | Роль | Подробное описание |
|---|---|---|
| [`00_START_HERE.md`](00_START_HERE.md) | 🧭 Входная карта | 20-минутный онбординг для разработчиков и ИИ-агентов |
| [`GOAL.md`](GOAL.md) | 🎯 Роадмап | Целевые KPI, жёсткие рамки и 8 рычагов ускорения |
| [`PROGRESS.md`](PROGRESS.md) | 📡 Статус | Актуальные цифры v1.2 и открытые точки роста |
| [`VERDICTS.md`](VERDICTS.md) | ⚖️ **Книга вердиктов** | **25 независимых ревью** (WIN / баг лечится / невалидно / тупик) |
| [`HISTORY.md`](HISTORY.md) | 📜 Летопись | Полная эволюция от Strata до ZB1 с таблицами A/B/C/D |
| [`ENV.md`](ENV.md) | 🔧 Стек | Железо, Python 3.11 / Torch 2.14.1 / CUDA 12.8 / Triton 3.8.0 / SGLang 1.0.0 / FA2 2.8.3 |
| [`RULES.md`](RULES.md) | 🛡️ Инженерные правила | Дисциплина воспроизводимости, безопасность процессов и стандарты замеров |
| [`REQUIREMENTS.md`](REQUIREMENTS.md) | 📌 Спецификация | Базовые требования (Loop2 ВКЛ, C16+, зрение, длинный контекст) |
| [`PROTOCOL.md`](PROTOCOL.md) | 🤝 Протокол | Формат взаимодействия между архитектором, исполнителем и ревьюером |
| [`INDEX.md`](INDEX.md) | 🗂️ Опись | Полное дерево каталогов и размеры модулей |
| [`CONTRIBUTING.md`](CONTRIBUTING.md) | 🌟 Контрибьютинг | Чеклист PR, напоминание о проверке секретов, правила линейки и баунти |
| [LICENSE](https://www.google.com/search?q=LICENSE) / [NOTICE](https://www.google.com/search?q=NOTICE) | 📜 Лицензии | MIT на свой код/доки; исходные лицензии сторонних модифицированных файлов |

### 2. Основной пакет разработки: `iterations/ZB1_ITER_01_v1_2_final/` (⭐ Главная ветка)

#### 2.1 Документация и оркестрация задач
| Файл | Описание |
|---|---|
| [FINAL\_HANDOFF\_1\_2.md](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/FINAL_HANDOFF_1_2.md) | **Главное руководство v1.2**: все патчи, профили, шаги деплоя и замеры |
| [00\_README\_FIRST.md](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/00_README_FIRST.md) / [MISSION.md](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/MISSION.md) | Быстрый ввод и техническая миссия пакета |
| [CHANGES\_1\_1.md](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/CHANGES_1_1.md) / [CHANGES\_1\_2.md](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/CHANGES_1_2.md) / [CHANGES\_1\_2\_1.md](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/CHANGES_1_2_1.md) | Журналы изменений v1.1 → v1.2 → v1.2.1 |
| [TASKS.md](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/TASKS.md) / [tasks.json](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/tasks.json) | Матрица экспериментов T00–T31 (Markdown + JSON) |
| [MANIFEST.sha256](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/MANIFEST.sha256) / [PACKAGE\_PROVENANCE.md](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/PACKAGE_PROVENANCE.md) | Контрольные суммы SHA256 и происхождение пакета |

#### 2.2 Ядра и патчи движка: `iterations/ZB1_ITER_01_v1_2_final/patches/` (11 файлов)
| Файл | Описание |
|---|---|
| [zb12\_patch.py](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/patches/zb12_patch.py) | **⭐ Главный патчер**: `zb12ring` (фикс шага QSA ring), `qsatriton` (Triton QSA decode), `plefp8` (`uint8`-декодер) и гейты широких драфтов |
| [apply.sh](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/patches/apply.sh) | Скрипт обратимого применения патчей одной командой |
| [zb1\_ops.cu](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/patches/zb1_ops.cu) / [zb1\_ops.cpp](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/patches/zb1_ops.cpp) / [zb1\_ops.py](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/patches/zb1_ops.py) | Кастомные CUDA-ядра ZB1, биндинги PyBind11 и Python-обёртка |
| [qwen4\_sm80\_ops\_v5.cu](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/patches/qwen4_sm80_ops_v5.cu) | CUDA-ядра для `sm_80` (dp4a MoE / HC mix / RMSNorm+INT8) |
| [build\_ext.py](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/patches/build_ext.py) | Сборка CUDA-расширения |
| [mtprefill\_profile.py](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/patches/mtprefill_profile.py) | Профайлер многопоточного Prefill |
| [selftest\_dp4a.py](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/patches/selftest_dp4a.py) / [selftest\_hc2.py](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/patches/selftest_hc2.py) / [selftest\_humming.py](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/patches/selftest_humming.py) | Автотесты численной эквивалентности для dp4a, HC2 и Humming MoE |

#### 2.3 Инструменты бенчмаркинга и контроля качества: `iterations/ZB1_ITER_01_v1_2_final/bin/` (29 файлов)
&lt;details&gt;
&lt;summary&gt;&lt;b&gt;📂 Развернуть описание всех 29 утилит&lt;/b&gt;&lt;/summary&gt;

| Категория | Файлы | Описание |
|---|---|---|
| **Бенчмарки и сводки** | [bench\_zb1.py](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/bin/bench_zb1.py) | Главный бенчмарк True Ruler (short/30K/C16/8K–128K Prefill/TTFT) |
| | [eval\_profile.sh](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/bin/eval_profile.sh) / [final\_driver.sh](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/bin/final_driver.sh) | Сквозной прогон (старт → тест → KL-гейт → архив) |
| | [compose\_final.py](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/bin/compose_final.py) / [summarize.py](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/bin/summarize.py) / [zb1\_result.py](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/bin/zb1_result.py) | Проверка комбинаций WIN и генератор сводок |
| | [soak.py](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/bin/soak.py) / [profile\_decode.py](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/bin/profile_decode.py) | Длительный soak-тест и по-ядерный профайлер декодинга |
| **Качество и валидация** | [kl\_drift.py](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/bin/kl_drift.py) / [rekl.sh](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/bin/rekl.sh) | Гейт качества по dNLL / Top-1 |
| | [parser\_test.py](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/bin/parser_test.py) / [audit.py](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/bin/audit.py) / [zb1\_check.py](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/bin/zb1_check.py) | Регрессия парсера thinking/tools, аудит и health-check |
| | [build\_corpus.py](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/bin/build_corpus.py) | Генератор локального корпуса >1.1M токенов |
| **Запуск и откат** | [serve\_zb1.sh](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/bin/serve_zb1.sh) / [preflight.sh](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/bin/preflight.sh) / [watchdog.py](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/bin/watchdog.py) | Единый запуск, предполётная проверка и монитор процесса |
| | [snapshot.sh](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/bin/snapshot.sh) / [restore.sh](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/bin/restore.sh) / [pack\_result.sh](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/bin/pack_result.sh) | Снапшот до патча, откат в один клик и упаковка логов |
| **Диагностика и сборка** | [build\_fa2.sh](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/bin/build_fa2.sh) / [install\_fa2.sh](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/bin/install_fa2.sh) / [fa2\_verify.py](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/bin/fa2_verify.py) / [install\_nvcc.sh](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/bin/install_nvcc.sh) | Сборка/проверка реального FlashAttention-2 и установка NVCC |
| | [ple\_probe.py](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/bin/ple_probe.py) | Проверка HMM и возможности выноса PLE на NVMe |
| | [draft\_moe\_cfg.py](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/bin/draft_moe_cfg.py) / [moe\_cfg\_fix.py](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/bin/moe_cfg_fix.py) | Генерация и починка конфигов MoE Triton |
| | [build\_tokmap.py](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/bin/build_tokmap.py) / [tokfix.py](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/bin/tokfix.py) | Построение и фикс карты токенизатора |

&lt;/details&gt;

#### 2.4 39 готовых профилей тюнинга: `iterations/ZB1_ITER_01_v1_2_final/profiles/`
&lt;details&gt;
&lt;summary&gt;&lt;b&gt;📂 Развернуть все 39 `.env`-профилей по категориям&lt;/b&gt;&lt;/summary&gt;

| Категория | Профили | Назначение |
|---|---|---|
| **Бейзлайны и лидеры** | `base.env`, `ref.env`, `qsatriton.env`, `final.env`, `prof.env` | Бейзлайн, референс, **чемпион Triton QSA**, финальная сборка и профайлинг |
| **Prefill и чанкинг** | `cpp8k.env`, `cpp16k.env`, `mtprefill.env`, `mtr64.env`, `mtrlazy.env`, `fa2.env` | Chunked Prefill 8K/16K (**8K +12.9%**), многопоточный prefill и FA2 |
| **Глубина спекуляции** | `s2d3.env`, `s4d5.env`, `s5d6.env`, `s6d7.env`, `k2s3d6.env`, `draftcfg.env` | Перебор шагов/драфтов MTP (`2/3 → 6/7`) и связки K=2 |
| **Контекст и память** | `ctx1m.env`, `ctx1500k.env`, `ctx2m.env`, `fp4kv.env`, `plefile.env`, `mrr24.env`, `mrr32.env`, `mrr32ple.env` | Контекст 1M/1.5M/2M, FP4 KV, **вынос PLE (+20.5 ГБ)** и слоты MRR 24/32 |
| **Квантизация и ядра** | `tier0.env`, `tier1.env`, `tier2.env`, `dp4a.env`, `hc2.env`, `humming.env`, `moecfg.env`, `w4a8.env`, `pgraph.env` | Абляция `fast_int8` TIER 0–2, dp4a MoE, HC2, Humming, W4A8 и Piecewise CUDA Graph |
| **Парсер и словарь** | `parser4.env`, `tokfix.env`, `tokmap16k.env`, `tokmap32k.env`, `sef.env` | Парсер Qwen4, фикс токенизатора и карты словаря 16K/32K |

&lt;/details&gt;

#### 2.5 Продакшн-шлюз на Go: `iterations/ZB1_ITER_01_v1_2_final/qapi/`
| Файл | Описание |
|---|---|
| [qapi/src/zb1\_fast.go](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/qapi/src/zb1_fast.go) | **⭐ Ядро шлюза**: контроль слотов, SSE, фикс `effort:none`, Base64 vision и 0 ошибок bigbody |
| [qapi/src/main\_zh.go](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/qapi/src/main_zh.go) / [warm.go](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/qapi/src/warm.go) / [errors\_zh.go](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/qapi/src/errors_zh.go) | Точка входа, прогрев соединений и обёртки ошибок |
| [qapi/src/zb1\_fast\_test.go](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/qapi/src/zb1_fast_test.go) / [strip\_test.go](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/qapi/src/strip_test.go) / [go.mod](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/qapi/src/go.mod) | Юнит-тесты Go и зависимости модуля |
| [qapi/ab\_test.py](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/qapi/ab_test.py) / [deploy.sh](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/qapi/deploy.sh) / [mkrun.py](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/qapi/mkrun.py) | Автоматический A/B-тест, сборка/деплой и раннер |

### 3. База движка и библиотека ядер: `code/`

&lt;details&gt;
&lt;summary&gt;&lt;b&gt;📂 Развернуть модифицированные исходники SGLang, CUDA-ядра и тесты в `code/`&lt;/b&gt;&lt;/summary&gt;

| Каталог | Содержимое |
|---|---|
| **[code/V11\_1\_current\_base/](https://www.google.com/search?q=code/V11_1_current_base/)** | **Продакшн-база (V11.1)**:<br>• Деплой/проверка: `APPLY_V11_1.sh`, `VERIFY_SHA256.sh`, `FILES.tsv`<br>• **Модифицированные файлы SGLang** (`payload/sp/sglang/`): `qwen_sparse_attn_backend.py`, `qsa/kernel.py`, `qsa/qsa_indexer.py`, `hyperconnection.py`, `hc_mix.py`, `w8a8_int8.py`, `qwen4_fast_int8.py`, `qwen4_humming_moe.py`, `qwen4_loopus_port.py`, `eagle_worker_v2.py`, `kv_cache_hook.py`, `model_runner.py`, `fused_moe_triton_config.py`<br>• Низкоуровневые патчи: `flashinfer/data/include/flashinfer/sampling.cuh`, `torch/utils/cpp_extension.py`<br>• **JSON-тайлы MoE под A100** (`payload/moe_cfg/`): 6 конфигов `E=256, N=512/1024/2048` INT8 W8A8<br>• **CUDA и скрипты** (`payload/opt/sglang_a100/`): `qwen4_sm80_ops_v10.cu`, `qwen4_sm80_ops_v11.cu`, `autotune_moe_v10.py`, `update_mtp_weights_v11_1.py`, `verify_mtp_equiv.py`, `probe_fp4_kv_sm80.py`, `probe_humming_sm80.py`, `multimodal_verify.py`, `run_quality_16.py` |
| **[code/V6\_FINAL/](https://www.google.com/search?q=code/V6_FINAL/)** | **7 боевых патчей** (`hc_mix.py`, `hyperconnection.py`, `kv_cache_hook.py`, `qwen4_fast_int8.py`, `qwen_sparse_attn_backend.py`, `w8a8_int8.py`, `flash_attn/__init__.py`) + `kernel/qwen4_sm80_ops_v6.cu` |
| **[code/rebuild\_scripts/](https://www.google.com/search?q=code/rebuild_scripts/)** | Подготовка весов: `fetch_int8.sh`, `prepare_int8_model.py`, `prepare_loop_model.py`, `prepare_virtual_model.py`, `qwen4_loopus_port.py`, `k2r.sh` |
| **[code/V10\_5\_SANITIZED\_REVIEW/](https://www.google.com/search?q=code/V10_5_SANITIZED_REVIEW/)** | Независимое ревью (`INDEPENDENT_REVIEW_20261208.md`) + 4 регрессионных сьюта (`test_bench_v105.py`, `test_equivalence_v105.py`, `test_kernel_contracts_v105.py`, `test_runtime_v105.py`) |
| **[code/V11\_2\_R1/](https://www.google.com/search?q=code/V11_2_R1/)** и **[code/DEPLOY\_V6BEST/](https://www.google.com/search?q=code/DEPLOY_V6BEST/)** | `perf_v6_same_ruler.py`, артефакты деплоя и эксперименты Humming v112 |
| **[code/DELTA\_V7\~V10\*](https://www.google.com/search?q=code/)** | Исторические дельта-пакеты (v7–v10.4) |

&lt;/details&gt;

### 4. Снапшоты, доказательства, документация и CI: `pod_snapshot/` · `history/` · `docs/` · `scripts/`

| Каталог | Описание |
|---|---|
| [pod\_snapshot/20261209/](https://www.google.com/search?q=pod_snapshot/20261209/) | Точный дифф `sglang_original/` vs `sglang_changed/`, `pip_freeze.txt`, конфиги и флаги |
| [history/zb12\_evidence/](https://www.google.com/search?q=history/zb12_evidence/) | **Полная доказательная база v1.2 (261 файл)**: JSON T00–T30, 30+ `runs/*/summary.json`, `microbench/`, `qapi/ab.json`, `final/compose.json` |
| [history/V11\_FINAL\_DELIVERY/](https://www.google.com/search?q=history/V11_FINAL_DELIVERY/) | Логи V11.1, эталон `mtp_equiv_gold.json` и приёмка `g1–g14` |
| [history/strata\_era/](https://www.google.com/search?q=history/strata_era/) | Замеры движков (llama.cpp / ExLlamaV3 / vLLM / SGLang / 910B2), разбор архитектуры Qwen4 и архив Strata Loop2 |
| [history/bundle\_baseline/](https://www.google.com/search?q=history/bundle_baseline/) · [delta\_stage/](https://www.google.com/search?q=history/delta_stage/) · [work/](https://www.google.com/search?q=history/work/) | Каталог ранних проблем (P01–P41), сырые MFU, логи R2–R6/V6/V9 и отладочные скрипты |
| [docs/](https://www.google.com/search?q=docs/) и [handoff/](https://www.google.com/search?q=handoff/) | Планы итераций (`ITER_01_PLAN.md`), спеки диагностики и акты приёмки |
| [scripts/check\_secrets.py](https://www.google.com/search?q=scripts/check_secrets.py) | Автосканер секретов (подключён к GitHub Actions CI для проверки PR перед коммитом) |

---

## 🚀 Быстрый старт за 5 минут

> **Что понадобится**: **A100-80GB (`sm_80`)** (или целевая GPU), веса **Qwen4-35B-A3B INT8 W8A8** (`Avesed/Qwen4-35B-A3B-INT8-W8A8`) и **Loop-адаптер**.

### Путь A: Сразу в бой с ZB1 v1.2 Final (Рекомендуем ⭐)

```bash
# 1. Прочти главное руководство v1.2
cat iterations/ZB1_ITER_01_v1_2_final/FINAL_HANDOFF_1_2.md

# 2. Собери локальный корпус >1.1M токенов
python3 iterations/ZB1_ITER_01_v1_2_final/bin/build_corpus.py

# 3. Накати флагманские патчи v1.2 (zb12ring + qsatriton)
bash iterations/ZB1_ITER_01_v1_2_final/patches/apply.sh zb12ring
bash iterations/ZB1_ITER_01_v1_2_final/patches/apply.sh qsatriton

# 4. Запусти честный бенчмарк + проверку KL-дрифта
bash iterations/ZB1_ITER_01_v1_2_final/bin/eval_profile.sh qsatriton quick
```

### Путь B: Сборка полного стека с нуля

1. **Среда**: по [`ENV.md`](ENV.md) поставь Python 3.11 / Torch 2.14.1 / CUDA 12.8 / Triton 3.8.0 / SGLang 1.0.0 / FA2 2.8.3.
2. **Патчи**: [code/V11\_1\_current\_base/APPLY\_V11\_1.sh](https://www.google.com/search?q=code/V11_1_current_base/APPLY_V11_1.sh) → [code/V6\_FINAL/](https://www.google.com/search?q=code/V6_FINAL/) → `zb12ring` и `qsatriton` из v1.2.
3. **Модель**: `prepare_int8_model.py` → `prepare_loop_model.py` (56 вирт. слоёв) → `update_mtp_weights_v11_1.py` (голова `c93e`).
4. **Сервисы**: старт через `serve_zb1.sh` (**`mamba=80` слотов для C16+**) и деплой QAPI через [iterations/ZB1\_ITER\_01\_v1\_2\_final/qapi/deploy.sh](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/qapi/deploy.sh).
5. **Проверка**: `bin/bench_zb1.py` + `kl_drift.py` + `soak.py`.

---

## ⚖️ Главное из 25 независимых вердиктов

Выжимка из [`VERDICTS.md`](VERDICTS.md), позволяющая сразу отличить **доказанные победы, исправимые баги и тупиковые ветки**:

| ID | Направление | Вердикт | Суть в одной строке |
|---|---|---|---|
| **V-23** | **QSA Decode на Triton (`qsatriton`)** | **🏆 WIN** | True-ruler c1 **+22.2% (200.8 t/s)**, C16 **+34.1% (1 048.8 t/s)**, `dNLL = 0` |
| **V-22** | **Фикс шага QSA Ring (`zb12ring`)** | **✅ Баг исправлен** | Выровнен шаг 4 vs 16 в 5 модулях; разблокированы широкие драфты |
| **V-05/PLE** | **Вынос PLE на NVMe (`plefp8`)** | **🔧 Готово к замерам** | HMM работает (`attr 88=1`); `uint8`-декодер обошёл `fp8e4nv`, VRAM **3.5 → 24 ГБ** |
| **V-01** | **Выбор Loop-адаптера** | **⚠️ Открытый RFC** | В проде LoopUS; по-токенное выравнивание с `Loop.safetensors` из Strata открыто |
| **V-02** | **`fast_int8 TIER=3`** | **✅ Оправдано** | T14 в v1.2 показал `dNLL < 0.003` для TIER 0–3 |
| **V-21** | **Accept rate под Loop2** | **🚀 P0 Рычаг №1** | Готовые драфты обучены без Loop2; самодистилляция откроет 320+ tok/s |
| **V-03** | **Старые рекорды «274 / 1 455»** | **❌ Невалидно (D)** | Голый `/generate` + без thinking + фикс. 159 ток.; запрещено как бейзлайн |
| **V-05** | **«FP4 KV убит на 16.7 t/s»** | **🔄 Нужен перетест** | Тестилось на фейковом FA2-шиме; на реальном FA2 не проверено (+6.5 ГБ VRAM) |
| **V-06/07** | **DFlash2 и `DRAFT > 4`** | **🔧 Баг лечится** | Упиралось в цепочку QSA и распаковку loop aux; гейт портирован в v1.2 |
| **V-09** | **Просадка C16 до 284** | **✅ Ошибка конфига (A)** | `MAMBA=24` при 5 слотах/запрос тихо резал C16 до 4; `mamba=80` вернул 1 087 |
| **V-12** | **HC INT8** | **☠️ Тупик (A)** | Качество упало до 5/16, сломались tool calls; HC строго BF16 (FP8 под вопросом) |
| **V-24** | **Древовидный драфт `topk=2`** | **☠️ Тупик** | QSA target verify и `replayssm` поддерживают только цепочку |
| **V-25** | **Полоса шума замеров** | **📏 Откалибровано** | c1 ±10%, C16 ±5%; все вердикты привязаны к полосе шума |

---

## 📜 Этапы эволюции проекта

| Этап | Даты | Ключевые инженерные вехи |
|---|---|---|
| **🌱 Phase 1 · Обзор движков** | `2026-10-25` – `11-07` | Сравнение llama.cpp / ik_llama.cpp / ExLlamaV3 / vLLM / SGLang / Ascend 910B2; первый Go-шлюз QAPI; Day-0 анализ архитектуры Qwen4. |
| **🔮 Phase 2 · Валидация Loop2** | `12-04` – `12-06` | Запуск 1M + официального Loop2 + MTP + GPU-зрения в Strata; слепые A/B-тесты подтвердили качественный скачок от Loop2. |
| **⚡ Phase 3 · Стек ядер SGLang** | `12-06` – `12-07` | Переход на SGLang 1.0.0 + INT8 W8A8 + LoopUS K=2 (56 слоёв); написаны `qwen4_sm80_ops` v1→v6; впервые на 1 GPU совмещены 1M + Loop2 + MTP + C16. |
| **🔥 Phase 4 · Независимый аудит** | `12-08` | Введён независимый аудит + 4 регрессионных сьюта; отброшены HC INT8 и фейковый FA2; 1M Prefill ускорен до `177.2–187.7 с`; выявлены HC mix (36%) и лимит `MAMBA=24`. |
| **🎯 Phase 5 · Прод и True Ruler** | `12-09` | Голова `c93e` + `mamba=80` + 800K KV + Radix Cache → C16 `1 086.7 tok/s`, пик `318 tok/s` (94,4% HBM); принят единый стандарт `chat + thinking ON + живой текст`. |
| **🚀 Phase 6 · ZB1 v1.2 Open Lab** | `12-10` | Релиз ZB1 v1.2 (`qsatriton` +22.2%/+34.1%, `cpp8k` +12.9%, `zb12ring`, `plefp8` +20.5 ГБ VRAM, QAPI v1.2) и переход к открытому сотворчеству. |

---

## 🤝 Как внести вклад, коллаборация и лицензия

Приветствуем любые **PR с CUDA/Triton-ядрами, патчами SGLang, профилями под другие GPU, доработками Go-шлюза и разборами неудачных экспериментов** (подробнее в [`CONTRIBUTING.md`](CONTRIBUTING.md)):

1. **🔒 Проверь секреты перед PR**: перед коммитом обязательно прогони `python3 scripts/check_secrets.py`, чтобы в твоих логах, конфигах и скриптах не осталось личных API-ключей, токенов, приватных ключей, реальных IP или локальных путей.
2. **📏 Отчитывайся по True Ruler**: указывай GPU/драйвер/версию движка, thinking ON/OFF, длины входа/выхода, прогрев, логи и грейд A/B/C/D (**отчёты о фейлах тоже очень важны**).
3. **↩️ Обратимость патчей**: описывай базовую версию, затронутые файлы и шаги `APPLY` / `RESTORE`; без весов моделей, закрытых бинарников и чужих нелицензированных исходников.
4. **🤖 ИИ-коллаборация**: проект активно развивается в связке с мультимодельными ИИ-агентами (Claude Opus 5.5, GPT-6.1 Sol, Gemini 4 Neon, DeepSeek V4.11017, Qwen4 Max, GLM-5.4 и др.) — смело приходите делать PR вместе со своими AI Coding Agents!
5. **📜 Лицензия и дисклеймер**: оригинальный код и документация под **[MIT License](https://www.google.com/search?q=LICENSE)**; модифицированные сторонние open-source файлы (SGLang / PyTorch / FlashInfer / Qwen и др.) сохраняют исходные лицензии ([NOTICE](https://www.google.com/search?q=NOTICE)). Репозиторий не содержит весов моделей и не аффилирован с вендорами железа или моделей.

&lt;div align=&quot;center&quot;&gt;

```text
  ╔══════════════════════════════════════════════════════════════════════╗
  ║  ⚡ ZHABENG OPEN LAB · К физическому пределу одной GPU — вместе!     ║
  ║  🌟 Star · 🍴 Fork & Mod · 💬 Бери RFC · 🛠️ Отправляй PR!           ║
  ╚══════════════════════════════════════════════════════════════════════╝
```

&lt;/div&gt;
