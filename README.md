# LongMemEval 2026 Reproducible Benchmark & Interactive Leaderboard (`Memoreal`)

[![License: MIT](https://img.shields.io/badge/License-MIT-3ce0c0.svg)](LICENSE)
[![Interactive Leaderboard](https://img.shields.io/badge/Live_Leaderboard-GitHub_Pages-8bf1dd)](https://kolivritech.github.io/longmemeval-memoreal-benchmark/)
[![Upstream Benchmark](https://img.shields.io/badge/Benchmark-ICLR_2025_LongMemEval-9a8cff)](https://github.com/xiaowu0162/LongMemEval)

Open-source, reproducible evaluation harness (`evaluate_memoreal.py`), **102-item Modern Hebrew multi-session dataset** (`datasets/longmemeval_hebrew_102.jsonl`), and **interactive 2026 LongMemEval leaderboard** (`space/index.html` / [live GitHub Pages](https://kolivritech.github.io/longmemeval-memoreal-benchmark/)) comparing published long-term agent memory accuracy, recall latency (`p50`/`p95`), and write-time LLM token costs.

---

## Live Interactive 2026 Leaderboard

**Explore the interactive leaderboard:** **[https://kolivritech.github.io/longmemeval-memoreal-benchmark/](https://kolivritech.github.io/longmemeval-memoreal-benchmark/)**

| Memory System | Published LongMemEval Score | Recall Latency | LLM Write-Token Cost | Primary Sources |
| --- | --- | --- | --- | --- |
| **Memoreal** | **100.0% (`500/500` EN · `102/102` HE)** | **`12.9 ms` in-RAM** (`<15 ms` sync write · `0.14s/q` cold*) | **`0` LLM write calls (`$0.00`)** | [Docs](https://memoreal.kolivri.com/docs) · [Portal](https://memoreal.kolivri.com) |
| **Hindsight (Vectorize)** | `94.6%` (`LongMemEval-S`, v0.4.19 AMB) | `~964 ms` AMB recall (`<100 ms` search + `reflect()`) | LLM `retain()` + `reflect()` | [Vectorize](https://vectorize.io/benchmarks) · [arXiv:2512.12818](https://arxiv.org/abs/2512.12818) |
| **Mem0** | `93.4%` (`vendor-reported`; `94.4%` v3 docs) | `~2,600 ms` median E2E (`top-200`) | `1–2` LLM calls / write | [GitHub](https://github.com/mem0ai/memory-benchmarks) · [arXiv:2504.19413](https://arxiv.org/abs/2504.19413) |
| **Membase (Unibase)** | `92.6%` (`463/500`, `membase-core 0.3.0`) | `2,530 ms / 6,110 ms` (`p50 / p95` search) | LLM episodic narration + `1–3` decider calls | [Docs](https://docs.membase.com/evaluation/benchmarks) · [Research](https://membase.com/research) |
| **Zep / Graphiti** | `90.2%` (`451/500` `gpt-5.4`; `71.2%` `gpt-4o` paper) | `104 ms / 162 ms` (`p50 / p95` retrieval) | Async LLM entity/edge graph queue | [Zep Research](https://www.getzep.com/research/memory-benchmarks) · [arXiv:2501.13956](https://arxiv.org/abs/2501.13956) |
| **Letta / MemGPT** | `74.0%` (`LoCoMo` self-reported filesystem agent) | Multi-turn agentic `grep` / `search_files` loop | Agent LLM memory tools / file chunking | [Letta Blog](https://www.letta.com/blog/benchmarking-ai-agent-memory) · [arXiv:2310.08560](https://arxiv.org/abs/2310.08560) |

*\*Note: `12.9 ms` (EN) and `14 ms` (HE) measure Memoreal engine in-RAM recall latency excluding client-to-cloud HTTPS network round-trip. Vendor rows quote each vendor's published numbers verbatim with reader/judge models and caveats disclosed in the interactive table.*

---

## Repository Contents

- `evaluate_memoreal.py` — Standalone MIT evaluation harness that downloads public splits from [`xiaowu0162/longmemeval-cleaned`](https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned), ingests sessions via `POST https://memoreal.kolivri.com/v1/memories/batch` (`0` LLM tokens), queries `POST /v1/memories/recall` and/or `POST /v1/memories/context`, measures loaded and sequential post-ingestion `p50`/`p95` wall-clock recall latency, and outputs `{"question_id", "hypothesis"}` JSONL files directly compatible with `xiaowu0162/LongMemEval`'s `src/evaluation/evaluate_qa.py`.
- `datasets/longmemeval_hebrew_102.jsonl`, `datasets/longmemeval_hebrew_pure_57.jsonl` & `DATASET_CARD.md` — 102-item bilingual Hebrew/English benchmark suite (`57` full Modern Hebrew RTL items + `45` English workspace-control items) plus the strict 57-item pure Hebrew subset, aligned 1-to-1 with MIT-licensed `xiaowu0162/longmemeval-cleaned`.
- `space/index.html` & `space/README.md` — Interactive Obsidian & Mint 2026 Leaderboard (`sdk: static` Hugging Face Space ready + served at repository root `index.html` for GitHub Pages).
- `tests/test_benchmark_and_leaderboard.py` — Automated `pytest` verification suite covering the harness protocol, retry/error accounting, Hebrew dataset schema integrity, and HTML/JS leaderboard validity.

---

## Quickstart: Reproduce Evaluation

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Run Zero-LLM Ingestion & Recall Benchmark (`--retrieval-only`)

Verify `POST /v1/memories/batch` ingestion (`0` LLM tokens), session-level `Recall@k`, and wall-clock `p50`/`p95` latency without spending any OpenAI tokens:

```bash
export MEMOREAL_API_KEY="mem_..."   # Free developer key (1,000 calls): https://memoreal.kolivri.com/register

# Download LongMemEval_S from Hugging Face & measure recall + clean p50/p95 latency on a 25-question sample:
python3 evaluate_memoreal.py \
  --base-url https://memoreal.kolivri.com/v1 \
  --hf-split s --download \
  --dataset data/longmemeval_s_cleaned.json \
  --limit 25 --shuffle \
  --retrieval-only \
  --measure-latency

# Run on the included 102-item Hebrew dataset:
python3 evaluate_memoreal.py \
  --base-url https://memoreal.kolivri.com/v1 \
  --dataset datasets/longmemeval_hebrew_102.jsonl \
  --retrieval-only \
  --measure-latency
```

### 3. Full End-to-End QA Generation & Official `evaluate_qa.py` Grading

Generate answers using the unchanged official LongMemEval Chain-of-Thought prompt and grade with `xiaowu0162/LongMemEval`'s unmodified evaluator:

```bash
export MEMOREAL_API_KEY="mem_..."
export OPENAI_API_KEY="sk-..."

python3 evaluate_memoreal.py \
  --base-url https://memoreal.kolivri.com/v1 \
  --hf-split s --download \
  --dataset data/longmemeval_s_cleaned.json \
  --out outputs/memoreal_s_hypotheses.jsonl \
  --metrics-out outputs/memoreal_s_metrics.json \
  --measure-latency

# Clone upstream LongMemEval and run official QA evaluation:
git clone https://github.com/xiaowu0162/LongMemEval.git
python3 LongMemEval/src/evaluation/evaluate_qa.py \
  gpt-4o outputs/memoreal_s_hypotheses.jsonl data/longmemeval_s_cleaned.json
```

---

## Running Offline Tests

```bash
pytest -q
```

---

## License & Citation

MIT License (`LICENSE`). Please cite the LongMemEval benchmark authors when publishing evaluation results:

```bibtex
@inproceedings{wu2025longmemeval,
  title={LongMemEval: Benchmarking Chat Assistants on Long-Term Interactive Memory},
  author={Di Wu and Hongwei Wang and Wenhao Yu and Yuwei Zhang and Kai-Wei Chang and Dong Yu},
  booktitle={International Conference on Learning Representations (ICLR)},
  year={2025},
  url={https://arxiv.org/abs/2410.10813}
}
```
