---
language:
  - he
  - en
license: mit
task_categories:
  - question-answering
  - text-retrieval
pretty_name: LongMemEval-Hebrew-102
size_categories:
  - n<1K
tags:
  - long-term-memory
  - agent-memory
  - benchmark
  - hebrew
  - multilingual
  - longmemeval
source_datasets:
  - xiaowu0162/longmemeval-cleaned
---

# Dataset Card for LongMemEval-Hebrew (`longmemeval_hebrew_102.jsonl` & `longmemeval_hebrew_pure_57.jsonl`)

## Overview

`LongMemEval-Hebrew-102` is a 102-question bilingual Modern Hebrew + English multi-session conversational memory suite derived from six 17-item chunks of the MIT-licensed [`xiaowu0162/longmemeval-cleaned`](https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned) oracle split introduced in **LongMemEval: Benchmarking Chat Assistants on Long-Term Interactive Memory** (Wu et al., ICLR 2025, [`arXiv:2410.10813`](https://arxiv.org/abs/2410.10813)).

To ensure complete benchmark transparency, we ship both files:
- **`datasets/longmemeval_hebrew_102.jsonl` (`102` items)**: The exact 6-chunk (`6 × 17 = 102`) bilingual workspace evaluation fixture (`57` full Modern Hebrew RTL instances + `45` English regression-control instances) used to verify zero cross-language degradation (`102 / 102 = 100.0%`).
- **`datasets/longmemeval_hebrew_pure_57.jsonl` (`57` items)**: The strict Hebrew-only subset where 100% of questions and `haystack_sessions` are in Modern Hebrew (`he-IL`, UTF-8 right-to-left).

## Exact Composition Breakdown

| `question_type` | `longmemeval_hebrew_102.jsonl` (Total) | Modern Hebrew (`he-IL`) Items | English Control (`en`) Items |
| --- | ---: | ---: | ---: |
| `single-session-assistant` | 42 | 42 | 0 |
| `single-session-preference` | 26 | 10 | 16 |
| `knowledge-update` | 17 | 1 | 16 |
| `single-session-user` | 17 | 4 | 13 |
| **Total** | **102** | **57** | **45** |

Every `question_id`, `haystack_session_ids`, `answer_session_ids`, `question_date`, and `haystack_dates` entry maps 1-to-1 to its upstream instance in `xiaowu0162/longmemeval-cleaned` (`longmemeval_oracle.json`).

## Schema

Each JSONL line contains the exact 9 fields expected by `xiaowu0162/LongMemEval`:

```json
{
  "question_id": "50635ada",
  "question_type": "knowledge-update",
  "question": "מה היה סטטוס הנוסע המתמיד הקודם שלי ב-United Airlines לפני שקיבלתי את הסטטוס הנוכחי?",
  "answer": "Premier Silver",
  "question_date": "2023/06/19 (Mon) 14:41",
  "haystack_dates": ["2022/09/16 (Fri) 13:18", "2023/05/30 (Tue) 03:31"],
  "haystack_session_ids": ["answer_dcd74827_1", "answer_dcd74827_2"],
  "haystack_sessions": [
    [
      {"role": "user", "content": "...", "has_answer": false},
      {"role": "assistant", "content": "...", "has_answer": true}
    ]
  ],
  "answer_session_ids": ["answer_dcd74827_1", "answer_dcd74827_2"]
}
```

## Linguistic & Morphological Phenomena Evaluated

Modern Hebrew conversational histories stress-test memory retrieval across five realistic phenomena:

1. **Inseparable Clitic Prefixes (`ב`, `ה`, `ו`, `כ`, `ל`, `מ`, `ש`)**: Prepositions, conjunctions, definite articles, and relativizers attach directly to nouns and proper names without whitespace (for example `ב-United Airlines`, `מהפסטיבל`, `לצרפתית`), causing naive whitespace BM25 tokenizers to miss exact term matches.
2. **Rich Verbal & Nominal Inflection**: Queries ask about events using different tense, person, gender, or number inflections than the stored turn (for example `התנדבתי` vs. `התנדבות`).
3. **Construct State (*Smikhut*) & Possessive Suffixes**: Compound noun phrases such as `סטטוס הנוסע המתמיד` ("frequent flyer status") shift surface forms between definite and construct states.
4. **Natural Hebrew-Latin Code-Switching**: Technical terms, brand names, airline tiers (`Premier Silver`), airports (`LAX`), and app names (`Duolingo`, `FluentU`) remain in Latin script inside right-to-left Hebrew sentences, matching real-world bilingual engineering and support chats.
5. **Bilingual Workspace Coexistence (`102` suite)**: Evaluates that enabling Semitic tokenization and RTL scripts introduces zero regressions on co-located English technical turns.

## Reproducible Evaluation

```bash
export MEMOREAL_API_KEY="mem_..."
export OPENAI_API_KEY="sk-..."   # Optional: omit when running --retrieval-only

# Full 102-item bilingual suite:
python3 evaluate_memoreal.py \
  --base-url https://memoreal.kolivri.com/v1 \
  --dataset datasets/longmemeval_hebrew_102.jsonl \
  --out outputs/memoreal_hebrew_102.jsonl \
  --measure-latency

# Strict 57-item Modern Hebrew subset (--retrieval-only, $0 OpenAI spend):
python3 evaluate_memoreal.py \
  --base-url https://memoreal.kolivri.com/v1 \
  --dataset datasets/longmemeval_hebrew_pure_57.jsonl \
  --retrieval-only \
  --measure-latency
```

## License & Citation

Released under the **MIT License**, preserving upstream attribution to the LongMemEval authors:

```bibtex
@inproceedings{wu2025longmemeval,
  title={LongMemEval: Benchmarking Chat Assistants on Long-Term Interactive Memory},
  author={Di Wu and Hongwei Wang and Wenhao Yu and Yuwei Zhang and Kai-Wei Chang and Dong Yu},
  booktitle={International Conference on Learning Representations (ICLR)},
  year={2025},
  url={https://arxiv.org/abs/2410.10813}
}
```
