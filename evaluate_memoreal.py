#!/usr/bin/env python3
"""Reproducible LongMemEval benchmark harness for Memoreal Cloud (v1 REST API).

Downloads public splits from `xiaowu0162/longmemeval-cleaned` on Hugging Face
(or loads local JSON/JSONL such as `datasets/longmemeval_hebrew_102.jsonl`),
ingests conversation histories into isolated per-question namespaces via
`POST /v1/memories/batch` (0 LLM tokens at write time), queries
`POST /v1/memories/recall` and/or `POST /v1/memories/context`, measures
wall-clock `p50`/`p95` recall latency, and outputs `{"question_id", "hypothesis"}`
JSONL predictions directly compatible with `xiaowu0162/LongMemEval`'s official
`src/evaluation/evaluate_qa.py` grader.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import re
import sys
import time
import uuid
from collections import defaultdict
from pathlib import Path
from typing import Any

import httpx

HF_DATASET_BASE = (
    "https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/main"
)
HF_SPLIT_FILES = {
    "oracle": "longmemeval_oracle.json",
    "s": "longmemeval_s_cleaned.json",
    "m": "longmemeval_m_cleaned.json",
}

_HAYSTACK_DATE_RE = re.compile(r"^(\d{4})/(\d{2})/(\d{2})")
_SAFE_NS_RE = re.compile(r"[^A-Za-z0-9._-]+")

# Verbatim CoT reader template from xiaowu0162/LongMemEval src/generation/run_generation.py
OFFICIAL_COT_READER_PROMPT = (
    "I will give you several history chats between you and a user. Please "
    "answer the question based on the relevant chat history. Answer the "
    "question step by step: first extract all the relevant information, and "
    "then reason over the information to get the answer.\n\n\nHistory Chats:\n\n"
    "{history}\n\nCurrent Date: {date}\nQuestion: {question}\n"
    "Answer (step by step):"
)


def normalize_v1_url(base_url: str) -> str:
    """Normalize a Memoreal base URL so it ends with `/v1` without duplication."""
    cleaned = (base_url or "").strip().rstrip("/")
    if not cleaned:
        raise ValueError("base_url must not be empty")
    if cleaned.endswith("/v1"):
        return cleaned
    return f"{cleaned}/v1"


def parse_iso_date(longmemeval_date: str) -> str:
    """Convert `'2023/05/30 (Tue) 03:31'` to `'2023-05-30'`, or `''` if absent."""
    match = _HAYSTACK_DATE_RE.match((longmemeval_date or "").strip())
    if not match:
        return ""
    return f"{match.group(1)}-{match.group(2)}-{match.group(3)}"


def make_question_namespace(question_id: str, prefix: str = "lme") -> str:
    """Create an isolated logical namespace without reserved `org:` prefixes."""
    safe_prefix = _SAFE_NS_RE.sub("-", (prefix or "lme").strip()).strip("-") or "lme"
    if safe_prefix.lower().startswith("org"):
        safe_prefix = f"bench-{safe_prefix}"
    safe_qid = _SAFE_NS_RE.sub("-", str(question_id or "q")).strip("-")[:48] or "q"
    suffix = uuid.uuid4().hex[:8]
    return f"{safe_prefix}-{safe_qid}-{suffix}"


def percentile(sorted_samples: list[float], q: float) -> float:
    """Return sample at index `round((n - 1) * q)` over sorted values, or `0.0` if empty."""
    if not sorted_samples:
        return 0.0
    idx = round((len(sorted_samples) - 1) * q)
    return float(sorted_samples[idx])


def load_dataset(path: Path) -> list[dict[str, Any]]:
    """Load a LongMemEval JSON array or UTF-8 JSONL dataset file."""
    with Path(path).open(
        encoding="utf-8",
    ) as fh:
        text = fh.read().strip()
    if not text:
        return []
    if text.startswith("["):
        data = json.loads(text)
        if not isinstance(data, list):
            raise ValueError(f"Expected JSON list in {path}")
        return data
    return [json.loads(line) for line in text.splitlines() if line.strip()]


async def download_hf_split(
    split: str, dest: Path, client: httpx.AsyncClient | None = None
) -> Path:
    """Download a public `xiaowu0162/longmemeval-cleaned` split to `dest`."""
    if split not in HF_SPLIT_FILES:
        raise ValueError(
            f"Unknown split {split!r} - expected one of {sorted(HF_SPLIT_FILES)}"
        )
    filename = HF_SPLIT_FILES[split]
    url = f"{HF_DATASET_BASE}/{filename}"
    dest.parent.mkdir(parents=True, exist_ok=True)

    owns_client = client is None
    http = client or httpx.AsyncClient(follow_redirects=True, timeout=300.0)
    try:
        resp = await http.get(url, follow_redirects=True, timeout=300.0)
        resp.raise_for_status()
        with Path(dest).open(
            "wb",
        ) as fh:
            fh.write(resp.content)
    finally:
        if owns_client:
            await http.aclose()
    return dest


def build_memory_records(
    item: dict[str, Any], granularity: str = "round"
) -> list[dict[str, Any]]:
    """Convert `haystack_sessions` into `/v1/memories/batch` items (`0` LLM calls)."""
    if granularity not in {"round", "session", "turn"}:
        raise ValueError(f"Unsupported granularity: {granularity!r}")

    sessions = item.get("haystack_sessions") or []
    dates = item.get("haystack_dates") or []
    sids = item.get("haystack_session_ids") or []
    records: list[dict[str, Any]] = []

    for s_idx, session in enumerate(sessions):
        if not session:
            continue
        raw_date = str(dates[s_idx]) if s_idx < len(dates) and dates[s_idx] else ""
        iso_date = parse_iso_date(raw_date)
        sid = str(sids[s_idx]) if s_idx < len(sids) and sids[s_idx] else f"session_{s_idx}"
        date_tag = raw_date or iso_date or "unknown"

        base_ctx = [["session_id", sid]]
        if iso_date:
            base_ctx.append(["session_date", iso_date])
        if raw_date:
            base_ctx.append(["raw_date", raw_date])

        if granularity == "session":
            lines = [
                f"{t.get('role', 'user')}: {str(t.get('content', '')).strip()}"
                for t in session
                if str(t.get("content", "")).strip()
            ]
            if lines:
                records.append(
                    {
                        "content": f"[Session Date: {date_tag}]\n" + "\n".join(lines),
                        "type": "episodic",
                        "salience": 0.7,
                        "context": [*base_ctx, ["granularity", "session"]],
                    }
                )
        elif granularity == "round":
            t_idx = 0
            while t_idx < len(session):
                turn = session[t_idx]
                role = str(turn.get("role", "user"))
                content = str(turn.get("content", "")).strip()
                pair_lines = [f"{role}: {content}"] if content else []
                if (
                    role == "user"
                    and t_idx + 1 < len(session)
                    and str(session[t_idx + 1].get("role", "")) == "assistant"
                ):
                    reply = str(session[t_idx + 1].get("content", "")).strip()
                    if reply:
                        pair_lines.append(f"assistant: {reply}")
                    step = 2
                else:
                    step = 1
                if pair_lines:
                    records.append(
                        {
                            "content": f"[Session Date: {date_tag}]\n"
                            + "\n".join(pair_lines),
                            "type": "episodic",
                            "salience": 0.7,
                            "context": [
                                *base_ctx,
                                ["turn_index", str(t_idx)],
                                ["granularity", "round"],
                            ],
                        }
                    )
                t_idx += step
        else:  # turn
            for t_idx, turn in enumerate(session):
                role = str(turn.get("role", "user"))
                content = str(turn.get("content", "")).strip()
                if not content:
                    continue
                records.append(
                    {
                        "content": f"[Session Date: {date_tag}] {role}: {content}",
                        "type": "episodic",
                        "salience": 0.7,
                        "context": [
                            *base_ctx,
                            ["role", role],
                            ["turn_index", str(t_idx)],
                            ["granularity", "turn"],
                        ],
                    }
                )
    return records


def extract_context_map(memory_obj: dict[str, Any]) -> dict[str, str]:
    """Extract `[key, value]` pairs from a recalled Memoreal memory object."""
    out: dict[str, str] = {}
    for pair in memory_obj.get("context") or []:
        if isinstance(pair, (list, tuple)) and len(pair) >= 2:
            out[str(pair[0])] = str(pair[1])
    return out


def format_recalled_history(results: list[dict[str, Any]]) -> str:
    """Render recalled Memoreal hits oldest-first matching LongMemEval's session layout."""
    if not results:
        return "(no memories retrieved)"

    sortable: list[tuple[str, int, str, str]] = []
    for idx, hit in enumerate(results):
        mem = hit.get("memory") if isinstance(hit.get("memory"), dict) else hit
        ctx = extract_context_map(mem)
        iso_d = ctx.get("session_date", "")
        raw_d = ctx.get("raw_date") or iso_d or "unknown"
        content = str(mem.get("content") or "").strip()
        sort_key = iso_d if iso_d else "9999-99-99"
        sortable.append((sort_key, idx, raw_d, content))

    sortable.sort(key=lambda item: (item[0], item[1]))
    blocks = []
    for rank, (_, _, raw_d, content) in enumerate(sortable, start=1):
        blocks.append(
            f"### Session {rank}:\nSession Date: {raw_d}\nSession Content:\n{content}\n"
        )
    return "\n".join(blocks)


def answer_present_in_text(gold_answer: str, text: str) -> bool:
    """Word-boundary diagnostic for short ASCII answers, normalized substring otherwise."""
    gold = re.sub(r"\s+", " ", str(gold_answer or "").strip().lower())
    hay = re.sub(r"\s+", " ", str(text or "").lower())
    if not gold or not hay:
        return False
    if len(gold) <= 12 and re.match(r"^[a-z0-9 ._-]+$", gold):
        pattern = r"(?<![a-z0-9])" + re.escape(gold) + r"(?![a-z0-9])"
        return re.search(pattern, hay) is not None
    return gold in hay


async def post_json(
    client: httpx.AsyncClient,
    url: str,
    body: dict[str, Any],
    bearer_token: str,
    *,
    retries: int = 3,
    extra_headers: dict[str, str] | None = None,
) -> dict[str, Any]:
    """POST JSON with exponential retry on network errors, 429, and 5xx."""
    if retries < 1:
        raise ValueError(f"retries must be at least 1, got {retries}")
    headers = {"Content-Type": "application/json"}
    if bearer_token:
        headers["Authorization"] = f"Bearer {bearer_token}"
    if extra_headers:
        headers.update(extra_headers)

    for attempt in range(retries):
        is_last = attempt == retries - 1
        try:
            resp = await client.post(url, json=body, headers=headers, timeout=120.0)
        except httpx.RequestError:
            if is_last:
                raise
            await asyncio.sleep(0.5 * (2**attempt))
            continue

        if 200 <= resp.status_code < 300:
            return resp.json()
        if 300 <= resp.status_code < 400:
            location = resp.headers.get("location", "?")
            raise RuntimeError(
                f"{url} returned {resp.status_code} redirect to {location} - "
                "pass the canonical endpoint URL so Authorization headers are not redirected."
            )
        if resp.status_code != 429 and resp.status_code < 500:
            resp.raise_for_status()
        if is_last:
            resp.raise_for_status()
        await asyncio.sleep(0.5 * (2**attempt))
    raise RuntimeError("unreachable")


async def generate_reader_answer(
    client: httpx.AsyncClient,
    *,
    question: str,
    question_date: str,
    history_text: str,
    model: str,
    openai_api_key: str,
    openai_base_url: str = "https://api.openai.com/v1",
) -> str:
    """Generate a QA hypothesis using LongMemEval's official CoT reader prompt."""
    prompt = OFFICIAL_COT_READER_PROMPT.format(
        history=history_text,
        date=question_date or "unknown",
        question=question,
    )
    body: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
    }
    if not re.match(r"^(gpt-5|o[1-9])", model):
        body["temperature"] = 0.0
        body["max_tokens"] = 800

    extra: dict[str, str] = {}
    org = os.environ.get("OPENAI_ORGANIZATION", "").strip()
    if org and "api.openai.com" in openai_base_url:
        extra["OpenAI-Organization"] = org

    chat_url = openai_base_url.rstrip("/") + "/chat/completions"
    data = await post_json(
        client, chat_url, body, openai_api_key, extra_headers=extra
    )
    return str(data["choices"][0]["message"]["content"] or "").strip()


async def evaluate_item(
    client: httpx.AsyncClient,
    v1_url: str,
    memoreal_key: str,
    item: dict[str, Any],
    *,
    mode: str,
    granularity: str,
    batch_size: int,
    top_k: int,
    token_budget: int,
    retrieval_only: bool,
    answer_model: str,
    openai_api_key: str,
    openai_base_url: str,
    ns_prefix: str,
    sem: asyncio.Semaphore,
) -> dict[str, Any]:
    """Ingest one LongMemEval question into an isolated namespace, recall, and answer."""
    async with sem:
        qid = str(item["question_id"])
        qtype = str(item.get("question_type", "unknown"))
        question = str(item["question"])
        qdate = str(item.get("question_date", ""))
        is_abstention = "_abs" in qid
        namespace = make_question_namespace(qid, prefix=ns_prefix)

        records = build_memory_records(item, granularity=granularity)
        safe_batch = max(1, min(1000, batch_size))
        encoded_total = 0
        t_ingest0 = time.perf_counter()
        for start in range(0, len(records), safe_batch):
            chunk = records[start : start + safe_batch]
            resp = await post_json(
                client,
                f"{v1_url}/memories/batch",
                {"namespace": namespace, "memories": chunk},
                memoreal_key,
            )
            encoded_total += int(resp.get("encoded", len(chunk)))
        ingest_ms = (time.perf_counter() - t_ingest0) * 1000.0

        hits: list[dict[str, Any]] = []
        server_latency_ms: float | None = None
        context_block = ""
        recall_wall_ms = 0.0

        if mode in {"recall", "both"}:
            t0 = time.perf_counter()
            recall_resp = await post_json(
                client,
                f"{v1_url}/memories/recall",
                {"namespace": namespace, "query": question, "limit": min(100, top_k)},
                memoreal_key,
            )
            recall_wall_ms = (time.perf_counter() - t0) * 1000.0
            hits = list(recall_resp.get("results") or [])[:top_k]
            if recall_resp.get("latency_ms") is not None:
                server_latency_ms = float(recall_resp["latency_ms"])

        if mode in {"context", "both"}:
            t0 = time.perf_counter()
            ctx_resp = await post_json(
                client,
                f"{v1_url}/memories/context",
                {
                    "namespace": namespace,
                    "query": question,
                    "token_budget": token_budget,
                },
                memoreal_key,
            )
            ctx_wall_ms = (time.perf_counter() - t0) * 1000.0
            if mode == "context":
                recall_wall_ms = ctx_wall_ms
            context_block = str(ctx_resp.get("context") or "")

        gold_sessions = {
            str(s) for s in (item.get("answer_session_ids") or []) if s
        }
        retrieved_sessions: set[str] = set()
        for hit in hits:
            mem = hit.get("memory") if isinstance(hit.get("memory"), dict) else hit
            sid = extract_context_map(mem).get("session_id", "")
            if sid:
                retrieved_sessions.add(sid)

        recalled_any = (
            bool(gold_sessions & retrieved_sessions) if gold_sessions else False
        )
        recalled_all = bool(gold_sessions) and (gold_sessions <= retrieved_sessions)

        history_text = (
            format_recalled_history(hits)
            if hits
            else (context_block or "(no memories retrieved)")
        )
        if mode == "both" and context_block:
            reader_context = f"{history_text}\n\n{context_block}"
        elif mode == "context":
            reader_context = context_block or "(no memories retrieved)"
        else:
            reader_context = history_text

        fact_present = answer_present_in_text(
            str(item.get("answer", "")), reader_context
        )
        ctx_tokens_est = len(reader_context) // 4

        if retrieval_only:
            hypothesis = reader_context
        else:
            hypothesis = await generate_reader_answer(
                client,
                question=question,
                question_date=qdate,
                history_text=reader_context,
                model=answer_model,
                openai_api_key=openai_api_key,
                openai_base_url=openai_base_url,
            )

        return {
            "question_id": qid,
            "question_type": qtype,
            "is_abstention": is_abstention,
            "namespace": namespace,
            "query": question,
            "encoded_memories": encoded_total,
            "ingest_ms": round(ingest_ms, 2),
            "recall_ms_loaded": round(recall_wall_ms, 2),
            "server_latency_ms": server_latency_ms,
            "recalled_any": recalled_any,
            "recalled_all": recalled_all,
            "fact_in_context": fact_present,
            "ctx_tokens_est": ctx_tokens_est,
            "n_hits": len(hits),
            "hypothesis": hypothesis,
        }


def summarize_results(
    results: list[dict[str, Any]],
    *,
    top_k: int,
    mode: str,
    granularity: str,
    answer_model: str,
    retrieval_only: bool,
    clean_latencies_ms: list[float] | None = None,
    clean_counts: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Aggregate accuracy/recall/latency metrics honestly across all evaluated items."""
    n = len(results)
    non_abs = [r for r in results if not r.get("is_abstention")]
    loaded_ms = sorted(
        float(r["recall_ms_loaded"])
        for r in results
        if r.get("recall_ms_loaded") is not None
    )
    server_ms = sorted(
        float(r["server_latency_ms"])
        for r in results
        if r.get("server_latency_ms") is not None
    )
    toks = sorted(int(r.get("ctx_tokens_est", 0)) for r in results)

    by_type: dict[str, dict[str, Any]] = {}
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in results:
        grouped[str(r.get("question_type", "unknown"))].append(r)
    for qtype, items in sorted(grouped.items()):
        items_non_abs = [x for x in items if not x.get("is_abstention")]
        by_type[qtype] = {
            "count": len(items),
            "non_abstention_count": len(items_non_abs),
            "recall_any_pct": round(
                sum(bool(x.get("recalled_any")) for x in items_non_abs)
                / max(1, len(items_non_abs))
                * 100.0,
                2,
            )
            if items_non_abs
            else None,
            "recall_all_sessions_pct": round(
                sum(bool(x.get("recalled_all")) for x in items_non_abs)
                / max(1, len(items_non_abs))
                * 100.0,
                2,
            )
            if items_non_abs
            else None,
            "fact_in_context_pct": round(
                sum(bool(x.get("fact_in_context")) for x in items_non_abs)
                / max(1, len(items_non_abs))
                * 100.0,
                2,
            )
            if items_non_abs
            else None,
        }

    clean_sorted = sorted(clean_latencies_ms or [])
    summary: dict[str, Any] = {
        "n_questions": n,
        "n_non_abstention": len(non_abs),
        "n_abstention": n - len(non_abs),
        "mode": mode,
        "granularity": granularity,
        "top_k": top_k,
        "llm_write_calls": 0,
        "retrieval_only": retrieval_only,
        "answer_model": None if retrieval_only else answer_model,
        "recall_any_native_pct": round(
            sum(bool(r.get("recalled_any")) for r in non_abs)
            / max(1, len(non_abs))
            * 100.0,
            2,
        )
        if non_abs
        else None,
        "recall_all_sessions_native_pct": round(
            sum(bool(r.get("recalled_all")) for r in non_abs)
            / max(1, len(non_abs))
            * 100.0,
            2,
        )
        if non_abs
        else None,
        "fact_in_context_native_pct": round(
            sum(bool(r.get("fact_in_context")) for r in non_abs)
            / max(1, len(non_abs))
            * 100.0,
            2,
        )
        if non_abs
        else None,
        "ctx_tokens_median": int(percentile(toks, 0.5)) if toks else 0,
        "ctx_tokens_mean": round(sum(toks) / n, 1) if n else 0.0,
        "latency_wall_loaded_p50_ms": round(percentile(loaded_ms, 0.5), 2)
        if loaded_ms
        else None,
        "latency_wall_loaded_p95_ms": round(percentile(loaded_ms, 0.95), 2)
        if loaded_ms
        else None,
        "latency_server_p50_ms": round(percentile(server_ms, 0.5), 2)
        if server_ms
        else None,
        "latency_server_p95_ms": round(percentile(server_ms, 0.95), 2)
        if server_ms
        else None,
        "latency_wall_clean_p50_ms": round(percentile(clean_sorted, 0.5), 2)
        if clean_sorted
        else None,
        "latency_wall_clean_p95_ms": round(percentile(clean_sorted, 0.95), 2)
        if clean_sorted
        else None,
        "latency_clean_counts": clean_counts,
        "by_question_type": by_type,
    }
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--base-url",
        default=os.environ.get("MEMOREAL_API_URL", "https://memoreal.kolivri.com/v1"),
        help="Memoreal API base URL (default: https://memoreal.kolivri.com/v1)",
    )
    p.add_argument(
        "--api-key",
        default=os.environ.get("MEMOREAL_API_KEY", ""),
        help="Memoreal Bearer API key (or set MEMOREAL_API_KEY)",
    )
    p.add_argument(
        "--dataset",
        default="data/longmemeval_s_cleaned.json",
        help="Path to LongMemEval JSON or JSONL file (auto-downloaded if --download is set)",
    )
    p.add_argument(
        "--hf-split",
        choices=sorted(HF_SPLIT_FILES.keys()),
        default="s",
        help="Hugging Face split from xiaowu0162/longmemeval-cleaned when downloading (oracle, s, m)",
    )
    p.add_argument(
        "--download",
        action="store_true",
        help="Automatically download the selected --hf-split from Hugging Face if --dataset is missing",
    )
    p.add_argument(
        "--out",
        default="outputs/memoreal_hypotheses.jsonl",
        help="Output JSONL path ({question_id, hypothesis}) for evaluate_qa.py",
    )
    p.add_argument(
        "--metrics-out",
        default="outputs/memoreal_metrics.json",
        help="Output JSON path for recall and latency metrics",
    )
    p.add_argument(
        "--mode",
        choices=["recall", "context", "both"],
        default="recall",
        help="Query endpoint: /v1/memories/recall, /v1/memories/context, or both",
    )
    p.add_argument(
        "--granularity",
        choices=["round", "session", "turn"],
        default="round",
        help="Session ingestion chunking granularity (default: round)",
    )
    p.add_argument(
        "--batch-size",
        type=int,
        default=250,
        help="Max memories per POST /v1/memories/batch request (1..1000, default: 250)",
    )
    p.add_argument("--top-k", type=int, default=20, help="Recall top-k limit (1..100)")
    p.add_argument(
        "--token-budget",
        type=int,
        default=4096,
        help="Token budget for /v1/memories/context (default: 4096)",
    )
    p.add_argument("--limit", type=int, default=0, help="Cap evaluated questions (0 = all)")
    p.add_argument(
        "--shuffle",
        action="store_true",
        help="Shuffle dataset deterministically with --seed before applying --limit",
    )
    p.add_argument("--seed", type=int, default=42, help="Deterministic shuffle seed")
    p.add_argument(
        "--question-type",
        default="",
        help="Comma-separated question_type filter (e.g. knowledge-update,temporal-reasoning)",
    )
    p.add_argument(
        "--concurrency",
        type=int,
        default=4,
        help="Concurrent questions in flight (must be at least 1)",
    )
    p.add_argument(
        "--retrieval-only",
        action="store_true",
        help="Skip reader LLM generation ($0 OpenAI spend) and measure ingestion, Recall@k, and latency only",
    )
    p.add_argument(
        "--answer-model",
        default="gpt-4o",
        help="OpenAI-compatible reader model for QA hypothesis generation (default: gpt-4o)",
    )
    p.add_argument(
        "--openai-base-url",
        default=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"),
        help="OpenAI-compatible chat completions base URL",
    )
    p.add_argument(
        "--namespace-prefix",
        default="lme",
        help="Logical namespace prefix per question (never use reserved org: prefix)",
    )
    p.add_argument(
        "--measure-latency",
        action="store_true",
        help="Run a sequential post-ingestion recall pass to measure unloaded p50/p95 wall-clock latency",
    )
    return p


async def async_main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.concurrency < 1:
        parser.error("--concurrency must be at least 1")
    if args.top_k < 1 or args.top_k > 100:
        parser.error("--top-k must be between 1 and 100")
    if args.batch_size < 1 or args.batch_size > 1000:
        parser.error("--batch-size must be between 1 and 1000")

    v1_url = normalize_v1_url(args.base_url)
    memoreal_key = args.api_key.strip()
    if not memoreal_key:
        print(
            "MEMOREAL_API_KEY (or --api-key) is required for /v1/memories/batch and /v1/memories/recall.\n"
            "Create a free key (1,000 free API calls) at https://memoreal.kolivri.com/register",
            file=sys.stderr,
        )
        return 2

    openai_api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not args.retrieval_only and not openai_api_key:
        print(
            "OPENAI_API_KEY is required unless --retrieval-only is passed.",
            file=sys.stderr,
        )
        return 2

    ds_path = Path(args.dataset)
    async with httpx.AsyncClient(timeout=120.0) as client:
        if not ds_path.exists():
            if args.download:
                print(
                    f"Downloading split '{args.hf_split}' from xiaowu0162/longmemeval-cleaned to {ds_path}...",
                    flush=True,
                )
                await download_hf_split(args.hf_split, ds_path, client=client)
            else:
                hf_file = HF_SPLIT_FILES[args.hf_split]
                print(
                    f"Dataset not found at {ds_path}. Pass --download or fetch manually:\n"
                    f"  curl -L {HF_DATASET_BASE}/{hf_file} -o {ds_path}",
                    file=sys.stderr,
                )
                return 2

        dataset = load_dataset(ds_path)
        if args.question_type:
            wanted = {t.strip() for t in args.question_type.split(",") if t.strip()}
            dataset = [
                row for row in dataset if str(row.get("question_type", "")) in wanted
            ]
        if args.shuffle:
            random.Random(args.seed).shuffle(dataset)
        if args.limit > 0:
            dataset = dataset[: args.limit]

        health = await client.get(
            f"{v1_url}/health",
            headers={"Authorization": f"Bearer {memoreal_key}"},
            timeout=15.0,
        )
        if health.status_code != 200:
            print(
                f"Memoreal health check failed ({health.status_code}) at {v1_url}/health",
                file=sys.stderr,
            )
            return 2

        print(
            f"memoreal-longmemeval: {len(dataset)} questions | endpoint={v1_url} | "
            f"mode={args.mode} | granularity={args.granularity} | top_k={args.top_k} | "
            f"llm_write_calls=0",
            flush=True,
        )

        sem = asyncio.Semaphore(args.concurrency)
        ordered_results: list[dict[str, Any] | None] = [None] * len(dataset)

        async def run_one(idx: int, item: dict[str, Any]) -> None:
            qid = str(item.get("question_id", f"idx_{idx}"))
            qtype = str(item.get("question_type", "unknown"))
            try:
                res = await evaluate_item(
                    client,
                    v1_url,
                    memoreal_key,
                    item,
                    mode=args.mode,
                    granularity=args.granularity,
                    batch_size=args.batch_size,
                    top_k=args.top_k,
                    token_budget=args.token_budget,
                    retrieval_only=args.retrieval_only,
                    answer_model=args.answer_model,
                    openai_api_key=openai_api_key,
                    openai_base_url=args.openai_base_url,
                    ns_prefix=args.namespace_prefix,
                    sem=sem,
                )
                ordered_results[idx] = res
                marker = (
                    "ABS"
                    if res["is_abstention"]
                    else ("OK" if res["recalled_any"] else "MISS")
                )
                print(
                    f"  [{idx + 1}/{len(dataset)}] {marker:4} {qid} [{qtype}] "
                    f"recall={res['recall_ms_loaded']:.1f}ms",
                    flush=True,
                )
            except (httpx.HTTPError, KeyError, RuntimeError) as exc:
                print(
                    f"  ! [{idx + 1}/{len(dataset)}] {qid} ERROR: {exc}",
                    file=sys.stderr,
                    flush=True,
                )
                ordered_results[idx] = {
                    "question_id": qid,
                    "question_type": qtype,
                    "is_abstention": "_abs" in qid,
                    "namespace": "",
                    "query": "",
                    "encoded_memories": 0,
                    "ingest_ms": None,
                    "recall_ms_loaded": None,
                    "server_latency_ms": None,
                    "recalled_any": False,
                    "recalled_all": False,
                    "fact_in_context": False,
                    "ctx_tokens_est": 0,
                    "n_hits": 0,
                    "hypothesis": "",
                }

        await asyncio.gather(*(run_one(i, row) for i, row in enumerate(dataset)))
        results = [r for r in ordered_results if r is not None]

        clean_latencies: list[float] = []
        clean_counts: dict[str, int] | None = None
        if args.measure_latency:
            eligible = [r for r in results if r.get("namespace") and r.get("query")]
            attempted = 0
            for r in eligible:
                attempted += 1
                endpoint = (
                    f"{v1_url}/memories/context"
                    if args.mode == "context"
                    else f"{v1_url}/memories/recall"
                )
                payload = (
                    {
                        "namespace": r["namespace"],
                        "query": r["query"],
                        "token_budget": args.token_budget,
                    }
                    if args.mode == "context"
                    else {
                        "namespace": r["namespace"],
                        "query": r["query"],
                        "limit": min(100, args.top_k),
                    }
                )
                t0 = time.perf_counter()
                try:
                    await post_json(client, endpoint, payload, memoreal_key)
                except httpx.HTTPError:
                    continue
                clean_latencies.append((time.perf_counter() - t0) * 1000.0)
            clean_counts = {
                "eligible": len(eligible),
                "attempted": attempted,
                "measured": len(clean_latencies),
                "skipped": len(results) - len(eligible),
                "failed": attempted - len(clean_latencies),
            }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with Path(out_path).open(
        "w",
        encoding="utf-8",
    ) as fh:
        for r in results:
            fh.write(
                json.dumps(
                    {"question_id": r["question_id"], "hypothesis": r["hypothesis"]},
                    ensure_ascii=False,
                )
                + "\n"
            )

    summary = summarize_results(
        results,
        top_k=args.top_k,
        mode=args.mode,
        granularity=args.granularity,
        answer_model=args.answer_model,
        retrieval_only=args.retrieval_only,
        clean_latencies_ms=clean_latencies if args.measure_latency else None,
        clean_counts=clean_counts,
    )

    if args.metrics_out:
        mpath = Path(args.metrics_out)
        mpath.parent.mkdir(parents=True, exist_ok=True)
        with Path(mpath).open(
            "w",
            encoding="utf-8",
        ) as mfh:
            mfh.write(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")

    print("\n=== Summary ===")
    print(
        f"Questions evaluated       : {summary['n_questions']} ({summary['n_abstention']} abstention)"
    )
    print(f"LLM write calls           : {summary['llm_write_calls']} ($0.00 write token cost)")
    if summary["recall_any_native_pct"] is not None:
        print(f"Session Recall@{args.top_k} (native) : {summary['recall_any_native_pct']:.2f}%")
        print(
            f"All-Session@{args.top_k} (native)    : {summary['recall_all_sessions_native_pct']:.2f}%"
        )
        print(f"Fact-in-Context@{args.top_k}        : {summary['fact_in_context_native_pct']:.2f}%")
    if summary["latency_wall_loaded_p50_ms"] is not None:
        print(
            f"Wall-clock recall (loaded): p50={summary['latency_wall_loaded_p50_ms']:.1f}ms  "
            f"p95={summary['latency_wall_loaded_p95_ms']:.1f}ms"
        )
    if summary["latency_server_p50_ms"] is not None:
        print(
            f"Server engine latency     : p50={summary['latency_server_p50_ms']:.1f}ms  "
            f"p95={summary['latency_server_p95_ms']:.1f}ms"
        )
    if summary["latency_wall_clean_p50_ms"] is not None:
        print(
            f"Wall-clock recall (clean) : p50={summary['latency_wall_clean_p50_ms']:.1f}ms  "
            f"p95={summary['latency_wall_clean_p95_ms']:.1f}ms"
        )
    print(f"\nSaved hypotheses JSONL: {out_path}")
    if not args.retrieval_only:
        print(
            "Grade QA accuracy with xiaowu0162/LongMemEval's official evaluator:\n"
            f"  python3 src/evaluation/evaluate_qa.py gpt-4o {out_path} {ds_path}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(async_main()))
