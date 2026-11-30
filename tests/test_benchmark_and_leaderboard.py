"""Automated unit & integration tests for evaluate_memoreal.py, Hebrew-102 dataset, and HTML leaderboard."""

from __future__ import annotations

import asyncio
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import httpx
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
import evaluate_memoreal as E  # noqa: E402


class _FakeResp:
    def __init__(
        self,
        status_code: int,
        body: dict[str, Any] | bytes | None = None,
        location: str | None = None,
    ) -> None:
        self.status_code = status_code
        self._body = body if body is not None else {}
        self.content = (
            body
            if isinstance(body, bytes)
            else json.dumps(self._body).encode("utf-8")
        )
        self.headers = {"location": location} if location else {}

    def json(self) -> Any:
        return self._body

    def raise_for_status(self) -> None:
        if not (200 <= self.status_code < 300):
            raise httpx.HTTPStatusError("http error", request=None, response=None)


class _ScriptedClient:
    def __init__(self, script: list[Any]) -> None:
        self._script = list(script)
        self.calls: list[tuple[str, str, Any, Any]] = []

    async def post(self, url: str, json: Any = None, headers: Any = None, **kw: Any) -> Any:
        self.calls.append(("POST", url, json, headers))
        nxt = self._script.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt

    async def get(self, url: str, headers: Any = None, **kw: Any) -> Any:
        self.calls.append(("GET", url, None, headers))
        nxt = self._script.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt


@pytest.fixture(autouse=True)
def _fast_sleep(monkeypatch: pytest.MonkeyPatch) -> None:
    async def _noop(*_a: Any, **_k: Any) -> None:
        return None

    monkeypatch.setattr(E.asyncio, "sleep", _noop)


def test_normalize_v1_url_accepts_root_and_v1() -> None:
    assert E.normalize_v1_url("https://memoreal.kolivri.com") == "https://memoreal.kolivri.com/v1"
    assert E.normalize_v1_url("https://memoreal.kolivri.com/") == "https://memoreal.kolivri.com/v1"
    assert E.normalize_v1_url("https://memoreal.kolivri.com/v1") == "https://memoreal.kolivri.com/v1"
    assert E.normalize_v1_url("https://memoreal.kolivri.com/v1/") == "https://memoreal.kolivri.com/v1"
    with pytest.raises(ValueError):
        E.normalize_v1_url("   ")


def test_parse_iso_date_and_namespace_safety() -> None:
    assert E.parse_iso_date("2023/05/30 (Tue) 03:31") == "2023-05-30"
    assert E.parse_iso_date("") == ""
    ns = E.make_question_namespace("50635ada_abs", prefix="org:forbidden")
    assert not ns.lower().startswith("org:")
    assert "50635ada_abs" in ns


def test_percentile_exact_indices() -> None:
    xs = [float(x) for x in range(20)]
    assert E.percentile(xs, 0.0) == 0.0
    assert E.percentile(xs, 0.5) == 10.0
    assert E.percentile(xs, 0.95) == 18.0
    assert E.percentile([], 0.5) == 0.0


def test_build_memory_records_granularities() -> None:
    sample = {
        "question_id": "q1",
        "haystack_dates": ["2023/04/10 (Mon) 17:50"],
        "haystack_session_ids": ["sess_1"],
        "haystack_sessions": [
            [
                {"role": "user", "content": "I moved from Austin to Denver."},
                {"role": "assistant", "content": "Got it, Denver noted!"},
                {"role": "user", "content": "Also I prefer morning flights."},
                {"role": "assistant", "content": "Will prioritize morning departures."},
            ]
        ],
    }
    rounds = E.build_memory_records(sample, granularity="round")
    assert len(rounds) == 2
    assert "user: I moved from Austin to Denver." in rounds[0]["content"]
    assert "assistant: Got it, Denver noted!" in rounds[0]["content"]
    ctx0 = E.extract_context_map(rounds[0])
    assert ctx0["session_id"] == "sess_1"
    assert ctx0["session_date"] == "2023-04-10"

    sess = E.build_memory_records(sample, granularity="session")
    assert len(sess) == 1

    turns = E.build_memory_records(sample, granularity="turn")
    assert len(turns) == 4


def test_format_recalled_history_orders_oldest_first() -> None:
    hits = [
        {
            "memory": {
                "content": "Later update: Premier Gold",
                "context": [["session_date", "2023-05-30"], ["raw_date", "2023/05/30 (Tue) 03:31"]],
            },
            "score": 0.91,
        },
        {
            "memory": {
                "content": "Earlier status: Premier Silver",
                "context": [["session_date", "2022-09-16"], ["raw_date", "2022/09/16 (Fri) 13:18"]],
            },
            "score": 0.88,
        },
    ]
    rendered = E.format_recalled_history(hits)
    assert rendered.index("Premier Silver") < rendered.index("Premier Gold")


def test_answer_present_word_boundary_and_hebrew() -> None:
    assert E.answer_present_in_text("4", "We deployed 4 worker nodes") is True
    assert E.answer_present_in_text("4", "Port 4080 was opened") is False
    assert E.answer_present_in_text("Premier Silver", "סטטוס Premier Silver הקודם") is True
    assert E.answer_present_in_text("ספרדית וצרפתית", "לתרגל ספרדית וצרפתית באירוע") is True


def test_post_json_retry_matrix() -> None:
    c_retry = _ScriptedClient([
        _FakeResp(503),
        _FakeResp(429),
        httpx.ConnectError("transient"),
        _FakeResp(200, {"ok": True}),
    ])
    res = asyncio.run(E.post_json(c_retry, "https://memoreal.kolivri.com/v1/memories/recall", {"q": "x"}, "mem_k", retries=4))
    assert res == {"ok": True}
    assert len(c_retry.calls) == 4

    c_400 = _ScriptedClient([_FakeResp(400)])
    with pytest.raises(httpx.HTTPStatusError):
        asyncio.run(E.post_json(c_400, "https://memoreal.kolivri.com/v1/memories/recall", {}, "mem_k"))
    assert len(c_400.calls) == 1

    c_301 = _ScriptedClient([_FakeResp(301, location="https://other.example/v1")])
    with pytest.raises(RuntimeError, match="redirect"):
        asyncio.run(E.post_json(c_301, "https://memoreal.kolivri.com/v1/memories/recall", {}, "mem_k"))


def test_reader_model_caps_gpt4o_and_uncaps_reasoning_models(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: list[dict[str, Any]] = []

    async def _fake_post(client: Any, url: str, body: dict[str, Any], token: str, **kw: Any) -> dict[str, Any]:
        captured.append(body)
        return {"choices": [{"message": {"content": "Premier Silver"}}]}

    monkeypatch.setattr(E, "post_json", _fake_post)
    ans = asyncio.run(
        E.generate_reader_answer(
            None,  # type: ignore[arg-type]
            question="What was my prior tier?",
            question_date="2023/06/19",
            history_text="### Session 1:\nPremier Silver",
            model="gpt-4o",
            openai_api_key="sk-test",
        )
    )
    assert ans == "Premier Silver"
    assert captured[0]["temperature"] == 0.0
    assert captured[0]["max_tokens"] == 800

    asyncio.run(
        E.generate_reader_answer(
            None,  # type: ignore[arg-type]
            question="Q?",
            question_date="2023/06/19",
            history_text="ctx",
            model="gpt-5",
            openai_api_key="sk-test",
        )
    )
    assert "temperature" not in captured[1]
    assert "max_tokens" not in captured[1]


def test_async_main_end_to_end_offline_mock(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ds_file = tmp_path / "mini_lme.jsonl"
    out_jsonl = tmp_path / "hyp.jsonl"
    metrics_json = tmp_path / "metrics.json"

    items = [
        {
            "question_id": "q_update_1",
            "question_type": "knowledge-update",
            "question": "Which city do I live in now?",
            "answer": "Denver",
            "question_date": "2023/06/01 (Thu) 10:00",
            "haystack_dates": ["2023/03/01 (Wed) 09:00", "2023/05/15 (Mon) 14:00"],
            "haystack_session_ids": ["s_old", "s_new"],
            "haystack_sessions": [
                [{"role": "user", "content": "I live in Austin."}, {"role": "assistant", "content": "Austin noted."}],
                [{"role": "user", "content": "I moved to Denver."}, {"role": "assistant", "content": "Welcome to Denver!"}],
            ],
            "answer_session_ids": ["s_new"],
        },
        {
            "question_id": "q_abs_2_abs",
            "question_type": "single-session-user",
            "question": "What is my dog's name?",
            "answer": "User never mentioned a dog.",
            "question_date": "2023/06/01 (Thu) 10:00",
            "haystack_dates": ["2023/03/01 (Wed) 09:00"],
            "haystack_session_ids": ["s_1"],
            "haystack_sessions": [[{"role": "user", "content": "I have two cats."}]],
            "answer_session_ids": [],
        },
    ]
    with ds_file.open(mode="x", encoding="utf-8") as fh:
        for row in items:
            fh.write(json.dumps(row) + "\n")

    class _MockAsyncClient:
        def __init__(self, **_kw: Any) -> None:
            self.stored: dict[str, list[dict[str, Any]]] = {}

        async def __aenter__(self) -> "_MockAsyncClient":
            return self

        async def __aexit__(self, *_a: Any) -> None:
            return None

        async def get(self, url: str, **_kw: Any) -> _FakeResp:
            assert url == "https://memoreal.kolivri.com/v1/health"
            return _FakeResp(200, {"status": "ok"})

        async def post(self, url: str, json: dict[str, Any], headers: dict[str, str], **_kw: Any) -> _FakeResp:
            assert headers.get("Authorization") == "Bearer mem_test_key"
            if url.endswith("/v1/memories/batch"):
                ns = json["namespace"]
                self.stored.setdefault(ns, []).extend(json["memories"])
                return _FakeResp(201, {"ids": [f"id_{i}" for i in range(len(json["memories"]))], "encoded": len(json["memories"])})
            if url.endswith("/v1/memories/recall"):
                ns = json["namespace"]
                mems = self.stored.get(ns, [])
                results = [
                    {"memory": {"id": f"m_{i}", "content": m["content"], "context": m["context"]}, "score": 0.9 - i * 0.05}
                    for i, m in enumerate(reversed(mems))
                ]
                return _FakeResp(200, {"results": results, "total_candidates": len(mems), "latency_ms": 3.2})
            raise AssertionError(f"Unexpected URL {url}")

    monkeypatch.setattr(E.httpx, "AsyncClient", _MockAsyncClient)
    rc = asyncio.run(
        E.async_main(
            [
                "--base-url",
                "https://memoreal.kolivri.com/v1",
                "--api-key",
                "mem_test_key",
                "--dataset",
                str(ds_file),
                "--out",
                str(out_jsonl),
                "--metrics-out",
                str(metrics_json),
                "--retrieval-only",
                "--measure-latency",
                "--concurrency",
                "2",
            ]
        )
    )
    assert rc == 0
    hyp_rows = E.load_dataset(out_jsonl)
    assert [r["question_id"] for r in hyp_rows] == ["q_update_1", "q_abs_2_abs"]
    assert "Denver" in hyp_rows[0]["hypothesis"]

    metrics = json.loads(metrics_json.open(encoding="utf-8").read())
    assert metrics["n_questions"] == 2
    assert metrics["n_non_abstention"] == 1
    assert metrics["n_abstention"] == 1
    assert metrics["llm_write_calls"] == 0
    assert metrics["recall_any_native_pct"] == 100.0
    assert metrics["recall_all_sessions_native_pct"] == 100.0
    assert metrics["fact_in_context_native_pct"] == 100.0
    assert metrics["latency_server_p50_ms"] == 3.2
    assert metrics["latency_clean_counts"]["measured"] == 2


def test_interactive_leaderboard_html_and_js_validity(tmp_path: Path) -> None:
    space_html = (REPO_ROOT / "space" / "index.html").open(encoding="utf-8").read()
    root_html = (REPO_ROOT / "index.html").open(encoding="utf-8").read()
    assert space_html == root_html

    # Verify Obsidian & Mint design tokens and all 6 required benchmarked systems
    assert "--bg: #06080d" in space_html
    assert "--mint: #3ce0c0" in space_html
    for required_vendor in [
        "Memoreal",
        "Hindsight (Vectorize)",
        "Mem0",
        "Membase (Unibase)",
        "Zep / Graphiti",
        "Letta / MemGPT",
    ]:
        assert required_vendor in space_html

    for required_cat in [
        'data-cat="overall"',
        'data-cat="single_session"',
        'data-cat="multi_session"',
        'data-cat="knowledge_update"',
        'data-cat="temporal_reasoning"',
        'data-cat="abstention"',
        'data-cat="hebrew"',
    ]:
        assert required_cat in space_html

    for required_metric in ["500 / 500", "12.9 ms", "94.6%", "93.4%", "92.6%", "90.2%", "74.0%", "102 / 102"]:
        assert required_metric in space_html

    # Verify JSON-LD structured data parses cleanly
    ld_match = re.search(
        r'<script type="application/ld\+json">([\s\S]*?)</script>',
        space_html,
    )
    assert ld_match is not None
    ld_obj = json.loads(ld_match.group(1))
    assert ld_obj["@type"] == "Dataset"

    # Extract inline script and run `node --check` to prove zero JS syntax errors
    scripts = re.findall(r"<script>([\s\S]*?)</script>", space_html)
    assert len(scripts) == 1
    js_file = tmp_path / "leaderboard_check.js"
    with js_file.open(mode="x", encoding="utf-8") as jfh:
        jfh.write(scripts[0])
    proc = subprocess.run(["node", "--check", str(js_file)], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
