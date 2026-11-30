"""Dataset integrity & privacy checks for longmemeval_hebrew_102.jsonl and longmemeval_hebrew_pure_57.jsonl."""

from __future__ import annotations

import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
import evaluate_memoreal as E  # noqa: E402


def test_hebrew_102_and_pure_57_integrity() -> None:
    he102_path = REPO_ROOT / "datasets" / "longmemeval_hebrew_102.jsonl"
    he57_path = REPO_ROOT / "datasets" / "longmemeval_hebrew_pure_57.jsonl"
    assert he102_path.exists()
    assert he57_path.exists()

    rows_102 = E.load_dataset(he102_path)
    rows_57 = E.load_dataset(he57_path)
    assert len(rows_102) == 102
    assert len(rows_57) == 57

    expected_keys = {
        "question_id",
        "question_type",
        "question",
        "answer",
        "question_date",
        "haystack_dates",
        "haystack_session_ids",
        "haystack_sessions",
        "answer_session_ids",
    }
    hebrew_char_re = re.compile(r"[\u0590-\u05FF]")

    he_in_102 = 0
    for row in rows_102:
        assert set(row.keys()) == expected_keys
        assert isinstance(row["haystack_sessions"], list) and len(row["haystack_sessions"]) >= 1
        if hebrew_char_re.search(row["question"]):
            he_in_102 += 1
    assert he_in_102 == 57

    for row in rows_57:
        assert set(row.keys()) == expected_keys
        assert hebrew_char_re.search(row["question"])
        assert any(
            hebrew_char_re.search(turn["content"])
            for sess in row["haystack_sessions"]
            for turn in sess
        )

    local_path_re = re.compile(r"/(?:Users|home)/[A-Za-z0-9._-]+/")
    for p in (he102_path, he57_path):
        raw = p.open(encoding="utf-8").read()
        assert not local_path_re.search(raw)
