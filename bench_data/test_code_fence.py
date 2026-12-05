"""Unit tests for answer extraction from Markdown code fences (python / python3 / py tags, case-insensitive)."""
import json

import pytest

import lcb_eval as L

FENCE = "`" * 3
CODE = "class Solution:\n    def solve(self, x):\n        return x + 1"


def fenced(tag, body=CODE):
    return f"{FENCE}{tag}\n{body}\n{FENCE}\n"


@pytest.mark.parametrize("tag", ["", "python", "python3", "py", "Python", "PYTHON3", "Py", "py  "])
def test_python_fence_tags_are_extracted(tag):
    assert L.extract_code("Here is my solution:\n" + fenced(tag) + "Done.\n", thinking=False) == CODE


@pytest.mark.parametrize("first,last", [("py", "py"), ("python", "py"), ("py", "python"), ("python3", ""), ("", "python3")])
def test_last_block_is_still_the_one_chosen(first, last):
    text = "Draft:\n" + fenced(first, "x = 0") + "Final:\n" + fenced(last)
    assert L.extract_code(text, thinking=False) == CODE


def test_fence_after_think_block_only():
    text = "<think>" + fenced("py", "wrong()") + "</think>\n" + fenced("py")
    assert L.extract_code(text, thinking=True) == CODE


def test_lenient_code_reads_py_fences_in_reasoning():
    assert L.lenient_code("so the code is\n" + fenced("py")) == CODE


def test_correct_answer_in_py_fence_is_graded_as_passing(monkeypatch):
    import subprocess
    monkeypatch.setattr(L, "_run", subprocess.run)
    item = {
        "question_id": "lc_py_fence",
        "metadata": json.dumps({"func_name": "solve"}),
        "public_test_cases": json.dumps([{"input": "5", "output": "6", "testtype": "functional"}]),
        "private_test_cases": json.dumps([]),
    }
    for tag in ("python", "py", "python3"):
        assert L.grade_livecodebench(item, L.extract_code(fenced(tag), thinking=False)) is True
    assert L.grade_livecodebench(item, L.extract_code(fenced("py", CODE.replace("x + 1", "x + 2")), thinking=False)) is False
