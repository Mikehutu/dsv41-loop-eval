"""Unit tests for AtCoder constructive special judges (arc195_c, arc190_a), float/case rules, and bool guard."""
import json
import lcb_eval as L


def test_arc195_c_constructive_judge():
    inp = "2\n2 0\n0 2\n"
    exp = "Yes\nR 1 1\nR 1 2\nNo\n"
    # Different valid closed 2-rook loop far out on the 10^9 x 10^9 board MUST PASS:
    alt_valid = "Yes\nR 500000000 500000000\nR 500000001 500000000\nNo\n"
    assert L._case_matches("arc195_c", inp, alt_valid, exp) is True
    # Non-adjacent rooks MUST FAIL:
    assert L._case_matches("arc195_c", inp, "Yes\nR 1 1\nR 1 3\nNo\n", exp) is False
    # Duplicate square MUST FAIL:
    assert L._case_matches("arc195_c", "1\n4 0\n", "Yes\nR 1 1\nR 1 2\nR 1 1\nR 1 0\n", "Yes\nR 1 1\nR 1 2\nR 2 2\nR 2 1\n") is False
    # Out-of-bounds (> 10^9) MUST FAIL:
    assert L._case_matches("arc195_c", inp, "Yes\nR 1000000000 1\nR 1000000001 1\nNo\n", exp) is False
    # Trailing extra tokens MUST FAIL:
    assert L._case_matches("arc195_c", inp, alt_valid + "extra\n", exp) is False


def test_arc190_a_constructive_judge():
    # N=4, M=3 intervals: [1,2], [3,4], [2,3]; optimal K=2 using op 1 on [1,2] and [3,4], OR op 2 on [2,3] + op 1 on [2,3]
    inp = "4 3\n1 2\n3 4\n2 3\n"
    exp = "2\n1 1 0\n"
    # Alternative valid optimal witness (op 2 on [2,3] covers {1,4}, op 1 on [2,3] covers {2,3}):
    assert L._case_matches("arc190_a", inp, "2\n0 0 0\n", exp) is False
    assert L._case_matches("arc190_a", inp, "2\n0 1 2\n", exp) is False  # misses index 2
    assert L._case_matches("arc190_a", inp, "2\n1 0 2\n", exp) is False  # misses index 3
    inp2 = "4 2\n2 3\n2 3\n"
    exp2 = "2\n1 2\n"
    assert L._case_matches("arc190_a", inp2, "2\n2 1\n", exp2) is True   # swapped op order covers [1..4] with K=2
    assert L._case_matches("arc190_a", inp2, "3\n2 1\n", exp2) is False  # suboptimal K


def test_abc392_d_and_arc192_a_and_bool_guard(monkeypatch):
    import subprocess
    monkeypatch.setattr(L, "_run", subprocess.run)
    assert L._case_matches("abc392_d", "", "0.500000004\n", "0.500000000\n") is True
    assert L._case_matches("abc392_d", "", "0.500000500\n", "0.500000000\n") is False
    assert L._case_matches("arc192_a", "", "YES\nno\n", "Yes\nNo\n") is True

    # Bidirectional bool guard: returning True when expected is integer 1 MUST FAIL
    item = {
        "question_id": "lc_bool_guard",
        "metadata": json.dumps({"func_name": "solve"}),
        "public_test_cases": json.dumps([{"input": "5", "output": "1", "testtype": "functional"}]),
        "private_test_cases": json.dumps([]),
    }
    assert L.grade_livecodebench(item, "class Solution:\n    def solve(self, x):\n        return True\n") is False
    assert L.grade_livecodebench(item, "class Solution:\n    def solve(self, x):\n        return 1\n") is True
