#!/usr/bin/env python3
"""LiveCodeBench v6 against a local sushi (OpenAI chat API): generation pass@1, comparable with the looped-Qwen runs.

The prompt, code extraction, test decoding and grading are the looped-Qwen grader's
(~/experiments/loopedqwen/scripts/eval_public_coding.py: build_lcb_prompt, extract_code, decode_lcb_tests,
grade_livecodebench), copied unchanged except that every candidate program runs under macOS sandbox-exec (no network,
writes only to the temp dir) — the code under test is model output.

DeepSeek settings (docs/LOOP_SFT_PILOT_2026-11-27.md): reasoning_effort high, max_tokens 32768, temperature 1.0,
top_p 1.0, a fixed seed, ONE request at a time (sushi gains nothing from concurrency). Cap hits (finish_reason "length")
are recorded per arm. Resumable: problems already in results.jsonl are skipped.

  python tools/bench/lcb_eval.py --server http://127.0.0.1:11434 --problems test6.jsonl --ids lcb60.txt \
      --arm base --out runs/bench/lcb60-base
  python tools/bench/lcb_eval.py --select 60 --problems test6.jsonl --select-out lcb60.txt   # the fixed subset
"""
from __future__ import annotations

import argparse
import base64
import json
import pickle
import random
import re
import subprocess
import sys
import tempfile
import time
import urllib.request
import zlib
from collections import defaultdict
from pathlib import Path
from typing import Optional

REASONING_TAIL = 3000  # chars of reasoning kept per result
CODE_BLOCK_RE = re.compile(r"```(?i:python3?|py)?\s*\n(.*?)```", re.DOTALL)  # fence tags: none, python, python3, py
LCB_IMPORTS = (
    "from typing import *\n"
    "import math, sys, os, re, json, bisect, heapq, collections, itertools, functools\n"
    "from collections import defaultdict, deque, Counter, OrderedDict\n"
    "from functools import lru_cache, cache, cmp_to_key\n"
    "from itertools import accumulate, combinations, permutations, product, groupby\n"
    "sys.setrecursionlimit(200000)\n"
)
SANDBOX = ("(version 1)(allow default)(deny network*)(deny file-write*)"
           "(allow file-write* (subpath \"/private/tmp\") (subpath \"/private/var/folders\") (literal \"/dev/null\"))")


def _run(argv, **kw):
    if sys.platform == "darwin":
        argv = ["/usr/bin/sandbox-exec", "-p", SANDBOX, *argv]
    return subprocess.run(argv, **kw)


# ---- looped-Qwen grader (unchanged logic) --------------------------------------------------------------------------
def extract_code(text: str, thinking: bool) -> Optional[str]:
    if "</think>" in text:
        _, _, body = text.rpartition("</think>")
    elif thinking or "<think>" in text:
        return None
    else:
        body = text
    blocks = CODE_BLOCK_RE.findall(body)
    if blocks:
        return blocks[-1].strip()
    stripped = body.strip()
    return stripped if ("def " in stripped or "class Solution" in stripped or "import " in stripped
                        or "input(" in stripped) else None


def decode_lcb_tests(item: dict) -> list[dict]:
    tests = list(json.loads(item["public_test_cases"]))
    priv_raw = item["private_test_cases"]
    try:
        priv = json.loads(priv_raw)
    except Exception:
        priv = json.loads(pickle.loads(zlib.decompress(base64.b64decode(priv_raw.encode("utf-8")))))
    tests.extend(priv)
    return tests


_FLOAT_TOKEN_RE = re.compile(r"^[+-]?(?:\d+\.\d*|\.\d+|\d+[eE][+-]?\d+|\d+\.\d*[eE][+-]?\d+)$")


def _norm_stdout(s: str) -> list[str]:
    return [line.strip() for line in s.strip().splitlines() if line.strip()]


def _stdout_matches(got_s: str, exp_s: str, tol: float = 1e-6) -> bool:
    """Match normalized stdout lines, allowing standard LiveCodeBench float tolerance (1e-6 rel/abs)
    ONLY on tokens where the reference output is formatted as a floating-point number (so large integers
    like 10**18 + 1 never collide with 10**18 under IEEE-754 float64 rounding)."""
    got_lines = _norm_stdout(got_s)
    exp_lines = _norm_stdout(exp_s)
    if got_lines == exp_lines:
        return True
    if len(got_lines) != len(exp_lines):
        return False
    import math
    for gl, el in zip(got_lines, exp_lines):
        if gl == el:
            continue
        gtoks = gl.split()
        etoks = el.split()
        if len(gtoks) != len(etoks):
            return False
        for gt, et in zip(gtoks, etoks):
            if gt == et:
                continue
            if not _FLOAT_TOKEN_RE.match(et):
                return False
            try:
                gv, ev = float(gt), float(et)
            except ValueError:
                return False
            if not (math.isfinite(gv) and math.isfinite(ev) and math.isclose(gv, ev, rel_tol=tol, abs_tol=tol)):
                return False
    return True


def _judge_arc195_c(inp_s: str, got_s: str, exp_s: str) -> bool:
    """Exact AtCoder ARC195-C constructive judge: any valid closed loop of R rooks and B bishops on 10^9 x 10^9."""
    it_in = iter(inp_s.split())
    it_exp = iter(exp_s.split())
    it_got = iter(got_s.split())
    try:
        t_cnt = int(next(it_in))
        for _ in range(t_cnt):
            r_cnt, b_cnt = int(next(it_in)), int(next(it_in))
            eb = next(it_exp)
            if eb.lower() == "no":
                if next(it_got) != "No":
                    return False
                continue
            k = r_cnt + b_cnt
            for _ in range(3 * k):
                next(it_exp)
            if next(it_got) != "Yes":
                return False
            pieces = []
            seen = set()
            rc, bc = 0, 0
            for _ in range(k):
                p = next(it_got)
                rr, cc = int(next(it_got)), int(next(it_got))
                if p == "R":
                    rc += 1
                elif p == "B":
                    bc += 1
                else:
                    return False
                if not (1 <= rr <= 10**9 and 1 <= cc <= 10**9) or (rr, cc) in seen:
                    return False
                seen.add((rr, cc))
                pieces.append((p, rr, cc))
            if rc != r_cnt or bc != b_cnt:
                return False
            for i in range(k):
                p, r1, c1 = pieces[i]
                _, r2, c2 = pieces[(i + 1) % k]
                dr, dc = abs(r2 - r1), abs(c2 - c1)
                if p == "R" and not ((dr == 1 and dc == 0) or (dr == 0 and dc == 1)):
                    return False
                if p == "B" and not (dr == 1 and dc == 1):
                    return False
    except (StopIteration, ValueError):
        return False
    try:
        next(it_got)
        return False
    except StopIteration:
        return True


def _judge_arc190_a(inp_s: str, got_s: str, exp_s: str) -> bool:
    """Exact AtCoder ARC190-A constructive judge: minimum cost K matching reference + full [1..N] coverage."""
    in_toks, exp_toks, got_toks = inp_s.split(), exp_s.split(), got_s.split()
    if not exp_toks or not got_toks:
        return False
    try:
        k_exp = int(exp_toks[0])
        if k_exp == -1:
            return got_toks == ["-1"]
        n, m = int(in_toks[0]), int(in_toks[1])
        if len(got_toks) != m + 1 or int(got_toks[0]) != k_exp:
            return False
        ops = [int(x) for x in got_toks[1:]]
    except ValueError:
        return False
    if any(op not in (0, 1, 2) for op in ops) or sum(1 for op in ops if op in (1, 2)) != k_exp:
        return False
    diff = [0] * (n + 2)
    for i, op in enumerate(ops):
        l, r = int(in_toks[2 + 2 * i]), int(in_toks[3 + 2 * i])
        if op == 1:
            diff[l] += 1
            diff[r + 1] -= 1
        elif op == 2:
            if l > 1:
                diff[1] += 1
                diff[l] -= 1
            if r < n:
                diff[r + 1] += 1
                diff[n + 1] -= 1
    cur = 0
    for j in range(1, n + 1):
        cur += diff[j]
        if cur <= 0:
            return False
    return True


def _case_matches(qid: str, inp_s: str, got_s: str, exp_s: str) -> bool:
    if qid == "arc195_c":
        return _judge_arc195_c(inp_s, got_s, exp_s)
    if qid == "arc190_a":
        return _judge_arc190_a(inp_s, got_s, exp_s)
    if qid == "abc392_d":
        return _stdout_matches(got_s, exp_s, tol=1e-8)
    if qid == "arc192_a":
        return [x.lower() for x in _norm_stdout(got_s)] == [x.lower() for x in _norm_stdout(exp_s)]
    return _stdout_matches(got_s, exp_s)


def lenient_code(reasoning: str) -> Optional[str]:
    """The last COMPLETE code block written inside the reasoning, for a run that ended in its thinking without an
    answer (an EOS inside the thinking: empty content). Placeholder blocks (just "...", or under 3 real lines) are
    skipped. Used only for the secondary `passed_lenient` score; `passed` stays strict (content only)."""
    for block in reversed(CODE_BLOCK_RE.findall(reasoning or "")):
        lines = [ln for ln in block.strip().splitlines() if ln.strip() and ln.strip() not in ("...", "…", "pass")]
        if len(lines) >= 3:
            return block.strip()
    return None


def lenient_pass(item: dict, content: str, reasoning: str, strict_passed: bool, grade=None):
    """(passed_lenient, source): the strict verdict when the content holds code; else the reasoning's last complete
    block, graded; else (False, None)."""
    grade = grade or grade_livecodebench
    if extract_code(content, thinking=False) is not None:
        return bool(strict_passed), "content"
    code = lenient_code(reasoning)
    if code is None:
        return False, None
    return bool(grade(item, code)), "reasoning"


def grade_livecodebench(item: dict, code: Optional[str], timeout_s: float = 12.0) -> bool:
    if not code:
        return False
    tests = decode_lcb_tests(item)
    if not tests:
        return False
    if tests[0].get("testtype", "stdin") == "functional":
        meta = json.loads(item["metadata"]) if isinstance(item["metadata"], str) else (item["metadata"] or {})
        fn_name = meta.get("func_name")
        if not fn_name:
            return False
        runner = (LCB_IMPORTS + code + "\n\n" + "import json as _json, math as _math, sys as _sys\n"
                  + "def _eq(g, e):\n"
                  + "    if isinstance(g, tuple): g = list(g)\n"
                  + "    if isinstance(e, float) and isinstance(g, (int, float)) and not isinstance(g, bool):\n"
                  + "        return _math.isfinite(g) and _math.isclose(float(g), e, rel_tol=1e-5, abs_tol=1e-5)\n"
                  + "    if isinstance(e, list) and isinstance(g, list) and len(e) == len(g):\n"
                  + "        return all(_eq(x, y) for x, y in zip(g, e))\n"
                  + "    if isinstance(e, bool) or isinstance(g, bool):\n"
                  + "        return type(g) is type(e) and g == e\n"
                  + "    return g == e\n"
                  + "_cases = _json.loads(_sys.stdin.read())\n"
                  + "_sol = Solution() if 'Solution' in globals() else None\n"
                  + f"_fn = getattr(_sol, {fn_name!r}, globals().get({fn_name!r}))\n"
                  + "assert _fn is not None\n" + "for _tc in _cases:\n"
                  + "    _args = [_json.loads(_l) for _l in _tc['input'].splitlines() if _l.strip()]\n"
                  + "    _exp = _json.loads(_tc['output'])\n" + "    _got = _fn(*_args)\n"
                  + "    assert _eq(_got, _exp), f'{_got!r} != {_exp!r}'\n")
        try:
            proc = _run([sys.executable, "-c", runner], input=json.dumps(tests), capture_output=True, text=True,
                        timeout=timeout_s)
            return proc.returncode == 0
        except Exception:
            return False
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write(LCB_IMPORTS + code + "\n")
        script_path = tf.name
    try:
        per_case_to = min(3.0, timeout_s)
        # On macOS, sandbox-exec adds ~0.45s spawn overhead per stdin subprocess; add only the spawn overhead
        # so multi-case stdin problems don't false-TLE while slow O(N^2) solutions still match Linux budgets.
        total_budget = (timeout_s + len(tests) * 0.6) if sys.platform == "darwin" else timeout_s
        deadline = time.perf_counter() + total_budget
        for tc in tests:
            rem = deadline - time.perf_counter()
            if rem <= 0.1:
                return False
            proc = _run([sys.executable, script_path], input=tc["input"], capture_output=True, text=True,
                        timeout=min(per_case_to, rem))
            if proc.returncode != 0 or not _case_matches(str(item.get("question_id") or ""), tc["input"], proc.stdout, tc["output"]):
                return False
        return True
    except Exception:
        return False
    finally:
        Path(script_path).unlink(missing_ok=True)


def build_lcb_prompt(item: dict) -> str:
    starter = (item.get("starter_code") or "").strip()
    if starter:
        return ("Solve the following programming problem in Python 3. "
                "Implement the required method inside `class Solution` and return only a single ```python code block.\n\n"
                f"### Problem\n{item['question_content']}\n\n" f"### Starter Code\n```python\n{starter}\n```")
    return ("Solve the following competitive programming problem in Python 3, reading from standard input "
            "and writing to standard output. Return only a single ```python code block.\n\n"
            f"### Problem\n{item['question_content']}")


# ---- subset, client, driver -------------------------------------------------------------------------------------------
def select_subset(items, n, seed, difficulties=("medium", "hard")):
    """n problems stratified by platform x difficulty (proportional, largest remainder), seeded; never by outcome."""
    pool = [it for it in items if it["difficulty"] in difficulties]
    strata = defaultdict(list)
    for it in sorted(pool, key=lambda x: x["question_id"]):
        strata[(it["platform"], it["difficulty"])].append(it)
    quota = {k: n * len(v) / len(pool) for k, v in strata.items()}
    take = {k: int(q) for k, q in quota.items()}
    for k in sorted(quota, key=lambda k: quota[k] - take[k], reverse=True)[:n - sum(take.values())]:
        take[k] += 1
    rng = random.Random(seed)
    out = []
    for k in sorted(strata):
        out += rng.sample(strata[k], take[k])
    return sorted(it["question_id"] for it in out)


def _auth_headers(a):
    """Authorization from a key FILE (never a literal on the command line or in logs); nothing else identifies us."""
    h = {"Content-Type": "application/json"}
    if getattr(a, "api_key_file", None):
        h["Authorization"] = "Bearer " + Path(a.api_key_file).expanduser().read_text().strip()
    return h


def _apply_effort(payload: dict, effort: Optional[str]) -> None:
    """Attach reasoning_effort for both sushi (top-level string) and vLLM/DeepSeek-V4.1 (chat_template_kwargs).

    vLLM's DeepSeek-V4.1 chat template ignores top-level `reasoning_effort` and reads
    `chat_template_kwargs.reasoning_effort` (accepting numeric 25/50/75/100 or low/medium/high).
    """
    if not effort:
        return
    raw = str(effort).strip().lower()
    if not raw:
        return
    if raw in ("off", "none", "0", "false"):
        payload["reasoning_effort"] = "none"
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    elif raw.isdigit():
        val = int(raw)
        payload["reasoning_effort"] = str(val)
        payload["chat_template_kwargs"] = {"enable_thinking": True, "reasoning_effort": val}
    else:
        payload["reasoning_effort"] = raw
        payload["chat_template_kwargs"] = {"enable_thinking": True, "reasoning_effort": raw}


def chat(server, model, prompt, a):
    payload = {"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": a.max_tokens,
               "temperature": a.temperature, "top_p": a.top_p, "seed": a.seed, "stream": False}
    _apply_effort(payload, a.effort)
    req = urllib.request.Request(server.rstrip("/") + "/chat/completions" if a.api_base else
                                 server.rstrip("/") + "/v1/chat/completions", data=json.dumps(payload).encode(),
                                 headers=_auth_headers(a))
    with urllib.request.urlopen(req, timeout=a.request_timeout) as r:
        return json.loads(r.read())


def model_id(server, api_base=False, headers=None):
    url = server.rstrip("/") + ("/models" if api_base else "/v1/models")
    req = urllib.request.Request(url, headers=headers or {})
    with urllib.request.urlopen(req, timeout=30) as r:
        data = json.loads(r.read())["data"]
    return data[0]["id"]


def summarize(results):
    s = {"n": len(results), "pass": sum(r["passed"] for r in results), "cap_hits": sum(r["cap_hit"] for r in results),
         "mean_completion_tokens": (sum(r["completion_tokens"] or 0 for r in results) / max(1, len(results))),
         "wall_h": sum(r["wall_s"] for r in results) / 3600, "by": {}}
    s["pass_at_1"] = s["pass"] / max(1, s["n"])
    s["empty_answers"] = sum(1 for r in results if not (r.get("content") or "").strip())
    if any("passed_lenient" in r for r in results):
        s["pass_lenient"] = sum(bool(r.get("passed_lenient", r["passed"])) for r in results)
    for key in ("difficulty", "platform"):
        g = defaultdict(list)
        for r in results:
            g[r[key]].append(r["passed"])
        s["by"][key] = {k: {"n": len(v), "pass_at_1": sum(v) / len(v)} for k, v in sorted(g.items())}
    return s


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--problems", required=True, help="LiveCodeBench jsonl (e.g. loopedqwen data/public_benchmarks/test6.jsonl)")
    ap.add_argument("--select", type=int, default=0, help="write a stratified subset of this size and exit")
    ap.add_argument("--select-out", default=None)
    ap.add_argument("--select-seed", type=int, default=20261127)
    ap.add_argument("--ids", default=None, help="file of question_ids to run (default: all)")
    ap.add_argument("--server", default="http://127.0.0.1:11434")
    ap.add_argument("--model", default=None)
    ap.add_argument("--arm", required=False, default="arm", help="label stored with every result (base, ctl, loop_T2, ...)")
    ap.add_argument("--effort", default="high")
    ap.add_argument("--max-tokens", type=int, default=32768)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--request-timeout", type=float, default=7200)
    ap.add_argument("--out", default=None)
    ap.add_argument("--api-base", action="store_true",
                    help="--server is an OpenAI-compatible API base that already ends in /v1 (e.g. a hosted provider)")
    ap.add_argument("--api-key-file", default=None, help="file holding a bearer token (hosted APIs)")
    ap.add_argument("--retries", type=int, default=4, help="per request, with backoff; a request that still fails is "
                    "written to errors.jsonl (not scored) and retried by the next resume")
    ap.add_argument("--regrade", action="store_true", help="re-grade results.jsonl from the stored answers, one at a "
                    "time, then rewrite the summary (no requests)")
    ap.add_argument("--concurrency", type=int, default=1,
                    help="parallel requests (hosted APIs; a local sushi serves one request at a time)")
    a = ap.parse_args(argv)
    items = [json.loads(x) for x in Path(a.problems).read_text().splitlines() if x.strip()]
    if a.select:
        ids = select_subset(items, a.select, a.select_seed)
        Path(a.select_out).write_text("".join(i + "\n" for i in ids))
        print(f"{len(ids)} ids -> {a.select_out}")
        return
    if a.ids:  # run in the ids file's order (a subset listed first is finished first), each id once
        order = list(dict.fromkeys(Path(a.ids).read_text().split()))
        by_id = {it["question_id"]: it for it in items}
        items = [by_id[q] for q in order if q in by_id]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res_f = out / "results.jsonl"
    if a.regrade:  # sequential re-grade of the stored answers -> results.regraded.jsonl + summary.regraded.json
        by_id = {it["question_id"]: it for it in items}
        old = [json.loads(x) for x in res_f.read_text().splitlines() if x.strip()]
        new = []
        for r in old:
            if r["question_id"] in by_id and not r.get("error"):
                r = dict(r, passed_before_regrade=r["passed"],
                         passed=bool(grade_livecodebench(by_id[r["question_id"]], extract_code(r["content"], thinking=False))))
                if "reasoning" in r:
                    r["passed_lenient"], r["lenient_source"] = lenient_pass(by_id[r["question_id"]], r["content"],
                                                                            r["reasoning"], r["passed"])
                new.append(r)
        (out / "results.regraded.jsonl").write_text("".join(json.dumps(r) + "\n" for r in new))
        changed = [r["question_id"] for r in new if r["passed"] != r["passed_before_regrade"]]
        summ = dict(summarize(new), regrade_changed=changed)
        (out / "summary.regraded.json").write_text(json.dumps(summ, indent=1) + "\n")
        print(json.dumps(summ))
        return
    # a row that recorded a request error is not a result: the resume requests it again
    done = ({json.loads(x)["question_id"] for x in res_f.read_text().splitlines() if x.strip() and not json.loads(x).get("error")}
            if res_f.exists() else set())
    pending = [it for it in items if it["question_id"] not in done]
    if pending:
        model = a.model or model_id(a.server, api_base=a.api_base, headers=_auth_headers(a))
        (out / f"config.{time.strftime('%Y%m%d-%H%M%S')}.json").write_text(
            json.dumps({**vars(a), "model": model, "n_items": len(items), "n_pending": len(pending)}, indent=1) + "\n")
    import threading
    from concurrent.futures import ThreadPoolExecutor
    lock, grade_lock = threading.Lock(), threading.Lock()

    def one(k_it):
        k, it = k_it
        t0 = time.perf_counter()
        resp, err = None, None
        for attempt in range(max(1, a.retries + 1)):
            try:
                resp, err = chat(a.server, model, build_lcb_prompt(it), a), None
                break
            except Exception as e:  # noqa: BLE001 - retried with backoff; never scored as a wrong answer
                err = repr(e)
                time.sleep(min(120, 10 * 2 ** attempt))
        wall = time.perf_counter() - t0
        if err is not None:  # not a result: logged and left for the next resume
            with lock:
                with (out / "errors.jsonl").open("a") as f:
                    f.write(json.dumps({"question_id": it["question_id"], "arm": a.arm, "error": err,
                                        "t": time.strftime("%F %T")}) + "\n")
                print(json.dumps({"question_id": it["question_id"], "error": err[:200]}), flush=True)
            return
        choice = (resp or {}).get("choices", [{}])[0]
        msg = choice.get("message") or {}
        content = msg.get("content") or ""
        code = extract_code(content, thinking=False)
        reasoning = msg.get("reasoning_content") or ""
        with grade_lock:  # one grader at a time: the per-problem wall-clock budget must not depend on --concurrency
            passed = grade_livecodebench(it, code)
            passed_lenient, lenient_src = lenient_pass(it, content, reasoning, passed)
        usage = (resp or {}).get("usage") or {}
        rec = {"question_id": it["question_id"], "arm": a.arm, "effort": a.effort, "difficulty": it["difficulty"],
               "platform": it["platform"], "passed": bool(passed), "cap_hit": choice.get("finish_reason") == "length",
               "finish_reason": choice.get("finish_reason"), "completion_tokens": usage.get("completion_tokens"),
               "wall_s": round(wall, 1), "error": err, "content": content,
               "reasoning_chars": len(reasoning),
               # the reasoning's end: shows why a run stopped without an answer (an EOS inside the thinking) or looped
               "reasoning_tail": reasoning[-REASONING_TAIL:],
               # 2026-11-28: the FULL reasoning, and a secondary lenient score (the reasoning's last complete code block
               # when the answer is empty), separating "can't solve" from "can't emit"; `passed` stays strict
               "reasoning": reasoning, "passed_lenient": passed_lenient, "lenient_source": lenient_src,
               "empty_answer": not content.strip()}
        with lock:
            with res_f.open("a") as f:
                f.write(json.dumps(rec) + "\n")
            print(json.dumps({k2: rec[k2] for k2 in ("question_id", "passed", "cap_hit", "completion_tokens", "wall_s")}),
                  f"[{k + 1}/{len(items)}]", flush=True)

    todo = [(k, it) for k, it in enumerate(items) if it["question_id"] not in done]
    with ThreadPoolExecutor(max_workers=max(1, a.concurrency)) as ex:
        list(ex.map(one, todo))
    want = {it["question_id"] for it in items}  # the summary covers exactly the --ids set
    results = [json.loads(x) for x in res_f.read_text().splitlines()]
    results = [r for r in results if r["question_id"] in want and not r.get("error")]
    (out / "summary.json").write_text(json.dumps(summarize(results), indent=1) + "\n")
    print(json.dumps(summarize(results)))
    missing = sorted(want - {r["question_id"] for r in results})
    if missing:  # a run with unanswered problems must not look finished (a queue marks it failed; resume retries)
        print(json.dumps({"missing": missing}), file=sys.stderr)
        sys.exit(3)


if __name__ == "__main__":
    main()
