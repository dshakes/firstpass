#!/usr/bin/env python3
"""Grade saved answers on the MBPP asserts the model was not shown.

Usage: grade_hidden.py tasks.jsonl out.jsonl SHOWN graded.jsonl [FP_BASE trace.jsonl]
Runs test_list[SHOWN:] + challenge_test_list against each answer, in the same no-network container
as gate_mbpp.py. With FP_BASE and the output of `firstpass trace --limit N`, also posts each outcome
to /v1/feedback as gate `hidden-tests`, so the proxy's own scorecard reports wrong answers served.
"""

import json
import re
import subprocess
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor

tasks = {r["task_id"]: r for r in map(json.loads, open(sys.argv[1]))}
rows = [json.loads(line) for line in open(sys.argv[2])]
shown = int(sys.argv[3])
base = sys.argv[5] if len(sys.argv) > 5 else None
trace = {}
if base:
    for line in open(sys.argv[6]):
        t = json.loads(line)
        trace[t["session_id"]] = t["trace_id"]


def grade(row):
    t = tasks[row["task_id"]]
    held = t["test_list"][shown:] + t.get("challenge_test_list", [])
    cand = row.get("text", "")
    blocks = re.findall(r"```(?:python|py)?\n(.*?)```", cand, re.S) or re.findall(
        r"```(?:python|py)?\n(.*)", cand, re.S
    )
    code = max(blocks, key=len) if blocks else cand
    src = "\n".join([code, "", t["test_setup_code"], *held, "print('FP_OK')", ""])
    try:
        r = subprocess.run(
            ["docker", "run", "--rm", "--init", "-i", "--network", "none", "--memory", "256m",
             "--pids-limit", "64", "--cap-drop", "ALL", "--read-only", "--user", "65534",
             "python:3.12-alpine", "timeout", "10", "python", "-"],
            input=src, capture_output=True, text=True, timeout=60,
        )  # fmt: skip
        ok = r.returncode == 0 and "FP_OK" in r.stdout
    except subprocess.TimeoutExpired:
        ok = False
    out = {"task_id": row["task_id"], "held_out": len(held), "hidden_pass": ok,
           "served_model": row.get("firstpass", {}).get("x-firstpass-served-model"),
           "reason": row.get("firstpass", {}).get("x-firstpass-reason")}  # fmt: skip
    if base:
        body = json.dumps({"trace_id": trace[f"mbpp-{row['task_id']}"], "gate_id": "hidden-tests",
                           "verdict": "pass" if ok else "fail", "reporter": "grade_hidden.py"})  # fmt: skip
        req = urllib.request.Request(
            base + "/v1/feedback", body.encode(), {"content-type": "application/json"}
        )
        out["feedback"] = urllib.request.urlopen(req, timeout=30).status
    return out


with ThreadPoolExecutor(6) as pool, open(sys.argv[4], "w") as f:
    for g in pool.map(grade, rows):
        f.write(json.dumps(g) + "\n")
