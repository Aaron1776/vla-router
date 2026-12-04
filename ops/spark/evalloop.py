"""Helpers for the evaluation loop (step 690): many of step 680's evaluation jobs under one server and gate session.
Standard library only (runs on the host); `compare` needs pyarrow for the record tables (run it in the sim image).

    python evalloop.py jobs FILE
        validate a JSON-lines job list, one job per line: {"method": M, "tag": T, "args": "..."} (step 680's
        EVAL_METHOD, EVAL_TAG and EVAL_ARGS); print one tab-separated line per job: phase, method, tag, args.
        The phase is `evaluate.py`'s: eval_<method>[_<tag>], or dagger_<method>[_<tag>] for a job with
        `--namespace dagger` (DAgger collection). Refused: an unknown method, a tag that is not [A-Za-z0-9_], two
        jobs with the same phase, a decider job without exactly one of --decider-dir and --collector-dir, an unknown
        namespace, and --min-members below 5.
    python evalloop.py split-gate --log GATE.jsonl --start T0 --end T1 --out FILE
        the gate's log lines whose arrival time lies in [T0, T1] (one job's window: jobs run one after another, so
        this is exactly what step 680's per-job gate log would hold).
    python evalloop.py compare DIR_A DIR_B
        two output folders of the same evaluation jobs (step 680 and step 690): per job, the result line (run row,
        decisions, policy, setup count, calibration, image digests, server geometry, gate) and the records (runs,
        events, steps tables) must be equal; the gate logs must hold the same requests (the multiset of action
        hashes). Timing (seconds), the code commit and the transport retries are reported, not compared. Exit 1 on
        any difference. --ignore-decision-fields F,G: leave these keys out of every decision record before comparing
        (to compare runs from before and after a commit that adds logged fields, such as can_escalate).
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import re
import shlex
import sys
from pathlib import Path

METHODS = ("xvla_only", "pi05_only", "fixed", "random", "step_matched", "early_first", "control", "decider")
MIN_MEMBERS = 5
SAME = ("run_id", "setup_count", "run", "policy", "decisions", "calibration_hash", "image_digests", "servers", "pi05_gate")
TABLES = ("runs", "events", "steps")


NAMESPACES = ("eval", "dagger")


def namespace_of(toks: list[str]) -> str:
    """The job's `--namespace` (evaluate.py's default: eval)."""
    if "--namespace" in toks:
        k = toks.index("--namespace")
        return toks[k + 1] if k + 1 < len(toks) else ""
    return "eval"


def phase_of(method: str, tag: str, namespace: str = "eval") -> str:
    return f"{namespace}_{method}" + (f"_{tag}" if tag else "")


def parse_jobs(lines) -> list[tuple[str, str, str, str]]:
    out, seen, problems = [], set(), []
    for n, line in enumerate(lines, 1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        try:
            j = json.loads(line)
        except json.JSONDecodeError as e:
            problems.append(f"line {n}: not JSON ({e})"); continue
        m, tag, args = j.get("method"), str(j.get("tag") or ""), str(j.get("args") or "")
        if m not in METHODS:
            problems.append(f"line {n}: method {m!r} is not one of {METHODS}"); continue
        if tag and not re.fullmatch(r"[A-Za-z0-9_]+", tag):
            problems.append(f"line {n}: tag {tag!r} must be letters, digits and _")
        if "\t" in args or "\n" in args:
            problems.append(f"line {n}: args must be one line without tabs")
        toks = shlex.split(args)
        if m == "decider" and ("--decider-dir" in toks) == ("--collector-dir" in toks):
            problems.append(f"line {n}: a decider job needs exactly one of --decider-dir and --collector-dir")
        ns = namespace_of(toks)
        if ns not in NAMESPACES:
            problems.append(f"line {n}: namespace {ns!r} is not one of {NAMESPACES}")
        if "--min-members" in toks:
            k = toks.index("--min-members")
            if k + 1 >= len(toks) or not toks[k + 1].isdigit() or int(toks[k + 1]) < MIN_MEMBERS:
                problems.append(f"line {n}: --min-members below {MIN_MEMBERS} is not allowed in the loop")
        ph = phase_of(m, tag, ns)
        if ph in seen:
            problems.append(f"line {n}: phase {ph} appears twice")
        seen.add(ph)
        out.append((ph, m, tag, args))
    if problems:
        raise ValueError("; ".join(problems))
    if not out:
        raise ValueError("no jobs")
    return out


def split_gate(log: Path, start: float, end: float) -> list[str]:
    keep = []
    for line in open(log):
        if line.strip() and start <= json.loads(line)["t_arrive"] <= end:
            keep.append(line if line.endswith("\n") else line + "\n")
    return keep


def results(d: Path) -> dict[str, dict]:
    out = {}
    for f in sorted(glob.glob(str(d / "*-results-*.jsonl"))):
        for line in open(f):
            x = json.loads(line)
            out[x["job_id"]] = x
    return out


def table(d: Path, phase: str, job: str, name: str):
    p = d / "records" / phase / job / "records" / f"{name}.parquet"
    if not p.exists():
        return None
    import pyarrow.parquet as pq
    return pq.read_table(p).to_pylist()


def gate_hashes(d: Path) -> collections.Counter:
    p = d / "gate.jsonl"
    return collections.Counter(json.loads(l).get("actions_sha256") for l in open(p)) if p.exists() else collections.Counter()


def _strip(decisions, fields):
    return [{k: v for k, v in d.items() if k not in fields} for d in decisions] if isinstance(decisions, list) else decisions


def compare(a: Path, b: Path, ignore_decision_fields=()) -> dict:
    ra, rb = results(a), results(b)
    ign = set(ignore_decision_fields)
    rep = {"jobs_a": len(ra), "jobs_b": len(rb), "only_a": sorted(set(ra) - set(rb)), "only_b": sorted(set(rb) - set(ra)),
           "differences": [], "commits": sorted({x.get("platform", {}).get("repo_commit", "")[:7] for x in [*ra.values(), *rb.values()]})}
    for job in sorted(set(ra) & set(rb)):
        x, y = ra[job], rb[job]
        for k in SAME:
            xv, yv = x.get(k), y.get(k)
            if k == "decisions" and ign:
                xv, yv = _strip(xv, ign), _strip(yv, ign)
            if xv != yv:
                rep["differences"].append({"job": job, "field": k})
        phase = x["run"].get("run_id", x["run_id"]).split("/")[0] if isinstance(x.get("run"), dict) else x["run_id"].split("/")[0]
        for t in TABLES:
            if table(a, phase, job, t) != table(b, phase, job, t):
                rep["differences"].append({"job": job, "table": t})
    ga, gb = gate_hashes(a), gate_hashes(b)
    rep["gate_requests"] = [sum(ga.values()), sum(gb.values())]
    rep["transport_retries"] = [sum(int(x.get("transport_retries") or 0) for x in r.values()) for r in (ra, rb)]
    rep["ignored_decision_fields"] = sorted(ign)
    if ga != gb:
        rep["differences"].append({"gate": "the gate logs hold different requests"})
    rep["equal"] = not rep["differences"] and not rep["only_a"] and not rep["only_b"] and bool(ra)
    return rep


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    j = sub.add_parser("jobs"); j.add_argument("file")
    s = sub.add_parser("split-gate")
    s.add_argument("--log", required=True); s.add_argument("--start", type=float, required=True)
    s.add_argument("--end", type=float, required=True); s.add_argument("--out", required=True)
    c = sub.add_parser("compare"); c.add_argument("a"); c.add_argument("b"); c.add_argument("--out", default=None)
    c.add_argument("--ignore-decision-fields", default="", help="comma-separated decision keys to leave out")
    a = ap.parse_args(argv)
    if a.cmd == "jobs":
        try:
            jobs = parse_jobs(open(a.file))
        except ValueError as e:
            sys.exit(f"job list {a.file}: {e}")
        for row in jobs:
            print("\t".join(row))
    elif a.cmd == "split-gate":
        lines = split_gate(Path(a.log), a.start, a.end) if Path(a.log).exists() else []
        Path(a.out).write_text("".join(lines))
        print(f"{len(lines)} gate requests -> {a.out}")
    else:
        rep = compare(Path(a.a), Path(a.b), [f for f in a.ignore_decision_fields.split(",") if f])
        if a.out:
            Path(a.out).write_text(json.dumps(rep, indent=1))
        print(json.dumps({k: v for k, v in rep.items() if k != "differences"} | {"n_differences": len(rep["differences"])}))
        for d in rep["differences"][:20]:
            print("DIFFERS:", d)
        sys.exit(0 if rep["equal"] else 1)


if __name__ == "__main__":
    main()
