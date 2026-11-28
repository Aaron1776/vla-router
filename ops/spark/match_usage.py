"""Usage of an evaluation run, per task, and the matched parameters of the scripted baselines (the follow-up
amendment's item (2)). Standard library only; reads result lines, writes one JSON file, nothing else.

    python match_usage.py DIR [DIR ...] --out PARAMS.json [--random-run DIR ...] [--budget 260] [--segment 10]

DIR: folders of `evaluate.py run` result lines (`*-results-*.jsonl`), e.g. one decider's fold folders. All lines
must come from one method (and one decider name); a run id twice is refused. Everything is pooled per task over
every episode of that task.

Offered points: a decision point is offered when at least one segment of π0.5 budget is left. Lines that log
`can_escalate` (runs from this commit on) are read as logged. Round 1's lines do not, so it is rebuilt from the
decision list and the run row: the budget left only falls, so every point up to the episode's last escalation was
offered; after it no budget is charged any more, so the budget left is budget - the run's π0.5 steps (a whole number
of segments, since the episode went on). This needs no knowledge of which escalations were abandoned (no π0.5
answer, no budget charged). Lines that log it are rebuilt too, as a check: `rebuild_mismatches` counts the points
where the two differ (expected 0).

Per task: episodes, decision points, offered points, escalations (every escalate choice, abandoned ones included),
the escalation rate r = escalations / offered points, the same per third of the episode (steps 0-169, 170-339,
340-519), mean decision points and mean offered points per episode, and the usage (the amendment's definition)
u = π0.5 steps / executed steps, both summed over the task's episodes from the run rows. Parameters (the `params`
block, read by `evaluate.py plan --params`):
  random       (a)  rates[task] = r
  step_matched (d)  third_rates[task] = the per-third escalation rate (0 where the run had no offered point there)
  fixed        (b)  usages[task] = u (the floor rule's fractional spacing 1/u)
  early_first  (c)  ns[task] = round-half-up(u x mean decision points per episode of the (a) run, the run at the
                    same escalation rates); only with --random-run (its policy rates must equal r), else null
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import sys
from pathlib import Path

THIRDS = (170, 340)


def third_of(step: int) -> int:
    return 0 if step < THIRDS[0] else (1 if step < THIRDS[1] else 2)


def read_lines(dirs) -> list[dict]:
    lines, seen = [], set()
    for d in dirs:
        files = sorted(glob.glob(str(Path(d) / "*-results-*.jsonl")))
        if not files:
            raise SystemExit(f"{d}: no *-results-*.jsonl files")
        for f in files:
            for n, raw in enumerate(open(f), 1):
                if not raw.strip():
                    continue
                x = json.loads(raw)
                if x["run_id"] in seen:
                    raise SystemExit(f"{f}:{n}: run {x['run_id']} appears twice")
                seen.add(x["run_id"])
                lines.append(x)
    if not lines:
        raise SystemExit("no result lines")
    return lines


def rebuild_offered(line: dict, budget: int, segment: int) -> list[bool]:
    """Offered or not per decision (index order), from the choices and the run's π0.5 steps alone."""
    ds = sorted(line["decisions"], key=lambda d: d["index"])
    last = max((k for k, d in enumerate(ds) if d["choice"] == "escalate"), default=-1)
    if last == len(ds) - 1:
        return [True] * len(ds)
    pi05 = int(line["run"]["pi05_steps"])
    if pi05 % segment or not 0 <= pi05 <= budget:
        raise SystemExit(f"{line['run_id']}: {pi05} π0.5 steps with decision points after the last escalation "
                         f"(expected whole segments of {segment} within the budget {budget})")
    after = budget - pi05 >= segment
    return [k <= last or after for k in range(len(ds))]


def offered_points(line: dict, budget: int, segment: int) -> tuple[list[bool], bool, int]:
    """Per decision (index order): offered or not; whether the line logged it; points where rebuild and log differ."""
    ds = sorted(line["decisions"], key=lambda d: d["index"])
    logged = bool(ds) and all("can_escalate" in d for d in ds)
    if ds and not logged and any("can_escalate" in d for d in ds):
        raise SystemExit(f"{line['run_id']}: some decisions log can_escalate and some do not")
    rebuilt = rebuild_offered(line, budget, segment)
    out = [bool(d["can_escalate"]) for d in ds] if logged else rebuilt
    for d, off in zip(ds, out):
        if d["choice"] == "escalate" and not off:
            raise SystemExit(f"{line['run_id']}: an escalation at index {d['index']} where no point was offered")
    return out, logged, sum(a != b for a, b in zip(out, rebuilt))


def usage(lines, budget: int, segment: int) -> dict:
    tasks: dict[int, dict] = {}
    for x in lines:
        t = int(x["run"]["task_id"])
        r = tasks.setdefault(t, {"episodes": 0, "decision_points": 0, "offered": 0, "escalations": 0,
                                 "pi05_steps": 0, "steps": 0,
                                 "offered_by_third": [0, 0, 0], "escalations_by_third": [0, 0, 0],
                                 "lines_logged": 0, "lines_rebuilt": 0, "rebuild_mismatches": 0})
        ds = sorted(x["decisions"], key=lambda d: d["index"])
        off, logged, mism = offered_points(x, budget, segment)
        r["episodes"] += 1
        r["pi05_steps"] += int(x["run"]["pi05_steps"]); r["steps"] += int(x["run"]["steps"])
        r["decision_points"] += len(ds)
        r["lines_logged" if logged else "lines_rebuilt"] += 1
        r["rebuild_mismatches"] += mism
        for d, o in zip(ds, off):
            if not o:
                continue
            k = third_of(int(d["step"]))
            esc = d["choice"] == "escalate"
            r["offered"] += 1; r["offered_by_third"][k] += 1
            r["escalations"] += esc; r["escalations_by_third"][k] += esc
    for r in tasks.values():
        r["escalation_rate"] = r["escalations"] / r["offered"] if r["offered"] else 0.0
        r["third_escalation_rate"] = [e / o if o else 0.0 for e, o in zip(r["escalations_by_third"], r["offered_by_third"])]
        r["usage"] = r["pi05_steps"] / r["steps"] if r["steps"] else 0.0
        r["mean_points_per_episode"] = r["decision_points"] / r["episodes"]
        r["mean_offered_per_episode"] = r["offered"] / r["episodes"]
    return {str(t): tasks[t] for t in sorted(tasks)}


def describe(lines) -> dict:
    kinds = sorted({(x["policy"].get("method"), x["policy"].get("decider") or "") for x in lines})
    if len(kinds) != 1:
        raise SystemExit(f"result lines from more than one method or decider: {kinds}")
    return {"method": kinds[0][0], "decider": kinds[0][1] or None, "lines": len(lines),
            "phases": sorted({x["run_id"].split("/")[0] for x in lines})}


def round_half_up(v: float) -> int:
    return int(math.floor(v + 0.5))


def build(dirs, random_dirs=None, budget: int = 260, segment: int = 10) -> dict:
    lines = read_lines(dirs)
    src = describe(lines)
    per = usage(lines, budget, segment)
    tot = {k: sum(r[k] for r in per.values())
           for k in ("episodes", "decision_points", "offered", "escalations", "pi05_steps", "steps")}
    tot["escalation_rate"] = tot["escalations"] / tot["offered"] if tot["offered"] else 0.0
    tot["usage"] = tot["pi05_steps"] / tot["steps"] if tot["steps"] else 0.0
    rate = {t: r["escalation_rate"] for t, r in per.items()}
    u = {t: r["usage"] for t, r in per.items()}
    params = {"random": {"rates": rate},
              "step_matched": {"third_rates": {t: r["third_escalation_rate"] for t, r in per.items()}},
              "fixed": {"usages": u}, "early_first": None}
    out = {"source": {**src, "folders": [str(d) for d in dirs]}, "budget_steps": budget, "segment_steps": segment,
           "tasks": per, "pooled": tot, "params": params}
    if random_dirs:
        rl = read_lines(random_dirs)
        rs = describe(rl)
        if rs["method"] != "random":
            raise SystemExit(f"--random-run lines are from {rs['method']}, not random")
        rper = usage(rl, budget, segment)
        ns, mism = {}, []
        for t in per:
            if t not in rper:
                raise SystemExit(f"--random-run has no episodes of task {t}")
            pol = next(x["policy"] for x in rl if str(x["run"]["task_id"]) == t)
            got = pol.get("rate", (pol.get("rates") or {}).get(t))
            if got is None or abs(float(got) - rate[t]) > 1e-12:
                mism.append(f"task {t}: run rate {got}, escalation rate {rate[t]}")
            ns[t] = round_half_up(u[t] * rper[t]["mean_points_per_episode"])
        if mism:
            raise SystemExit("--random-run is not the (a) run at these escalation rates: " + "; ".join(mism))
        params["early_first"] = {"ns": ns}
        out["random_run"] = {**rs, "folders": [str(d) for d in random_dirs],
                             "mean_points_per_episode": {t: r["mean_points_per_episode"] for t, r in rper.items()},
                             "realized_usage": {t: r["usage"] for t, r in rper.items()},
                             "realized_escalation_rate": {t: r["escalation_rate"] for t, r in rper.items()}}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("dirs", nargs="+"); ap.add_argument("--out", required=True)
    ap.add_argument("--random-run", nargs="+", default=None)
    ap.add_argument("--budget", type=int, default=260); ap.add_argument("--segment", type=int, default=10)
    a = ap.parse_args(argv)
    rep = build(a.dirs, a.random_run, a.budget, a.segment)
    Path(a.out).write_text(json.dumps(rep, indent=1, sort_keys=True) + "\n")
    p = rep["pooled"]
    print(json.dumps({"out": a.out, "method": rep["source"]["method"], "episodes": p["episodes"],
                      "offered": p["offered"], "escalations": p["escalations"],
                      "escalation_rate": round(p["escalation_rate"], 6), "usage": round(p["usage"], 6),
                      "rebuild_mismatches": sum(r["rebuild_mismatches"] for r in rep["tasks"].values()),
                      "early_first": rep["params"]["early_first"] is not None}))


if __name__ == "__main__":
    sys.exit(main())
