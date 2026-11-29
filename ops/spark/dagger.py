"""A DAgger round on the Spark (SPEC §7, §9; the Spark's draft S6, S7): the pieces between the stages. Exploratory,
outside the pre-registered plan. Ops-side only: no harness, `vlar_ops` or `vlar_train` code changes.

Stages and where each runs (`dagger_round.sh` drives them):
1. collection: `evaluate.py --method decider --namespace dagger --record full --collector-dir C`, through the
   evaluation loop (step 690); job lists from `jobs-collect` here.
2. sampling: `plan` here, a stratified draw of the collection's decision points with inclusion probabilities.
3. branch labels: `branches.py run` and `assemble` on that plan (step 695).
4. retraining: `python -m vlar_train` on a records view (`view` here) with and without the DAgger label maps.
5. evaluation: the retrained folds through the evaluation loop; job lists from `jobs-eval` here.
6. analysis: `dagger_analysis.py`.

    python dagger.py plan --collection DIR --collection-phase P --phase BRANCH_PHASE --out PLAN_DIR
                          --per-task N --collector NAME [--failed-share 0.6667] [--seed S]
        The collection's measured decision points (its `points` table: every row has a snapshot) with their parent
        episode's live outcome, a stratified draw per task (`dagger_selection`) and `vlar_ops.branchplan.branch_plan`
        with the collection tunables (3 seeds, b1 and b2). Writes plan.json, labels.json (the label map) and
        selection.json, as `branches.py plan` does.
    python dagger.py jobs-collect --collector-dir D --tag T --inits 1-49:2 [--tasks 0-9] --out FILE
    python dagger.py jobs-eval --train DIR --decider NAME --tag T [--folds 0-9] --out FILE
        JSON-lines job lists for the evaluation loop (step 690).
    python dagger.py view --out VIEW ROOT [ROOT ...]
        one records folder (`VIEW/records/<table>/<phase>/<job>.parquet`) from several, by hard link, for
        `vlar_train --records`; a key present in two roots stops it. Standard library only.

Sampling (stage 2). §9: the DAgger round's decision points are sampled "as in §7", and §7's sampling became
amendment 57's outcome-stratified draw, which Phase 1 used for base parents (`stratified_selection`: per task, a
share from failed parents, uniform within each stratum, inclusion probability n/N). The DAgger rollouts all record
`full` from the start (S6: no screen), so every collected episode is a parent and the draw is by point, as for base
parents: strata (collector, task, parent outcome), the parent's outcome being its own live result (success before
520 steps and within the time limit, under its own profile). `dagger_selection` is `stratified_selection` with the
source `dagger` and the collector in the stratum; on base-sourced points it gives the same draw (tested). A DAgger
parent is not a seed of b1 (it is the collector's continuation, not X-VLA's), so every point gets 3 seeds of each
branch (`branch_plan` with source `dagger`).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import shlex
from pathlib import Path
from typing import Iterable, Mapping

TABLES = ("runs", "events", "points", "steps")


# ---------------------------------------------------------------- sampling (stage 2)

def dagger_selection(points: Iterable, parent_success: Mapping[str, bool], *, collector: str, step_limit: int,
                     interval: int, dp_sampling: Mapping) -> dict[str, dict]:
    """Per task, `per_task` points: round(failed_share x per_task) from failed parents and the rest from successful
    ones, each stratum short of points made up from the other; uniform without replacement within a stratum (points
    ordered by the seeded hash `stratified_selection` uses), hence π = n/N for every point of the stratum. The same
    rule as `vlar_ops.branchplan.stratified_selection`, for DAgger parents (source `dagger`, one collector)."""
    from vlar_ops.branchplan import BranchPlanError, _stratified_settings, eligible
    from vlar_ops.plan import unit_uniform
    st = _stratified_settings(dp_sampling)
    strata: dict[tuple[int, str], list] = {}
    for p in points:
        if p.source != "dagger":
            raise BranchPlanError(f"{p.snapshot_id}: source {p.source!r}, not a DAgger parent")
        if p.episode_id not in parent_success:
            raise BranchPlanError(f"{p.snapshot_id}: parent {p.episode_id} has no recorded outcome")
        if not eligible(p, step_limit=step_limit, interval=interval, min_calls=st["min_calls"]):
            continue
        outcome = "success" if parent_success[p.episode_id] else "failure"
        strata.setdefault((p.task_id, outcome), []).append(p)
    out: dict[str, dict] = {}
    for task in sorted({k[0] for k in strata}):
        fail, succ = strata.get((task, "failure"), []), strata.get((task, "success"), [])
        n = st["per_task"]
        n_f = min(int(round(st["failed_share"] * n)), len(fail))
        n_s = min(n - n_f, len(succ))
        n_f = min(n - n_s, len(fail))
        for outcome, pool, k in (("failure", fail, n_f), ("success", succ, n_s)):
            order = sorted(pool, key=lambda q: (unit_uniform("dp-stratified", st["seed"], q.episode_id, q.index),
                                                q.snapshot_id))
            for q in order[:k]:
                out[q.snapshot_id] = {"stratum": {"source": "dagger", "collector": collector, "task_id": task,
                                                  "parent_outcome": outcome},
                                      "stratum_size": len(pool), "stratum_drawn": k,
                                      "inclusion_prob": k / len(pool), "by": "point"}
    return out


def collection_points(runs: list[dict], points: list[dict], phase: str):
    """DecisionPointRefs (source `dagger`) of a collection's measured points, and each parent's live outcome.
    Every parent must be a record-`full` routed episode with the live time limit, in the DAgger namespace's phase."""
    from vlar_ops.branchplan import DecisionPointRef
    par = {r["run_id"]: r for r in runs if r.get("run_kind") == "episode" and r.get("phase") == phase}
    if not par:
        raise SystemExit(f"no episode runs of phase {phase}")
    bad = [k for k, r in par.items() if r.get("record") != "full" or not r.get("time_limit") or r.get("mode") != "routed"]
    if bad:
        raise SystemExit(f"{len(bad)} parents are not routed record-full runs with the live limit, e.g. {bad[0]}")
    refs, seen = [], set()
    for p in points:
        r = par.get(p["run_id"])
        if r is None:
            continue
        sid = p["snapshot_id"]
        if sid in seen:
            raise SystemExit(f"{sid}: two points rows")
        seen.add(sid)
        refs.append(DecisionPointRef(sid, p["run_id"], "dagger", int(r["task_id"]), int(r["init_idx"]), int(p["index"]),
                                     int(p["budget_remaining_steps"])))
    return refs, {k: bool(r["success"]) for k, r in par.items()}


def cmd_plan(a):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from branches import staged_parts, staged_snapshots
    from vlar_harness.config import load_config
    from vlar_ops.branchplan import branch_plan
    from vlar_ops.tunables import load_tunables

    def table(name):
        parts = staged_parts(a.collection, name, a.collection_phase)
        if not parts:
            raise SystemExit(f"no staged {name} parts under {a.collection}/records/{a.collection_phase}")
        return pa.concat_tables([pq.read_table(p) for p in parts]).to_pylist()

    cfg, tun = load_config(), load_tunables()
    step_limit, interval = int(cfg["env"]["step_limit"]), int(cfg["decision"]["interval_steps"])
    runs = table("runs")
    refs, success = collection_points(runs, table("points"), a.collection_phase)
    have = staged_snapshots(a.collection)
    missing = [r.snapshot_id for r in refs if r.snapshot_id not in have]
    if missing:
        raise SystemExit(f"{len(missing)} measured points have no staged snapshot, e.g. {missing[0]}")
    profiles = sorted({str(r.get("profile")) for r in runs if r.get("phase") == a.collection_phase})
    dec = a.collector
    dp = {"scheme": "stratified", "seed": int(a.seed), "per_task": int(a.per_task), "failed_share": float(a.failed_share),
          "min_calls": 1}
    sel = dagger_selection(refs, success, collector=dec, step_limit=step_limit, interval=interval, dp_sampling=dp)
    b = tun["branches"]
    plan, labels = branch_plan(a.phase, refs, branches=cfg["branches"], step_limit=step_limit, interval=interval,
                               seeds=b["seeds"], enabled=b["enabled"], tier_one_seeds=b["tier_one_seeds"],
                               order_seed=tun["order_seed"], dp_sampling=dp, selection=sel)
    by_task: dict[int, dict] = {}
    for s in sel.values():
        row = by_task.setdefault(s["stratum"]["task_id"], {"failure": 0, "success": 0})
        row[s["stratum"]["parent_outcome"]] += 1
    eps = {}
    for r in runs:
        if r.get("phase") == a.collection_phase and r.get("run_kind") == "episode":
            eps.setdefault(int(r["task_id"]), {"episodes": 0, "failed": 0})
            eps[int(r["task_id"])]["episodes"] += 1
            eps[int(r["task_id"])]["failed"] += not r["success"]
    selection = {"phase": a.phase, "collection_phase": a.collection_phase, "collector": dec,
                 "profiles": profiles, "settings": dp, "n_points": len(sel), "n_jobs": len(plan.jobs),
                 "plan_id": plan.plan_id, "measured_points": len(refs), "episodes": len(success),
                 "episodes_by_task": {str(t): v for t, v in sorted(eps.items())},
                 "drawn": {str(t): v for t, v in sorted(by_task.items())},
                 "strata": {f"t{s['stratum']['task_id']}/{s['stratum']['parent_outcome']}":
                            {"size": s["stratum_size"], "drawn": s["stratum_drawn"], "inclusion_prob": s["inclusion_prob"]}
                            for s in sel.values()},
                 "calibration_hash": cfg.calibration_hash}
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    plan.write(out / "plan.json")
    for name, obj in (("labels", labels), ("selection", selection)):
        (out / f"{name}.json").write_text(json.dumps(obj, indent=1, sort_keys=True, default=int))
    print(json.dumps({k: selection[k] for k in ("phase", "n_points", "n_jobs", "plan_id", "measured_points",
                                                "episodes", "drawn")}))


# ---------------------------------------------------------------- job lists (stages 1 and 5)

def collect_jobs(collector_dir: str, tag: str, inits: str, tasks: str = "0-9") -> list[dict]:
    args = f"--collector-dir {shlex.quote(collector_dir)} --namespace dagger --record full --tasks {tasks} " \
           f"--inits {inits} --min-members 5"
    return [{"method": "decider", "tag": tag, "args": args}]


def eval_jobs(train: str, decider: str, tag: str, folds: Iterable[int] = range(10), inits: str = "0-49") -> list[dict]:
    return [{"method": "decider", "tag": f"{tag}_f{f}",
             "args": f"--decider-dir {shlex.quote(str(Path(train) / f'fold{f}' / decider))} --tasks {f} "
                     f"--inits {inits} --min-members 5"} for f in folds]


def write_jobs(jobs: list[dict], dst: str) -> None:
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    Path(dst).write_text("".join(json.dumps(j) + "\n" for j in jobs))
    print(json.dumps({"out": dst, "jobs": len(jobs)}))


def _folds(text: str) -> list[int]:
    lo, _, hi = text.partition("-")
    return list(range(int(lo), int(hi or lo) + 1))


# ---------------------------------------------------------------- records view (stage 4)

def build_view(roots: list[str], out: str) -> dict:
    """`out/records/<table>/<phase>/<job>.parquet` linked from every root's `records/` (copied where the link is
    refused, e.g. a file a container wrote as another user). A key in two roots, or an existing different file at a
    key, stops it before anything is linked; an existing identical file is kept, so a rerun is a no-op."""
    import filecmp
    import shutil
    same = lambda a, b: os.path.samefile(a, b) or filecmp.cmp(a, b, shallow=False)  # noqa: E731
    plan: dict[str, Path] = {}
    for root in roots:
        for f in sorted(glob.glob(str(Path(root) / "records" / "*" / "*" / "*.parquet"))):
            key = str(Path(f).relative_to(root))
            if key in plan:
                raise SystemExit(f"{key} is in two roots: {plan[key]} and {f}")
            plan[key] = Path(f)
    if not plan:
        raise SystemExit(f"no records under {roots}")
    for key, src in plan.items():
        dst = Path(out) / key
        if dst.exists() and not same(dst, src):
            raise SystemExit(f"{dst} exists and is not {src}")
    n = {"linked": 0, "copied": 0, "kept": 0}
    for key, src in plan.items():
        dst = Path(out) / key
        if dst.exists():
            n["kept"] += 1
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(src, dst)
            n["linked"] += 1
        except PermissionError:
            shutil.copy2(src, dst)
            n["copied"] += 1
    counts: dict[str, int] = {}
    for key in plan:
        t, ph = key.split("/")[1:3]
        counts[f"{t}/{ph}"] = counts.get(f"{t}/{ph}", 0) + 1
    return {"files": len(plan), **n, "parts": counts}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--collection", required=True); p.add_argument("--collection-phase", required=True)
    p.add_argument("--phase", required=True); p.add_argument("--out", required=True)
    p.add_argument("--per-task", type=int, required=True); p.add_argument("--failed-share", type=float, default=2 / 3)
    p.add_argument("--seed", type=int, default=20261129); p.add_argument("--collector", required=True,
                                                                     help="the collecting decider's name")
    c = sub.add_parser("jobs-collect")
    c.add_argument("--collector-dir", required=True); c.add_argument("--tag", required=True)
    c.add_argument("--inits", required=True); c.add_argument("--tasks", default="0-9"); c.add_argument("--out", required=True)
    e = sub.add_parser("jobs-eval")
    e.add_argument("--train", required=True); e.add_argument("--decider", required=True); e.add_argument("--tag", required=True)
    e.add_argument("--folds", default="0-9"); e.add_argument("--inits", default="0-49"); e.add_argument("--out", required=True)
    v = sub.add_parser("view")
    v.add_argument("--out", required=True); v.add_argument("roots", nargs="+")
    a = ap.parse_args()
    if a.cmd == "plan":
        cmd_plan(a)
    elif a.cmd == "jobs-collect":
        write_jobs(collect_jobs(a.collector_dir, a.tag, a.inits, a.tasks), a.out)
    elif a.cmd == "jobs-eval":
        write_jobs(eval_jobs(a.train, a.decider, a.tag, _folds(a.folds), a.inits), a.out)
    else:
        print(json.dumps(build_view(a.roots, a.out), sort_keys=True))


if __name__ == "__main__":
    main()
