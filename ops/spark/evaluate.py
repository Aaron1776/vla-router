"""The Spark's evaluation runs (SPEC §10), ops-side; no harness or `vlar_ops` change.

Every method's episodes use the evaluation rollout-seed namespace (`eval`: the same seed for every method at a task
and initial state) and scene seed 142 + init, each on a fresh simulator at setup count 2 (the re-plan's option (A)
for fresh-start runs, amendment 62 (2)). π0.5 is reached only through the gate (`pi05_gate.py`, one `/act` in flight).

Methods (`--method`):
- `xvla_only`: X-VLA alone (profile `none`). `pi05_only`: π0.5 alone (profile `none`, through the gate).
- Scripted baselines (`schedules.py`; routed, `router` profile, escalating only at offered points, run to 520 steps
  with no live time cut and scored offline from their event logs), parameters from `--params P` (the JSON
  `match_usage.py` writes; its block for the method) or given directly:
  `random` (a): `--rate R`, draw `vlar_ops.plan.unit_uniform(rollout seed, "eval_random", index)` < rate.
  `step_matched` (d): a rate per task and third of the episode (only from `--params`), the same draws.
  `fixed` (b): `--usage U`, the floor rule floor((i+1)U) > floor(iU); `--spacing K` is round 1's index % K == 0.
  `early_first` (c): `--first-n N`, the first N offered points of every episode.
  `control` (e): `--scenes-csv base-runs.csv` (its failed runs' scenes) and `--until-step 170`: every offered point
  before that step in those scenes, never elsewhere; `--only-scenes` plans only those scenes.
  Every decision record carries `can_escalate` and `budget_remaining` (π0.5 steps left), and `abandoned` when an
  escalation found no π0.5 answer (no budget charged).
- `decider`: routed under the decider's own profile with the live time limit, deciding from `observe()`
  (`live.py`): `--decider-dir <vlar_train fold dir>`, `--collector-dir <vlar_train collector dir>` (SPEC §9's
  collectors, `vlar_train.collectors`) or `--decider dummy:<decider name>` (random weights).

DAgger collection (SPEC §9; the Spark's draft S6): `--method decider --namespace dagger --record full`. The DAgger
rollout-seed namespace instead of `eval` (amendment 8: evaluation seeds are never used in data collection), record
`full` from the start (snapshot, camera images and a `points` row at every measured decision point, taken after the
point's calls and before the decision, exactly as `vlar_harness.collect.Runner` does for base rollouts), and the
phase `dagger_<method>_<tag>` in place of `eval_<method>_<tag>`. Record `full` is refused in the `eval` namespace and
the `dagger` namespace for every method but `decider`.

Transport (`transport.py`): X-VLA requests go without keep-alive (`Connection: close`); an episode that fails with a
transport error is redone from scratch after a health check, up to 2 times (`transport_retries` in its result line).

    python evaluate.py plan --method M --out DIR [--tag T] [--tasks 0-9] [--inits 0-49 | 1-49:2] [method options]
    python evaluate.py run --jobs DIR/<phase>-jobs.jsonl --shard I/N --out DIR [--pi05-port 8779] [--limit K]
"""
from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import asdict
from pathlib import Path

FRESH_SETUP_COUNT = 2          # option (A): a fresh simulator per episode
METHODS = {"xvla_only": dict(mode="xvla_only", profile="none", record="off", time_limit=False),
           "pi05_only": dict(mode="pi05_only", profile="none", record="off", time_limit=False),
           **{k: dict(mode="routed", profile="router", record="off", time_limit=False)
              for k in ("fixed", "random", "step_matched", "early_first", "control")},
           "decider": dict(mode="routed", profile=None, record="off", time_limit=True)}


NAMESPACES = ("eval", "dagger")   # rollout-seed namespaces this driver plans in (collection-v1.yaml)


def span(text: str) -> list[int]:
    """`a-b` (inclusive), `a` alone, or `a-b:s` (every s-th from a: `1-49:2` is the odd initial states)."""
    body, _, step = text.partition(":")
    lo, _, hi = body.partition("-")
    k = int(step or 1)
    if k < 1:
        raise SystemExit(f"{text}: the step must be at least 1")
    return list(range(int(lo), int(hi or lo) + 1, k))


def phase_name(method: str, tag: str = "", namespace: str = "eval") -> str:
    """`eval_<method>[_<tag>]`, or `dagger_<method>[_<tag>]` for DAgger collection (`evalloop.phase_of` agrees)."""
    return f"{namespace}_{method}" + (f"_{tag}" if tag else "")


DIRECT = {"random": ("rate",), "fixed": ("usage", "spacing"), "early_first": ("first_n",), "step_matched": (),
          "control": ("scenes_csv",)}
FIELD = {"rate": "rate", "usage": "usage", "spacing": "spacing", "first_n": "n"}


def failed_scenes(csv_path: str) -> list[list[int]]:
    """The (task, init) scenes of a runs table's failed runs (References/l4-phase0/runs/base-runs.csv)."""
    import csv
    rows = list(csv.DictReader(open(csv_path)))
    bad = [r for r in rows if str(r["success"]).strip().lower() not in ("true", "false")]
    if bad or not rows:
        raise SystemExit(f"{csv_path}: success must be True or False in every row ({len(bad)} rows are not)")
    return sorted({(int(r["task_id"]), int(r["init_idx"])) for r in rows if str(r["success"]).strip().lower() == "false"})


def scripted_policy(a) -> dict:
    import hashlib
    import schedules
    given = [k for k in DIRECT[a.method] if getattr(a, k) is not None]
    if bool(a.params) + len(given) != 1:
        raise SystemExit(f"{a.method}: give exactly one of --params or {', '.join('--' + k.replace('_', '-') for k in DIRECT[a.method]) or '(none)'}")
    if a.params:
        blob = Path(a.params).read_bytes()
        block = (json.loads(blob).get("params") or {}).get(a.method)
        if not block:
            raise SystemExit(f"{a.params} has no parameters for {a.method}")
        policy = {**block, "method": a.method, "params_file": a.params, "params_sha256": hashlib.sha256(blob).hexdigest()}
    elif a.method == "control":
        policy = {"method": "control", "scenes": [list(s) for s in failed_scenes(a.scenes_csv)],
                  "until_step": int(a.until_step), "scenes_csv": a.scenes_csv}
    else:
        k = given[0]
        policy = {"method": a.method, FIELD[k]: getattr(a, k)}
    schedules.check(policy, span(a.tasks))
    return policy


def cmd_plan(a):
    from vlar_ops.plan import episode_plan, load_collection_config
    m = dict(METHODS[a.method])
    policy = {"method": a.method}
    if a.method in DIRECT:
        policy = scripted_policy(a)
    if a.namespace not in NAMESPACES:
        raise SystemExit(f"--namespace {a.namespace}: one of {NAMESPACES}")
    if a.namespace == "dagger" and a.method != "decider":
        raise SystemExit("the dagger namespace is for DAgger collection: --method decider only")
    if a.record == "full" and a.namespace != "dagger":
        raise SystemExit("record full is for DAgger collection (--namespace dagger); evaluation records off")
    m["record"] = a.record if a.method == "decider" else m["record"]
    if a.method != "decider" and a.record != "off":
        raise SystemExit(f"{a.method}: record off only")
    if a.method == "decider":
        from live import RandomDecider, TrainedDecider
        given = [k for k in ("decider", "decider_dir", "collector_dir") if getattr(a, k)]
        if len(given) != 1:
            raise SystemExit("decider: give exactly one of --decider dummy:<name>, --decider-dir, --collector-dir")
        if a.decider:
            if not a.decider.startswith("dummy:"):
                raise SystemExit("--decider takes dummy:<decider name>")
            dec = RandomDecider(a.decider.split(":", 1)[1])
        elif a.collector_dir:
            dec = TrainedDecider.load_collector(a.collector_dir, min_members=int(a.min_members))
        else:
            dec = TrainedDecider.load(a.decider_dir, min_members=int(a.min_members))
        m["profile"] = dec.profile
        policy.update({**dec.meta, "decider_arg": a.decider or None, "decider_dir": a.decider_dir,
                       "collector_dir": a.collector_dir, "min_members": int(a.min_members)})
    ns = int(load_collection_config()["rollout_seed_namespaces"][a.namespace])
    phase = phase_name(a.method, a.tag, a.namespace)
    plan = episode_plan(phase, tasks=span(a.tasks), inits=span(a.inits), namespace=ns, mode=m["mode"],
                        profile=m["profile"], record=m["record"], order_seed=0, scene="project",
                        extra=lambda t, i: {"time_limit": m["time_limit"], "policy": policy})
    jobs = plan.jobs
    if a.only_scenes:
        if a.method != "control":
            raise SystemExit("--only-scenes is for the control's scene list")
        keep = {tuple(s) for s in policy["scenes"]}
        jobs = [j for j in jobs if (int(j.spec["task_id"]), int(j.spec["init_idx"])) in keep]
    Path(a.out).mkdir(parents=True, exist_ok=True)
    dst = Path(a.out) / f"{phase}-jobs.jsonl"
    dst.write_text("".join(json.dumps({"job": asdict(j), "setup_count": FRESH_SETUP_COUNT}, default=float) + "\n"
                           for j in jobs))
    print(json.dumps({"phase": phase, "jobs": len(jobs), "namespace": ns, "profile": m["profile"],
                      "record": m["record"], "time_limit": m["time_limit"], "policy": policy, "out": str(dst)},
                     default=str))


def make_runner_class():
    from vlar_harness.collect import Runner, _run_row
    from vlar_harness.snapshot import SnapshotStore
    from vlar_ops.plan import unit_uniform
    import schedules

    class EvalRunner(Runner):
        """`Runner` for evaluation jobs: the same episode code, with the job's live time limit and its policy."""

        def __init__(self, *a, policy, **k):
            super().__init__(*a, **k)
            self.policy, self.decisions, self.points = policy, [], 0

        def refuse(self, job):
            spec = job.spec
            scene = self.cfg.selected.get("scene_seed")
            if spec.get("scene", "project") != scene:
                return f"job wants scene_seed={spec.get('scene')}, this config has {scene}"
            return None

        def _choice(self, job, ep, dp):
            p = job.spec["policy"]
            if not dp.can_escalate:
                return "local", None
            if p["method"] == "decider":
                return self.policy.decide(ep.observe())
            spec = job.spec
            return schedules.choose(p, task=int(spec["task_id"]), init=int(spec["init_idx"]),
                                    rollout_seed=ep.state.rollout_seed, index=dp.index, step=dp.step,
                                    can_escalate=dp.can_escalate, uniform=unit_uniform,
                                    escalations_so_far=sum(d["choice"] == "escalate" for d in self.decisions))

        def _episode(self, job, out):
            spec = job.spec
            ep = self.make_episode(int(spec["task_id"]))
            episode_id = job.subject
            dp = ep.start(int(spec["init_idx"]), int(spec["rollout_seed"]), spec["mode"], episode_id,
                          profile=spec["profile"], record=spec["record"], time_limit=bool(spec.get("time_limit")))
            self.decisions, self.points = [], 0
            if spec["mode"] == "routed":
                if self.policy is not None:
                    self.policy.new_episode()
                while dp is not None:
                    if spec["record"] == "full":
                        self._record_point(ep, dp, episode_id, out)
                    choice, info = self._choice(job, ep, dp)
                    rec = {"index": dp.index, "step": dp.step, "choice": choice, **(info or {}),
                           "can_escalate": bool(dp.can_escalate), "budget_remaining": int(dp.budget_remaining_steps)}
                    self.decisions.append(rec)
                    outcome = ep.decide(choice)
                    if outcome.escalation_abandoned:
                        rec["abandoned"] = True
                    dp = outcome.next_point
            else:
                ep.run_episode()
            res, st = ep.result(), ep.state
            out.add_run(_run_row(episode_id, "episode", st, res, episode_id=episode_id))
            out.add_steps(episode_id, ep.trajectory)
            out.add_events(episode_id, ep.own_events)
            return {"run_id": episode_id, "success": res.success, "steps": res.steps, "points": self.points}

        def _record_point(self, ep, dp, episode_id, out):
            """Record `full` (DAgger collection): what `Runner._episode` writes at a measured decision point (its
            snapshot, taken after the point's calls, its camera images and its `points` row), before the decision."""
            m = ep.point_meas
            if m is not None and m["index"] == dp.index:
                sid = SnapshotStore.make_id(episode_id, dp.index)
                out.put_snapshot(sid, ep.snapshot(header=self.header))
                out.put_images(episode_id, dp.index, {k: ep.sim.obs[k] for k in ep.sim.camera_keys})
                out.add_point(episode_id, m, budget_remaining_steps=dp.budget_remaining_steps, snapshot_id=sid,
                              n_samples=ep.K)
                self.points += 1

    return EvalRunner


def cmd_run(a):
    import pyarrow.parquet as pq
    from vlar_harness import provenance
    from vlar_harness.config import load_config
    from vlar_harness.servers.clients import PI05Client, XVLAClient
    from vlar_ops.pilot import warm_up
    from vlar_ops.plan import Job
    from vlar_ops.vm_worker import ProductionEpisodes, check_servers

    import shutil
    import transport

    cfg = load_config()
    srv = cfg["servers"]
    xc = XVLAClient(srv["xvla"]["host"], int(srv["xvla"]["port"]))
    transport.no_keepalive(xc._session)          # one connection per X-VLA request (transport.py); π0.5 untouched
    pc = PI05Client(srv["pi05"]["host"], int(a.pi05_port))

    def servers_ok():
        infos = check_servers(cfg, {"xvla": xc, "pi05": pc})
        gate = infos["pi05"].get("gate") or {}
        if gate.get("mode") != "gate" or gate.get("max_in_flight") != 1:
            raise SystemExit(f"π0.5 is not behind the gate (port {a.pi05_port}: {gate or 'no gate block in /info'})")
        return infos, gate

    infos, gate = servers_ok()
    header = provenance.record_header(cfg)
    i, n = map(int, a.shard.split("/"))
    jobs = [json.loads(line) for line in open(a.jobs)][i::n][:a.limit]
    phase = jobs[0]["job"]["phase"] if jobs else "none"
    pol = jobs[0]["job"]["spec"]["policy"] if jobs else {}
    policy = None
    if pol.get("method") == "decider":
        from live import RandomDecider, TrainedDecider
        arg = pol.get("decider_arg") or ""
        if arg.startswith("dummy:"):
            policy = RandomDecider(arg.split(":", 1)[1])
        elif pol.get("collector_dir"):
            policy = TrainedDecider.load_collector(pol["collector_dir"], min_members=int(pol.get("min_members", 1)))
        else:
            policy = TrainedDecider.load(pol["decider_dir"], min_members=int(pol.get("min_members", 1)))
    EvalRunner = make_runner_class()
    out = Path(a.out); res_path = out / f"{phase}-results-{i}.jsonl"
    done = {json.loads(line)["job_id"] for line in open(res_path)} if res_path.exists() else set()
    platform = json.loads(Path(os.environ["VLAR_SPARK_PLATFORM"]).read_text()) if os.environ.get("VLAR_SPARK_PLATFORM") else {}
    for x in jobs:
        job = Job(**x["job"])
        if job.job_id in done:
            continue
        def attempt():
            episodes = ProductionEpisodes(cfg, xc, pc)
            try:
                t0 = time.monotonic()
                warm_up(episodes.sim(int(job.spec["task_id"])), x["setup_count"])
                t1 = time.monotonic()
                runner = EvalRunner(cfg, episodes, lambda key: None, out / "records", p_escalate=0.0, header=header,
                                    policy=policy)
                runner(job)
                return runner, t0, t1, time.monotonic()
            finally:
                episodes.close()

        job_dir = out / "records" / job.phase / job.job_id
        shutil.rmtree(job_dir, ignore_errors=True)   # not done: anything there is an interrupted attempt's
        (runner, t0, t1, t2), retried = transport.retry_episode(
            attempt, health=servers_ok, cleanup=lambda: shutil.rmtree(job_dir, ignore_errors=True),
            log=lambda m: print(f"{job.subject}: {m}", flush=True))
        run_row = pq.read_table(runner.job_dir(job) / "records" / "runs.parquet").to_pylist()[0]
        line = {"job_id": job.job_id, "run_id": job.subject, "setup_count": x["setup_count"], "run": run_row,
                "policy": job.spec["policy"], "decisions": runner.decisions,
                "points": runner.points, "transport_retries": len(retried), "transport_errors": retried,
                "seconds": {"warm_up": round(t1 - t0, 2), "episode": round(t2 - t1, 2)},
                "calibration_hash": cfg.calibration_hash, "image_digests": header.get("image_digests"),
                "servers": {k: v.get("batching") for k, v in infos.items()}, "pi05_gate": gate, "platform": platform}
        with open(res_path, "a") as f:
            f.write(json.dumps(line, default=str) + "\n")
        print(f"{job.subject}: success={run_row.get('success')} steps={run_row.get('steps')} "
              f"end={run_row.get('end_reason')} pi05_steps={run_row.get('pi05_steps')} {line['seconds']}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--method", choices=METHODS, required=True); p.add_argument("--out", required=True)
    p.add_argument("--tag", default=""); p.add_argument("--tasks", default="0-9"); p.add_argument("--inits", default="0-49")
    p.add_argument("--params", default=None, help="match_usage.py's JSON: its block for this method")
    p.add_argument("--rate", type=float, default=None); p.add_argument("--usage", type=float, default=None)
    p.add_argument("--spacing", type=int, default=None, help="round 1's integer spacing (index %% K == 0)")
    p.add_argument("--first-n", type=int, default=None)
    p.add_argument("--scenes-csv", default=None); p.add_argument("--until-step", type=int, default=170)
    p.add_argument("--only-scenes", action="store_true")
    p.add_argument("--decider", default=None); p.add_argument("--decider-dir", default=None)
    p.add_argument("--collector-dir", default=None, help="a vlar_train collector (SPEC §9): collector.json, checkpoints")
    p.add_argument("--namespace", default="eval", help="rollout-seed namespace: eval, or dagger for DAgger collection")
    p.add_argument("--record", default="off", choices=("off", "full"), help="full: DAgger collection only")
    p.add_argument("--min-members", type=int, default=5,
                   help="refuse a trained decider with fewer training-seed members (vlar_train trains 5)")
    r = sub.add_parser("run")
    r.add_argument("--jobs", required=True); r.add_argument("--out", required=True); r.add_argument("--shard", default="0/1")
    r.add_argument("--limit", type=int, default=None); r.add_argument("--pi05-port", type=int, default=8779)
    a = ap.parse_args()
    {"plan": cmd_plan, "run": cmd_run}[a.cmd](a)


if __name__ == "__main__":
    main()
