"""The scripted baselines (ops/spark/schedules.py), their plan options (evaluate.py) and the usage matching
(match_usage.py) on synthetic result lines: round 1's form (no can_escalate) and this commit's form. Standard
library only, except the EvalRunner test (needs vlar_harness and vlar_ops; skipped elsewhere)."""
import argparse
import importlib.util
import json
import math
import random
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

HERE = Path(__file__).parents[1] / "ops" / "spark"
sys.path.insert(0, str(HERE))
import schedules as S  # noqa: E402
import match_usage as MU  # noqa: E402
import evaluate as EV  # noqa: E402

SPEC = importlib.util.spec_from_file_location("evalloop", HERE / "evalloop.py")
L = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(L)


def fake_uniform(seed, stream, index):
    assert stream == "eval_random"
    return random.Random(f"{seed}/{index}").random()


def run(policy, points=52, task=0, init=0, budget=260, seed=7):
    """Drive a rule over one episode's decision points (index k at step 10k), charging 10 steps per escalation."""
    out, left = [], budget
    for k in range(points):
        can = left >= 10
        c, info = S.choose(policy, task=task, init=init, rollout_seed=seed, index=k, step=10 * k, can_escalate=can,
                           escalations_so_far=sum(x == "escalate" for x in out), uniform=fake_uniform)
        out.append(c)
        left -= 10 * (c == "escalate")
    return out


# ------------------------------------------------------------------ the rules

@pytest.mark.parametrize("u", [0.0, 0.05, 0.1, 1 / 3, 0.37, 0.5, 1.0])
def test_floor_rule_escalates_round_n_u_times_evenly(u):
    esc = [i for i in range(1000) if S.fixed_escalates(i, u)]
    assert len(esc) == math.floor(1000 * u)
    gaps = {b - a for a, b in zip(esc, esc[1:])}
    assert gaps <= {math.floor(1 / u), math.ceil(1 / u)} if u else not esc


def test_floor_rule_refuses_usage_outside_0_1():
    for u in (-0.1, 1.5):
        with pytest.raises(ValueError):
            S.fixed_escalates(0, u)


def test_round_1_integer_spacing_still_runs():
    got = run({"method": "fixed", "spacing": 5}, points=20)
    assert [i for i, c in enumerate(got) if c == "escalate"] == [0, 5, 10, 15]


def test_no_rule_escalates_where_no_point_is_offered():
    for pol in ({"method": "fixed", "usage": 1.0}, {"method": "random", "rate": 1.0},
                {"method": "step_matched", "third_rates": {"0": [1, 1, 1]}}, {"method": "early_first", "n": 99},
                {"method": "control", "scenes": [[0, 0]], "until_step": 520}):
        got = run(pol)
        assert got.count("escalate") == 26 and got[:26] == ["escalate"] * 26 and set(got[26:]) == {"local"}


def test_random_and_step_matched_share_one_stream():
    a = run({"method": "random", "rates": {"0": 0.3}}, points=52, budget=10 ** 6)
    d = run({"method": "step_matched", "third_rates": {"0": [0.3, 0.3, 0.3]}}, points=52, budget=10 ** 6)
    assert a == d                                                # equal rates: the same choices
    lo = run({"method": "random", "rate": 0.1}, points=52, budget=10 ** 6)
    assert all(h == "escalate" for l, h in zip(lo, a) if l == "escalate")    # common random numbers: nested


def test_step_matched_uses_the_third_of_the_step():
    got = run({"method": "step_matched", "third_rates": {"0": [1.0, 0.0, 1.0]}}, points=52, budget=10 ** 6)
    assert [S.third_of(10 * k) for k, c in enumerate(got) if c == "local"] == [1] * 17
    assert S.third_of(169) == 0 and S.third_of(170) == 1 and S.third_of(339) == 1 and S.third_of(340) == 2


def test_early_first_and_control():
    got = run({"method": "early_first", "ns": {"0": 4, "1": 0}})
    assert got[:5] == ["escalate"] * 4 + ["local"] and got.count("escalate") == 4
    assert run({"method": "early_first", "ns": {"1": 3}}, task=1).count("escalate") == 3
    ctl = {"method": "control", "scenes": [[2, 7]], "until_step": 170}
    got = run(ctl, task=2, init=7)
    assert got[:17] == ["escalate"] * 17 and set(got[17:]) == {"local"}
    assert set(run(ctl, task=2, init=8)) == {"local"} and set(run(ctl, task=3, init=7)) == {"local"}


def test_check_refuses_a_missing_task_and_bad_values():
    with pytest.raises(KeyError, match="task 3"):
        S.check({"method": "random", "rates": {"0": 0.1}}, [0, 3])
    with pytest.raises(ValueError):
        S.check({"method": "step_matched", "third_rates": {"0": [0.1, 0.2]}}, [0])
    with pytest.raises(ValueError):
        S.check({"method": "random", "rate": 1.2}, [0])
    with pytest.raises(ValueError, match="not a scripted"):
        S.choose({"method": "decider"}, task=0, init=0, rollout_seed=0, index=0, step=0, can_escalate=True,
                 escalations_so_far=0)


# ------------------------------------------------------------------ match_usage on synthetic lines

def line(task, init, choices, *, logged, method="decider", decider="router", policy=None, abandoned=(), steps=None):
    """A result line as evaluate.py writes it: points every 10 steps, budget 260, an abandoned escalation charging
    nothing. `logged`: this commit's form (can_escalate, budget_remaining); else round 1's (index, step, choice)."""
    ds, left, pi05 = [], 260, 0
    for k, c in enumerate(choices):
        d = {"index": k, "step": 10 * k, "choice": c}
        if logged:
            d.update(can_escalate=left >= 10, budget_remaining=left)
        if c == "escalate":
            assert left >= 10
            if k not in abandoned:
                left -= 10; pi05 += 10
            elif logged:
                d["abandoned"] = True
        ds.append(d)
    pol = policy or {"method": method, **({"decider": decider} if method == "decider" else {})}
    rid = f"eval_{method}_x/t{task}/i{init}"
    return {"job_id": rid, "run_id": rid, "policy": pol, "decisions": ds,
            "run": {"task_id": task, "init_idx": init, "pi05_steps": pi05, "steps": steps or 10 * len(choices)}}


def write(d: Path, lines, shard=0):
    d.mkdir(parents=True, exist_ok=True)
    with open(d / f"eval_x-results-{shard}.jsonl", "a") as f:
        for x in lines:
            f.write(json.dumps(x) + "\n")
    return d


def seq(pattern):
    return [{"e": "escalate", "l": "local"}[c] for c in pattern]


@pytest.mark.parametrize("logged", [False, True])
def test_usage_counts_offered_points_and_thirds(tmp_path, logged):
    # task 0: 30 points, escalations at 0, 1, 20; task 1: 52 points, escalate the first 30 (26 succeed, cap reached)
    a = line(0, 0, seq("ee" + "l" * 18 + "e" + "l" * 9), logged=logged)
    b = line(1, 0, seq("e" * 26 + "l" * 26), logged=logged)
    write(tmp_path / "f0", [a]); write(tmp_path / "f1", [b], shard=1)
    rep = MU.build([tmp_path / "f0", tmp_path / "f1"])
    t0, t1 = rep["tasks"]["0"], rep["tasks"]["1"]
    assert (t0["decision_points"], t0["offered"], t0["escalations"]) == (30, 30, 3)
    assert t0["offered_by_third"] == [17, 13, 0] and t0["escalations_by_third"] == [2, 1, 0]
    assert t0["third_escalation_rate"] == [2 / 17, 1 / 13, 0.0] and t0["escalation_rate"] == 3 / 30
    assert (t0["pi05_steps"], t0["steps"], t0["usage"]) == (30, 300, 0.1)
    assert (t1["offered"], t1["escalations"], t1["escalation_rate"]) == (26, 26, 1.0)    # 26 points not offered
    assert (t1["pi05_steps"], t1["steps"], t1["usage"]) == (260, 520, 0.5)
    assert t1["lines_logged" if logged else "lines_rebuilt"] == 1 and t1["rebuild_mismatches"] == 0
    assert rep["params"]["random"]["rates"] == {"0": 0.1, "1": 1.0}                  # escalation rates
    assert rep["params"]["fixed"]["usages"] == {"0": 0.1, "1": 0.5}                  # π0.5 steps / steps
    assert rep["params"]["step_matched"]["third_rates"]["0"] == t0["third_escalation_rate"]
    assert rep["params"]["early_first"] is None and rep["pooled"]["offered"] == 56
    assert rep["pooled"]["usage"] == 290 / 820 and rep["pooled"]["escalation_rate"] == 29 / 56


def test_round_1_rebuild_is_exact_with_abandoned_escalations(tmp_path):
    # abandoned escalations charge nothing; round 1's lines do not mark them. Counting every escalation as charged
    # would end the offer too early; the rebuild (offered up to the last escalation, then by the run's π0.5 steps)
    # must agree with the live log point for point.
    cases = [("e" * 27 + "l" * 10, (3,)),                   # the cap reached one escalation late
             ("e" * 26 + "l" + "e" + "l" * 8, (0,)),        # a local point between the 26th and 27th
             ("e" * 28 + "l" * 6, (5, 9)),                  # two abandoned
             ("e" * 25 + "l" * 5, (2,)),                    # the cap never reached
             ("e" * 26 + "l" * 26, ()), ("l" * 52, ()), ("e" * 10, ())]
    for k, (pat, ab) in enumerate(cases):
        live = line(0, k, seq(pat), logged=True, abandoned=ab)
        old = line(0, k, seq(pat), logged=False, abandoned=ab)
        assert MU.rebuild_offered(old, 260, 10) == [d["can_escalate"] for d in live["decisions"]], pat
        write(tmp_path / "live", [live]); write(tmp_path / "old", [old])
    a, b = MU.build([tmp_path / "live"])["tasks"]["0"], MU.build([tmp_path / "old"])["tasks"]["0"]
    assert a["rebuild_mismatches"] == 0 and a["lines_logged"] == b["lines_rebuilt"] == len(cases)
    assert {k: a[k] for k in ("offered", "escalations", "offered_by_third")} == \
           {k: b[k] for k in ("offered", "escalations", "offered_by_third")}
    bad = line(0, 99, seq("e" * 3 + "l" * 3), logged=False)
    bad["run"]["pi05_steps"] = 25
    with pytest.raises(SystemExit, match="whole segments"):
        MU.rebuild_offered(bad, 260, 10)


def test_early_first_n_comes_from_the_random_run_at_the_same_rates(tmp_path):
    # task 1's episode runs 400 steps over its 20 points (the steps count is the run row's): escalation rate 0.1,
    # usage 20 / 400 = 0.05; (a) and (d) take the rate, (b) and (c) the usage
    write(tmp_path / "dec", [line(0, i, seq("e" + "l" * 9), logged=False) for i in range(4)]
                            + [line(1, 0, seq("ee" + "l" * 18), logged=False, steps=400)])
    rep = MU.build([tmp_path / "dec"])
    rates = rep["params"]["random"]["rates"]
    assert rates == {"0": 0.1, "1": 0.1} and rep["params"]["fixed"]["usages"] == {"0": 0.1, "1": 0.05}
    pol = {"method": "random", "rates": rates}
    write(tmp_path / "a", [line(0, i, seq("l" * n), logged=True, method="random", policy=pol) for i, n in
                           enumerate((40, 44, 46, 51))] + [line(1, 0, seq("l" * 52), logged=True, method="random", policy=pol)])
    rep = MU.build([tmp_path / "dec"], [tmp_path / "a"])
    assert rep["random_run"]["mean_points_per_episode"] == {"0": 45.25, "1": 52.0}
    assert rep["params"]["early_first"] == {"ns": {"0": 5, "1": 3}}            # 0.1 x 45.25 -> 5, 0.05 x 52 -> 3
    assert rep["random_run"]["realized_escalation_rate"] == {"0": 0.0, "1": 0.0}
    bad = {"method": "random", "rates": {"0": 0.2, "1": 0.1}}
    write(tmp_path / "b", [line(t, 0, seq("l" * 10), logged=True, method="random", policy=bad) for t in (0, 1)])
    with pytest.raises(SystemExit, match="not the \\(a\\) run"):
        MU.build([tmp_path / "dec"], [tmp_path / "b"])
    assert MU.round_half_up(2.5) == 3 and MU.round_half_up(3.5) == 4 and MU.round_half_up(2.49) == 2


def test_mixed_methods_duplicates_and_empty_folders_are_refused(tmp_path):
    write(tmp_path / "m", [line(0, 0, seq("l"), logged=True), line(0, 1, seq("l"), logged=True, decider="cascader_hist")])
    with pytest.raises(SystemExit, match="more than one"):
        MU.build([tmp_path / "m"])
    write(tmp_path / "d1", [line(0, 0, seq("l"), logged=True)]); write(tmp_path / "d2", [line(0, 0, seq("l"), logged=True)])
    with pytest.raises(SystemExit, match="twice"):
        MU.build([tmp_path / "d1", tmp_path / "d2"])
    (tmp_path / "empty").mkdir()
    with pytest.raises(SystemExit, match="no \\*-results"):
        MU.build([tmp_path / "empty"])


def test_cli_writes_params_that_evaluate_plan_reads(tmp_path, capsys):
    write(tmp_path / "dec", [line(t, 0, seq("e" + "l" * 19), logged=False) for t in range(10)])
    MU.main([str(tmp_path / "dec"), "--out", str(tmp_path / "p.json")])
    got = json.loads(capsys.readouterr().out)
    assert got["usage"] == 0.05 and got["escalation_rate"] == 0.05
    for m in ("random", "step_matched", "fixed"):
        a = args(method=m, params=str(tmp_path / "p.json"))
        pol = EV.scripted_policy(a)
        assert pol["method"] == m and len(pol["params_sha256"]) == 64
    with pytest.raises(SystemExit, match="no parameters for early_first"):
        EV.scripted_policy(args(method="early_first", params=str(tmp_path / "p.json")))


# ------------------------------------------------------------------ evaluate.py plan options and the loop's job list

def args(**k):
    base = dict(method="random", params=None, rate=None, usage=None, spacing=None, first_n=None, scenes_csv=None,
                until_step=170, tasks="0-9", inits="0-49", only_scenes=False)
    return argparse.Namespace(**{**base, **k})


def test_plan_needs_exactly_one_parameter_source(tmp_path):
    assert EV.scripted_policy(args(rate=0.2)) == {"method": "random", "rate": 0.2}
    assert EV.scripted_policy(args(method="fixed", usage=0.25)) == {"method": "fixed", "usage": 0.25}
    assert EV.scripted_policy(args(method="early_first", first_n=3)) == {"method": "early_first", "n": 3}
    for bad in (args(), args(rate=0.1, params="x"), args(method="fixed", usage=0.1, spacing=5), args(method="step_matched")):
        with pytest.raises(SystemExit, match="exactly one"):
            EV.scripted_policy(bad)


def test_control_takes_the_failed_scenes_of_a_runs_table(tmp_path):
    csv = tmp_path / "base-runs.csv"
    csv.write_text("run_id,task_id,init_idx,success\nb/t0/i0,0,0,True\nb/t0/i1,0,1,False\nb/t3/i9,3,9,False\n")
    pol = EV.scripted_policy(args(method="control", scenes_csv=str(csv)))
    assert pol["scenes"] == [[0, 1], [3, 9]] and pol["until_step"] == 170
    csv.write_text("run_id,task_id,init_idx,success\nb/t0/i0,0,0,maybe\n")
    with pytest.raises(SystemExit, match="True or False"):
        EV.failed_scenes(str(csv))


def test_the_loop_accepts_the_new_methods():
    rows = L.parse_jobs([json.dumps({"method": m, "tag": "t", "args": "--params /p.json"})
                         for m in ("step_matched", "early_first", "control")])
    assert [r[0] for r in rows] == ["eval_step_matched_t", "eval_early_first_t", "eval_control_t"]


# ------------------------------------------------------------------ the runner's choice and decision record

def test_eval_runner_logs_offer_and_budget_at_every_decision():
    pytest.importorskip("vlar_harness.collect")
    pytest.importorskip("vlar_ops.plan")
    R = EV.make_runner_class()
    r = R.__new__(R)
    r.policy, r.decisions = None, []
    job = NS(spec={"policy": {"method": "fixed", "usage": 0.5}, "task_id": 0, "init_idx": 0})
    ep = NS(state=NS(rollout_seed=7000000))
    got = [r._choice(job, ep, NS(index=i, step=10 * i, can_escalate=i < 3, budget_remaining_steps=20)) for i in range(5)]
    assert [c for c, _ in got] == ["local", "escalate", "local", "local", "local"]
    job.spec["policy"] = {"method": "random", "rate": 0.5}
    from vlar_ops.plan import unit_uniform
    c, info = r._choice(job, ep, NS(index=4, step=40, can_escalate=True, budget_remaining_steps=20))
    assert info == {"u": unit_uniform(7000000, "eval_random", 4)} and c == ("escalate" if info["u"] < 0.5 else "local")
