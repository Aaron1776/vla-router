"""The DAgger round's ops pieces without a simulator (ops/spark/dagger.py, dagger_analysis.py, the DAgger parts of
evaluate.py, evalloop.py and live.py). Needs numpy, torch and a vlar_train with `variants` for the decider tests."""
import json
import os
import sys
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

np = pytest.importorskip("numpy")
sys.path.insert(0, str(Path(__file__).parents[1] / "ops" / "spark"))
import dagger  # noqa: E402
import dagger_analysis as DA  # noqa: E402
import evalloop  # noqa: E402
import evaluate  # noqa: E402
from vlar_ops.branchplan import DecisionPointRef, branch_plan, stratified_selection  # noqa: E402

DP = {"scheme": "stratified", "seed": 5, "per_task": 6, "failed_share": 2 / 3, "min_calls": 1}


def refs(source="dagger", tasks=(0, 1), episodes=4, points=12, seed=0):
    r = np.random.default_rng(seed)
    out, success = [], {}
    for t in tasks:
        for e in range(episodes):
            ep = f"dagger_decider_x/t{t}/i{2 * e + 1}" if source == "dagger" else f"base/t{t}/i{e}"
            success[ep] = bool(e % 2)
            for k in range(points):
                budget = int(r.choice([0, 10, 100, 260]))
                out.append(DecisionPointRef(f"{ep}/dp{k:02d}", ep, source, t, 2 * e + 1, k, budget))
    return out, success


# ---------------------------------------------------------------- sampling

def test_dagger_selection_is_the_stratified_rule_for_dagger_parents():
    pts, succ = refs("dagger")
    sel = dagger.dagger_selection(pts, succ, collector="cascader_hist", step_limit=520, interval=10, dp_sampling=DP)
    as_base = [DecisionPointRef(p.snapshot_id, p.episode_id, "base", p.task_id, p.init_idx, p.index,
                                p.budget_remaining_steps) for p in pts]
    ref = stratified_selection(as_base, succ, step_limit=520, interval=10, dp_sampling=DP)
    assert set(sel) == set(ref) and len(sel) == 12
    for sid, s in sel.items():
        assert s["inclusion_prob"] == ref[sid]["inclusion_prob"] and s["stratum_size"] == ref[sid]["stratum_size"]
        assert s["stratum"] == {**ref[sid]["stratum"], "source": "dagger", "collector": "cascader_hist"}
    by = {}
    for s in sel.values():
        by.setdefault((s["stratum"]["task_id"], s["stratum"]["parent_outcome"]), []).append(s)
    for (t, o), xs in by.items():
        assert len(xs) == (4 if o == "failure" else 2)
        assert all(abs(x["inclusion_prob"] - x["stratum_drawn"] / x["stratum_size"]) < 1e-15 for x in xs)
    ineligible = {p.snapshot_id for p in pts if p.budget_remaining_steps < 10}
    assert not set(sel) & ineligible


def test_dagger_selection_refuses_other_parents_and_unknown_outcomes():
    pts, succ = refs("base")
    with pytest.raises(ValueError):
        dagger.dagger_selection(pts, succ, collector="c", step_limit=520, interval=10, dp_sampling=DP)
    pts, succ = refs("dagger")
    succ.pop(pts[0].episode_id)
    with pytest.raises(ValueError):
        dagger.dagger_selection(pts, succ, collector="c", step_limit=520, interval=10, dp_sampling=DP)


def test_branch_plan_gives_dagger_points_three_seeds_of_each_branch():
    pts, succ = refs("dagger")
    sel = dagger.dagger_selection(pts, succ, collector="c", step_limit=520, interval=10, dp_sampling=DP)
    branches = {"b1_continue": {"calls": 0}, "b2_one_call": {"calls": 1}, "b3_three_calls": {"calls": 3},
                "b4_max": {"calls": "max"}}
    plan, labels = branch_plan("dagger_x", pts, branches=branches, step_limit=520, interval=10, seeds=3,
                               enabled=["b1_continue", "b2_one_call"], tier_one_seeds=2, order_seed=7, dp_sampling=DP,
                               selection=sel)
    assert len(labels) == 12 and len(plan.jobs) == 12 * 6
    for e in labels.values():
        assert e["parent_seeds"] == {} and e["selection"]["stratum"]["source"] == "dagger"
        assert e["calls"] == {"b1_continue": 0, "b2_one_call": 1}


def test_collection_points_reads_measured_points_and_live_outcomes():
    runs = [{"run_id": "dagger_decider_x/t0/i1", "run_kind": "episode", "phase": "dagger_decider_x", "record": "full",
             "time_limit": True, "mode": "routed", "task_id": 0, "init_idx": 1, "success": False},
            {"run_id": "other", "run_kind": "episode", "phase": "eval_x", "record": "off", "time_limit": True,
             "mode": "routed", "task_id": 0, "init_idx": 1, "success": True}]
    points = [{"run_id": "dagger_decider_x/t0/i1", "snapshot_id": f"dagger_decider_x/t0/i1/dp{k:02d}", "index": k,
               "budget_remaining_steps": 260 - 10 * k} for k in range(3)]
    rs, succ = dagger.collection_points(runs, points, "dagger_decider_x")
    assert [r.index for r in rs] == [0, 1, 2] and succ == {"dagger_decider_x/t0/i1": False}
    assert all(r.source == "dagger" and r.init_idx == 1 for r in rs)
    runs[0]["record"] = "off"
    with pytest.raises(SystemExit):
        dagger.collection_points(runs, points, "dagger_decider_x")


# ---------------------------------------------------------------- job lists and phases

def test_span_steps_and_phase_names_agree_with_the_loop():
    assert evaluate.span("1-49:2") == list(range(1, 50, 2)) and evaluate.span("0-48:2")[-1] == 48
    assert evaluate.span("3") == [3] and evaluate.span("0-2") == [0, 1, 2]
    jobs = dagger.collect_jobs("/c/cascader_hist", "small_ch", "1-49:2") + dagger.eval_jobs("/t", "cascader_hist", "r", [0, 1])
    lines = [json.dumps(j) for j in jobs]
    parsed = evalloop.parse_jobs(lines)
    assert [p[0] for p in parsed] == ["dagger_decider_small_ch", "eval_decider_r_f0", "eval_decider_r_f1"]
    assert evaluate.phase_name("decider", "small_ch", "dagger") == parsed[0][0]
    assert "--decider-dir /t/fold1/cascader_hist" in parsed[2][3]


def test_the_loop_refuses_bad_decider_sources_and_namespaces():
    bad = [{"method": "decider", "tag": "a", "args": "--decider-dir x --collector-dir y"},
           {"method": "decider", "tag": "b", "args": "--tasks 0"},
           {"method": "decider", "tag": "c", "args": "--collector-dir y --namespace base"}]
    for j in bad:
        with pytest.raises(ValueError):
            evalloop.parse_jobs([json.dumps(j)])


def plan_args(tmp, **k):
    a = dict(method="decider", out=str(tmp), tag="t", tasks="0-1", inits="1-3:2", params=None, rate=None, usage=None,
             spacing=None, first_n=None, scenes_csv=None, until_step=170, only_scenes=False, decider="dummy:cascader_hist",
             decider_dir=None, collector_dir=None, min_members=1, namespace="dagger", record="full")
    a.update(k)
    return Namespace(**a)


def test_collection_plan_uses_the_dagger_namespace_and_records_full(tmp_path):
    pytest.importorskip("torch"); pytest.importorskip("vlar_train.variants")
    evaluate.cmd_plan(plan_args(tmp_path))
    jobs = [json.loads(line) for line in open(tmp_path / "dagger_decider_t-jobs.jsonl")]
    assert len(jobs) == 4
    for x in jobs:
        s = x["job"]["spec"]
        assert s["record"] == "full" and s["time_limit"] is True and s["profile"] == "cascader_nospread"
        assert s["rollout_seed"] == 3000000 + 100 * s["task_id"] + s["init_idx"] and s["init_idx"] in (1, 3)
        assert x["job"]["subject"].startswith("dagger_decider_t/") and x["setup_count"] == 2
    evaluate.cmd_plan(plan_args(tmp_path, namespace="eval", record="off", tag="e", inits="0-1"))
    ev = [json.loads(line)["job"]["spec"] for line in open(tmp_path / "eval_decider_e-jobs.jsonl")]
    assert {s["rollout_seed"] - 100 * s["task_id"] - s["init_idx"] for s in ev} == {7000000}
    assert {s["record"] for s in ev} == {"off"}


@pytest.mark.parametrize("bad", [dict(namespace="eval", record="full"), dict(method="random", rate=0.1, decider=None),
                                 dict(namespace="explore"), dict(decider_dir="x"), dict(decider="cascader_hist")])
def test_collection_plan_refuses(tmp_path, bad):
    pytest.importorskip("torch"); pytest.importorskip("vlar_train.variants")
    with pytest.raises(SystemExit):
        evaluate.cmd_plan(plan_args(tmp_path, **bad))


# ---------------------------------------------------------------- the collector and record full

def test_collector_loads_every_member_at_the_stopping_epoch(tmp_path):
    pytest.importorskip("torch"); pytest.importorskip("vlar_train.variants")
    import inspect
    import live
    from vlar_train import deciders as D
    hidden = inspect.signature(D.make_model).parameters["hidden"].default
    import torch
    live.ensure_decider("cascader_hist")
    width = sum(live.column_width(c) for c in D.COLUMNS["cascader_hist"]) + 1
    for k in range(5):
        torch.manual_seed(k)
        m = D.make_model(width)
        p = tmp_path / "checkpoints" / f"seed{k}" / "epoch002.pt"
        p.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state": m.state_dict(), "mean": np.zeros(width), "std": np.ones(width), "n_in": width,
                    "hidden": list(hidden)}, p)
    (tmp_path / "collector.json").write_text(json.dumps({"decider": "cascader_hist", "stop_epoch": 2, "lambda": 0.03,
                                                         "seeds": [11, 12, 13, 14, 15], "median_best_epoch": 1.5}))
    dec = live.TrainedDecider.load_collector(tmp_path, min_members=5)
    assert len(dec.members) == 5 and dec.lam == 0.03 and dec.profile == "cascader_nospread"
    assert dec.meta["collector"] and dec.meta["stop_epoch"] == 2 and dec.meta["training_seeds"] == [11, 12, 13, 14, 15]
    x = np.random.default_rng(0).normal(size=(3, width))
    ps = []
    for model, mean, std in dec.members:
        with torch.no_grad():
            ps.append(torch.sigmoid(model(torch.from_numpy(((x - mean) / std).astype(np.float32)))).numpy())
    assert np.allclose(dec.predict(x), np.mean(ps, axis=0))
    with pytest.raises(ValueError):
        live.TrainedDecider.load_collector(tmp_path, min_members=6)
    (tmp_path / "collector.json").write_text(json.dumps({"decider": "cascader_hist", "stop_epoch": 3, "lambda": "Infinity",
                                                         "seeds": [1, 2, 3, 4, 5]}))
    with pytest.raises(ValueError):                       # no epoch-3 checkpoints
        live.TrainedDecider.load_collector(tmp_path)
    assert live._lambda("Infinity") == float("inf") and live._lambda(None) == float("inf")


def test_record_full_writes_the_point_before_the_decision():
    import vlar_harness.collect  # noqa: F401
    EvalRunner = evaluate.make_runner_class()
    calls = []

    class Out:
        def put_snapshot(self, sid, snap): calls.append(("snapshot", sid, snap))
        def put_images(self, ep, i, imgs): calls.append(("images", ep, i, sorted(imgs)))
        def add_point(self, ep, m, **k): calls.append(("point", ep, m["index"], k))

    ep = NS(point_meas={"index": 4}, snapshot=lambda header: ("snap", header["h"]), K=5,
            sim=NS(obs={"a": 1, "b": 2}, camera_keys=["a", "b"]))
    r = EvalRunner.__new__(EvalRunner)
    r.header, r.points = {"h": 1}, 0
    r._record_point(ep, NS(index=4, budget_remaining_steps=60), "dagger_decider_x/t0/i1", Out())
    assert [c[0] for c in calls] == ["snapshot", "images", "point"] and r.points == 1
    assert calls[0][1] == "dagger_decider_x/t0/i1/dp04" and calls[2][3]["budget_remaining_steps"] == 60
    calls.clear()
    r._record_point(NS(point_meas={"index": 3}), NS(index=4, budget_remaining_steps=60), "e", Out())
    r._record_point(NS(point_meas=None), NS(index=4, budget_remaining_steps=60), "e", Out())
    assert calls == [] and r.points == 1


# ---------------------------------------------------------------- records view

def test_view_links_every_root_and_refuses_a_key_twice(tmp_path):
    for root, phase in (("a", "base"), ("b", "dagger_x")):
        for t in ("runs", "points"):
            f = tmp_path / root / "records" / t / phase / "j1.parquet"
            f.parent.mkdir(parents=True)
            f.write_bytes(f"{root}{t}".encode())
    rep = dagger.build_view([str(tmp_path / "a"), str(tmp_path / "b")], str(tmp_path / "v"))
    assert rep["files"] == 4 and rep["linked"] == 4
    assert os.path.samefile(tmp_path / "v/records/runs/dagger_x/j1.parquet", tmp_path / "b/records/runs/dagger_x/j1.parquet")
    assert dagger.build_view([str(tmp_path / "a"), str(tmp_path / "b")], str(tmp_path / "v"))["kept"] == 4
    with pytest.raises(SystemExit):
        dagger.build_view([str(tmp_path / "a"), str(tmp_path / "a")], str(tmp_path / "w"))


def test_view_copies_where_a_link_is_refused_and_keeps_an_identical_copy(tmp_path, monkeypatch):
    f = tmp_path / "a" / "records" / "runs" / "p" / "j.parquet"
    f.parent.mkdir(parents=True); f.write_bytes(b"x")
    def refuse(*a):
        raise PermissionError("protected hard link")
    monkeypatch.setattr(dagger.os, "link", refuse)
    assert dagger.build_view([str(tmp_path / "a")], str(tmp_path / "v"))["copied"] == 1
    assert dagger.build_view([str(tmp_path / "a")], str(tmp_path / "v"))["kept"] == 1
    (tmp_path / "v/records/runs/p/j.parquet").write_bytes(b"y")
    with pytest.raises(SystemExit):
        dagger.build_view([str(tmp_path / "a")], str(tmp_path / "v"))


# ---------------------------------------------------------------- analysis

def test_paired_tests():
    assert DA.mcnemar(0, 0) == 1.0 and abs(DA.mcnemar(0, 6) - 2 / 64) < 1e-12
    assert DA.signflip([1.0] * 10) == 2 / 1024
    A = {(t, i): (i % 2 == 0) for t in range(10) for i in range(50)}
    r = DA.compare(A, A, list(range(10)), 0, resamples=50)
    assert r["diff"] == 0 and r["b"] == r["c"] == 0 and r["ci"] == [0.0, 0.0]


def write_fold(d: Path, sid, p, y, w, ep, lam):
    d.mkdir(parents=True)
    np.savez(d / "test_predictions.npz", p=p, y=y, mask=np.ones_like(y), weight=w, episode=ep,
             can_escalate=np.ones(len(sid), bool), p_constant=np.zeros(4), snapshot_id=np.array(sid))
    (d / "result.json").write_text(json.dumps({"lambda": {"lambda": lam}, "training_seeds": {"best_epochs": [1, 2]}}))


def test_offline_benefit_on_the_registered_rows(tmp_path):
    pytest.importorskip("vlar_train.benefit")
    r = np.random.default_rng(1)
    for f in range(10):
        n = 30
        sid = [f"base/t{f}/i{k % 6}/dp{k:02d}" for k in range(n)]
        y = np.round(r.uniform(0, 1, (n, 4)) * 3) / 3
        p = r.uniform(0, 1, (n, 4)); w = r.uniform(1, 5, n); ep = np.array([s.rsplit("/", 1)[0] for s in sid])
        write_fold(tmp_path / "r1" / f"fold{f}" / "d", sid, p, y, w, ep, 0.05)
        write_fold(tmp_path / "without" / f"fold{f}" / "d", sid, p, y, w, ep, 0.05)
        extra = [f"dagger_decider_x/t{f}/i1/dp{k:02d}" for k in range(5)]
        perm = r.permutation(n + 5)          # the retrained rows come in another order, with DAgger rows among them
        S = np.array(sid + extra)[perm]
        P = np.concatenate([p, r.uniform(0, 1, (5, 4))])[perm]
        Y = np.concatenate([y, np.round(r.uniform(0, 1, (5, 4)) * 3) / 3])[perm]
        Wt = np.concatenate([w, np.ones(5)])[perm]
        EP = np.concatenate([ep, np.array([f"dagger_decider_x/t{f}/i1"] * 5)])[perm]
        write_fold(tmp_path / "with" / f"fold{f}" / "d", list(S), P, Y, Wt, EP, 0.05)
    rep = DA.reproduction(tmp_path / "without", tmp_path / "r1", "d")
    assert rep["identical"]
    res = DA.benefit_compare(tmp_path / "with", tmp_path / "r1", "d", resamples=20)
    for m, v in res["with_minus_r1"].items():           # same predictions on the registered rows: no difference
        assert v["value"] == 0 or (v["value"] != v["value"]), m
    assert all(t["dagger_points"] == 5 and t["registered_points"] == 30 for t in res["per_task"])


def fake_live(root: Path, tag: str, succ, esc=1):
    for f in range(10):
        d = root / f"eval_decider_{tag}_f{f}"
        d.mkdir(parents=True)
        with open(d / f"eval_decider_{tag}_f{f}-results-0.jsonl", "w") as fh:
            for i in range(50):
                ok = succ(f, i)
                fh.write(json.dumps({"run": {"task_id": f, "init_idx": i, "rollout_seed": 7000000 + 100 * f + i,
                                             "scene_seed": 142 + i, "success": ok, "end_reason": "success" if ok else "time_limit",
                                             "steps": 200, "pi05_steps": 20 * esc, "time_limit": True},
                                     "decisions": [{"choice": "escalate"}] * esc + [{"choice": "local"}] * 4}) + "\n")


def test_live_analysis_with_an_offline_scored_baseline(tmp_path):
    fake_live(tmp_path / "post", "p", lambda f, i: i % 5 != 0)
    fake_live(tmp_path / "r1", "r", lambda f, i: i % 4 != 0, esc=2)
    b = tmp_path / "x2"; b.mkdir()
    det = []
    with open(b / "eval_random_X2-results-0.jsonl", "w") as fh:
        for f in range(10):
            for i in range(50):
                rid = f"eval_random_X2/t{f}/i{i}"
                fh.write(json.dumps({"run_id": rid, "run": {"task_id": f, "init_idx": i, "rollout_seed": 7000000 + 100 * f + i,
                                                            "scene_seed": 142 + i},
                                     "decisions": [{"choice": "escalate"}, {"choice": "local"}]}) + "\n")
                det.append({"run_id": rid, "within_limit": i % 3 != 0, "time_s": 40.0 if i == 7 else 10.0, "limit_s": 30.0,
                            "end_reason": "success", "steps": 100, "pi05_steps": 10})
    (tmp_path / "score.json").write_text(json.dumps({"episodes_detail": det}))
    a = Namespace(post=str(tmp_path / "post"), post_tag="p", r1=str(tmp_path / "r1"), r1_tag="r", xvla=str(b),
                  xvla_score=str(tmp_path / "score.json"), decider="cascader_hist", post_name="base1", r1_name="base0",
                  base_name="X2")
    res = DA.cmd_live(a)
    c = res["comparisons"]["base1 - X2 | all 10"]
    assert c["a"] == 400 and c["b_"] == 330 and c["n"] == 500
    u = res["usage"]["X2 | all 10"]
    assert u["success"] == 330 and u["time_limit_endings"] == 10 and abs(u["pi05_share_of_steps"] - 0.1) < 1e-12
    assert abs(u["escalations_per_decision"] - 0.5) < 1e-12
    assert res["usage"]["base0 | all 10"]["escalations_per_decision"] == 2 / 6
    a.r1, a.r1_tag = a.post, a.post_tag
    with pytest.raises(SystemExit):
        DA.cmd_live(a)
