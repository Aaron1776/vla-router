"""ops/spark/evalloop.py (the evaluation loop's helpers, step 690): the job list's rules, the gate log's per-job window,
and the comparison of two output folders. The job and gate parts need only the standard library; the comparison of
record tables needs pyarrow (skipped without it)."""
import importlib.util
import json
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location("evalloop", Path(__file__).parents[1] / "ops" / "spark" / "evalloop.py")
L = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(L)


def jl(*jobs):
    return [json.dumps(j) for j in jobs]


def test_jobs_give_evaluate_py_phases_in_order():
    rows = L.parse_jobs(jl({"method": "decider", "tag": "router_f0", "args": "--decider-dir /t/fold0/router --tasks 0 --inits 0-49 --min-members 5"},
                           {"method": "pi05_only", "tag": "", "args": ""},
                           {"method": "random", "tag": "r10", "args": "--rate 0.1"}) + ["", "# a comment"])
    assert [r[0] for r in rows] == ["eval_decider_router_f0", "eval_pi05_only", "eval_random_r10"]
    assert rows[0][3].startswith("--decider-dir")


@pytest.mark.parametrize("job,msg", [
    ({"method": "magic"}, "not one of"),
    ({"method": "fixed", "tag": "a-b"}, "letters, digits"),
    ({"method": "decider", "tag": "x", "args": "--tasks 0"}, "--decider-dir"),
    ({"method": "decider", "tag": "x", "args": "--decider-dir /d --min-members 1"}, "below 5"),
    ({"method": "decider", "tag": "x", "args": "--decider-dir /d --min-members"}, "below 5"),
])
def test_bad_jobs_are_refused(job, msg):
    with pytest.raises(ValueError, match=msg):
        L.parse_jobs(jl(job))


def test_duplicate_phases_and_empty_lists_are_refused():
    with pytest.raises(ValueError, match="twice"):
        L.parse_jobs(jl({"method": "pi05_only"}, {"method": "pi05_only", "tag": ""}))
    with pytest.raises(ValueError, match="no jobs"):
        L.parse_jobs(["", "# nothing"])


def test_split_gate_keeps_one_job_window(tmp_path):
    log = tmp_path / "gate.jsonl"
    log.write_text("".join(json.dumps({"seq": k, "t_arrive": t, "actions_sha256": f"h{k}"}) + "\n"
                           for k, t in enumerate([10.0, 20.0, 20.5, 30.0, 41.0])))
    got = [json.loads(x)["seq"] for x in L.split_gate(log, 20.0, 30.0)]
    assert got == [1, 2, 3]
    assert L.split_gate(log, 50.0, 60.0) == []


def write_job(d: Path, phase: str, job: str, success=True, gate=("a", "b"), steps=(1, 2), commit="aaaaaaa", seconds=1.0):
    pq = pytest.importorskip("pyarrow.parquet")
    pa = pytest.importorskip("pyarrow")
    d.mkdir(parents=True, exist_ok=True)
    line = {"job_id": job, "run_id": f"{phase}/t0/i0", "setup_count": 2,
            "run": {"run_id": f"{phase}/t0/i0", "success": success, "steps": 200},
            "policy": {"method": "decider"}, "decisions": [{"index": 0, "choice": "local"}], "calibration_hash": "b8",
            "image_digests": {"platform": "linux/aarch64"}, "servers": {"pi05": {"max_batch": 4}},
            "pi05_gate": {"mode": "gate", "max_in_flight": 1}, "seconds": {"episode": seconds},
            "platform": {"repo_commit": commit}}
    (d / f"{phase}-results-0.jsonl").write_text(json.dumps(line) + "\n")
    rec = d / "records" / phase / job / "records"
    rec.mkdir(parents=True, exist_ok=True)
    for t in ("runs", "events", "steps"):
        pq.write_table(pa.table({"step": list(steps)}), rec / f"{t}.parquet")
    (d / "gate.jsonl").write_text("".join(json.dumps({"actions_sha256": h, "t_arrive": 1.0}) + "\n" for h in gate))


def test_compare_ignores_timing_and_commit_but_not_records(tmp_path):
    write_job(tmp_path / "a", "eval_decider_x", "j1", commit="aaaaaaa", seconds=1.0)
    write_job(tmp_path / "b", "eval_decider_x", "j1", commit="bbbbbbb", seconds=9.0, gate=("b", "a"))
    rep = L.compare(tmp_path / "a", tmp_path / "b")
    assert rep["equal"] and rep["gate_requests"] == [2, 2] and rep["commits"] == ["aaaaaaa", "bbbbbbb"]
    write_job(tmp_path / "c", "eval_decider_x", "j1", steps=(1, 3))
    assert {"job": "j1", "table": "runs"} in L.compare(tmp_path / "a", tmp_path / "c")["differences"]
    write_job(tmp_path / "e", "eval_decider_x", "j1", success=False)
    assert {"job": "j1", "field": "run"} in L.compare(tmp_path / "a", tmp_path / "e")["differences"]
    write_job(tmp_path / "f", "eval_decider_x", "j1", gate=("a", "c"))
    assert not L.compare(tmp_path / "a", tmp_path / "f")["equal"]
