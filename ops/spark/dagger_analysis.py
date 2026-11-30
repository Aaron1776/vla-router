"""Stage 6 of the DAgger round (`dagger.py`): exploratory, outside the pre-registered plan. Read-only on every input.

    python dagger_analysis.py live --post DIR --post-tag T --r1 DIR --r1-tag T --xvla DIR --decider D --out FILE
        Live, paired by (task, initial state), every method on the evaluation seeds: the retrained decider's live
        success (`--post`: folder holding eval_decider_<post-tag>_f<f>/) against the same decider's round 1 live
        success (`--r1`: eval_decider_<r1-tag>_f<f>/) and against X-VLA alone's success within the time limit
        (`--xvla`: the xvla_only folder with its score.json from score_eval.py). The same tests as round 1's paired
        analysis: exact two-sided McNemar on the discordant pairs, a 95% percentile interval from 2,000 resamples of
        the 50 initial states within each task (the same indices for both arms), and an exact sign-flip test on the
        per-task differences; over the ten tasks, the eight without tasks 4 and 8, and tasks 4 and 8. Plus usage
        (π0.5 share of steps, escalations per decision point, time-limit endings). Refuses unless every pair has one
        rollout seed and one scene seed across the arms.
    python dagger_analysis.py offline --with DIR --without DIR --r1 DIR --decider D --out FILE [--resamples 1000]
        Training outputs (`python -m vlar_train ... --out`): `--with` trained on Phase 1 plus DAgger points,
        `--without` on Phase 1 alone, `--r1` the round 1 cross-validation. (1) Reproduction: `--without` against
        `--r1`, fold by fold (λ, stopping epochs, test predictions). (2) The registered metric (`vlar_train.benefit`:
        gain at 10% and 20%, gain and rate at λ, excess over random, step-stratified failure AUROC) on the
        registered held-out labels: each fold's Phase 1 test-task points, the rows round 1 was scored on, for
        `--with` and for `--r1`, and their difference with the same whole-episode resamples (the registered seeds),
        pooled as the registered analysis pools. (3) The same metrics for `--with` on the test task's DAgger points
        alone (on-policy states; descriptive).
"""
from __future__ import annotations

import argparse
import glob
import itertools
import json
import math
from pathlib import Path

import numpy as np

SETS = (("all 10", list(range(10))), ("8 (no 4, 8)", [0, 1, 2, 3, 5, 6, 7, 9]), ("tasks 4 and 8", [4, 8]))


# ---------------------------------------------------------------- tests (as round 1's paired analysis)

def mcnemar(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(0, min(b, c) + 1)) / 2 ** n)


def signflip(d) -> float:
    d = np.asarray(d, float)
    obs, cnt, tot = abs(d.mean()), 0, 0
    for s in itertools.product((1, -1), repeat=len(d)):
        tot += 1
        cnt += abs((d * np.array(s)).mean()) >= obs - 1e-12
    return cnt / tot


def compare(A: dict, B: dict, tasks, seed: int, resamples: int = 2000) -> dict:
    a = np.array([[A[(t, i)] for i in range(50)] for t in tasks], float)
    b = np.array([[B[(t, i)] for i in range(50)] for t in tasks], float)
    bb, cc = int(((a == 1) & (b == 0)).sum()), int(((a == 0) & (b == 1)).sum())
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(resamples):
        idx = rng.integers(0, 50, size=(len(tasks), 50))
        diffs.append((np.take_along_axis(a, idx, 1) - np.take_along_axis(b, idx, 1)).mean())
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    pt = (a - b).mean(axis=1)
    return {"n": int(a.size), "a": int(a.sum()), "b_": int(b.sum()), "b": bb, "c": cc, "mcnemar_p": mcnemar(bb, cc),
            "diff": float((a - b).mean()), "ci": [float(lo), float(hi)], "signflip_p": signflip(pt),
            "per_task_diff": [round(float(x), 2) for x in pt]}


# ---------------------------------------------------------------- live

def result_lines(d: str | Path) -> list[dict]:
    return [json.loads(line) for f in sorted(glob.glob(str(Path(d) / "*-results-*.jsonl"))) for line in open(f)]


def decider_rows(root: str | Path, tag: str, folds=range(10)) -> dict:
    rows = {}
    for f in folds:
        for x in result_lines(Path(root) / f"eval_decider_{tag}_f{f}"):
            r = x["run"]
            k = (int(r["task_id"]), int(r["init_idx"]))
            if k in rows or k[0] != f:
                raise SystemExit(f"{tag} fold {f}: pair {k} twice or on another task")
            rows[k] = {"seed": int(r["rollout_seed"]), "scene": int(r["scene_seed"]), "success": bool(r["success"]),
                       "end": r["end_reason"], "steps": int(r["steps"]), "pi05_steps": int(r["pi05_steps"] or 0),
                       "esc": sum(c["choice"] == "escalate" for c in x["decisions"]), "dec": len(x["decisions"]),
                       "time_limit": bool(r.get("time_limit"))}
    return rows


def xvla_rows(d: str | Path, score: str | Path | None = None) -> dict:
    """A run scored offline (`score_eval.py`: X-VLA alone, a scripted baseline): success within the time limit, and
    the usage columns. An episode whose clock passed its limit counts as a time-limit ending (`end` "time_limit"),
    the counterpart of a live cut; it ran on uncut."""
    sc = json.loads(Path(score or Path(d) / "score.json").read_text())
    det = {r["run_id"]: r for r in sc["episodes_detail"]}
    rows = {}
    for x in result_lines(d):
        r = x["run"]
        k = (int(r["task_id"]), int(r["init_idx"]))
        e = det[x["run_id"]]
        decs = x.get("decisions") or []
        rows[k] = {"seed": int(r["rollout_seed"]), "scene": int(r["scene_seed"]), "success": bool(e["within_limit"]),
                   "end": "time_limit" if float(e["time_s"]) > float(e["limit_s"]) else e["end_reason"],
                   "steps": int(e["steps"]), "pi05_steps": int(e.get("pi05_steps") or 0),
                   "esc": sum(c.get("choice") == "escalate" for c in decs), "dec": len(decs)}
    return rows


def usage(rows: dict, tasks) -> dict:
    v = [rows[(t, i)] for t in tasks for i in range(50)]
    return {"success": sum(x["success"] for x in v), "episodes": len(v),
            "pi05_share_of_steps": sum(x["pi05_steps"] for x in v) / max(1, sum(x["steps"] for x in v)),
            "escalations_per_decision": sum(x["esc"] for x in v) / max(1, sum(x["dec"] for x in v)),
            "time_limit_endings": sum(x["end"] == "time_limit" for x in v)}


def cmd_live(a) -> dict:
    post = decider_rows(a.post, a.post_tag)
    r1 = decider_rows(a.r1, a.r1_tag)
    xv = xvla_rows(a.xvla, a.xvla_score)
    PN, RN, BN = a.post_name, a.r1_name, a.base_name
    keys = sorted(post)
    if not (set(keys) == set(r1) == set(xv)) or len(keys) != 500:
        raise SystemExit(f"pairs: post {len(post)}, round 1 {len(r1)}, X-VLA {len(xv)}; all must be the same 500")
    bad = [k for k in keys if len({post[k]["seed"], r1[k]["seed"], xv[k]["seed"]}) != 1
           or len({post[k]["scene"], r1[k]["scene"], xv[k]["scene"]}) != 1]
    if bad:
        raise SystemExit(f"{len(bad)} pairs differ in rollout or scene seed, e.g. {bad[0]}")
    if not all(post[k]["time_limit"] and r1[k]["time_limit"] for k in keys):
        raise SystemExit("every decider episode must have run with the live time limit")
    if a.post == a.r1 and a.post_tag == a.r1_tag:
        raise SystemExit("the two decider arms are the same run")
    S = lambda rows: {k: v["success"] for k, v in rows.items()}  # noqa: E731
    res = {"decider": a.decider, "post_tag": a.post_tag, "r1_tag": a.r1_tag, "pairs": len(keys),
           "seed_check": "one rollout seed and one scene seed per pair across the three arms", "comparisons": {},
           "usage": {}}
    lines = [f"DAgger round, live (exploratory): {PN} ({a.post_tag}) against {RN} ({a.r1_tag}) and {BN} ({a.xvla})",
             "A minus B | tasks | n | A succ | B succ | b (A only) | c (B only) | McNemar p | diff [95% CI] | sign-flip p | per-task diff"]
    for i, (la, A, lb, B) in enumerate(((PN, S(post), RN, S(r1)), (PN, S(post), BN, S(xv)), (RN, S(r1), BN, S(xv)))):
        for j, (sn, ts) in enumerate(SETS):
            r = compare(A, B, ts, 20261129 + 100 * i + j)
            res["comparisons"][f"{la} - {lb} | {sn}"] = r
            lines.append(f"{la} - {lb} | {sn} | {r['n']} | {r['a']} | {r['b_']} | {r['b']} | {r['c']} | "
                         f"{r['mcnemar_p']:.4g} | {r['diff']:+.3f} [{r['ci'][0]:+.3f}, {r['ci'][1]:+.3f}] | "
                         f"{r['signflip_p']:.4g} | {r['per_task_diff']}")
    lines.append("usage | tasks | success | π0.5 share of steps | escalations per decision | time-limit endings "
                 "(offline-scored arm: episodes past the limit)")
    for name, rows in ((PN, post), (RN, r1), (BN, xv)):
        for sn, ts in SETS:
            u = usage(rows, ts)
            res["usage"][f"{name} | {sn}"] = u
            lines.append(f"{name} | {sn} | {u['success']}/{u['episodes']} | {u['pi05_share_of_steps']:.3f} | "
                         f"{u['escalations_per_decision']:.3f} | {u['time_limit_endings']}")
    lines.append("bootstrap: 2000 resamples of the 50 initial states within each task, the same indices for both "
                 "arms; sign-flip: exact over all sign patterns of the per-task differences, two-sided on |mean|.")
    res["text"] = lines
    return res


# ---------------------------------------------------------------- offline

def _npz(d: Path) -> dict:
    z = np.load(d / "test_predictions.npz")
    return {k: z[k] for k in z.files}


def reproduction(without: Path, r1: Path, decider: str, folds=range(10)) -> dict:
    out = {"folds": {}, "identical": True}
    for f in folds:
        a, b = without / f"fold{f}" / decider, r1 / f"fold{f}" / decider
        ra, rb = json.loads((a / "result.json").read_text()), json.loads((b / "result.json").read_text())
        pa, pb = _npz(a), _npz(b)
        same_rows = all(np.array_equal(pa[k], pb[k]) for k in ("snapshot_id", "y", "mask", "weight"))
        diff = float(np.max(np.abs(pa["p"] - pb["p"]))) if same_rows and pa["p"].size else None
        row = {"lambda": [ra["lambda"]["lambda"], rb["lambda"]["lambda"]],
               "best_epochs": [ra["training_seeds"]["best_epochs"], rb["training_seeds"]["best_epochs"]],
               "same_test_rows": same_rows, "max_abs_prediction_difference": diff}
        row["identical"] = bool(same_rows and diff == 0.0 and row["lambda"][0] == row["lambda"][1]
                                and row["best_epochs"][0] == row["best_epochs"][1])
        out["identical"] &= row["identical"]
        out["folds"][str(f)] = row
    return out


def _task(p: dict, lam: float, rows: np.ndarray, task: int) -> dict:
    """`vlar_train.benefit.load_task`'s dictionary for one variant's chosen rows (labels for branches 1 and 2)."""
    usable = rows & (p["mask"][:, 0] > 0) & (p["mask"][:, 1] > 0)
    sid = [str(s) for s in p["snapshot_id"][usable]]
    return {"task": task, "n": int(usable.sum()), "snapshot_id": sid,
            "step": np.array([10 * int(s.rsplit("/dp", 1)[1]) for s in sid]),
            "w": np.asarray(p["weight"], float)[usable], "episode": np.asarray(p["episode"])[usable],
            "y0": np.asarray(p["y"], float)[usable, 0], "y1": np.asarray(p["y"], float)[usable, 1],
            "p": np.asarray(p["p"], float)[usable], "lam": lam}


def benefit_compare(with_: Path, r1: Path, decider: str, *, resamples: int, folds=range(10)) -> dict:
    """The registered metric for `with_` and `r1` on each fold's registered held-out rows (round 1's test rows),
    the same resampled episodes for both (the registered per-task seeds), pooled as the registered analysis pools."""
    from vlar_train import benefit as BN
    from vlar_train.train import seed_for
    M = BN.METRICS
    point = np.full((len(folds), 2, len(M)), np.nan)
    boot = np.full((resamples, len(folds), 2, len(M)), np.nan)
    per_task, dag = [], np.full((len(folds), len(M)), np.nan)
    for a, f in enumerate(folds):
        pw, pr = _npz(with_ / f"fold{f}" / decider), _npz(r1 / f"fold{f}" / decider)
        lw = float(json.loads((with_ / f"fold{f}" / decider / "result.json").read_text())["lambda"]["lambda"])
        lr = float(json.loads((r1 / f"fold{f}" / decider / "result.json").read_text())["lambda"]["lambda"])
        idx = {str(s): k for k, s in enumerate(pw["snapshot_id"])}
        reg = [str(s) for s in pr["snapshot_id"]]
        missing = [s for s in reg if s not in idx]
        if missing:
            raise SystemExit(f"fold {f}: {len(missing)} registered test rows are not in the retrained test rows")
        order = np.array([idx[s] for s in reg], dtype=int)
        pw_reg = {k: v[order] for k, v in pw.items() if k not in ("p_constant",)}
        for k in ("y", "mask", "weight", "episode"):
            if not np.array_equal(pw_reg[k], pr[k]):
                raise SystemExit(f"fold {f}: the registered test rows' {k} differ between the two trainings")
        tw = _task(pw_reg, lw, np.ones(len(reg), bool), f)
        tr = _task(pr, lr, np.ones(len(reg), bool), f)
        t = {**tr, "p": {"with": tw["p"], "r1": tr["p"]}, "lambda": {"with": lw, "r1": lr}}
        pre = BN.prepare(t, ("with", "r1"))
        counts = BN.resample_counts(t["episode"], seed_for(f, BN.SEED_LABEL, BN.SEED_BASE), resamples)
        for b, v in enumerate(("with", "r1")):
            point[a, b] = BN.task_metrics(pre, v)
            for k in range(resamples):
                boot[k, a, b] = BN.task_metrics(pre, v, counts[k])
        rest = np.array([str(s).startswith("dagger_") for s in pw["snapshot_id"]])
        nd = 0
        if rest.any():
            td = _task(pw, lw, rest, f)
            nd = td["n"]
            if nd:
                tdd = {**td, "p": {"with": td["p"]}, "lambda": {"with": lw}}
                dag[a] = BN.task_metrics(BN.prepare(tdd, ("with",)), "with")
        per_task.append({"task": int(f), "registered_points": t["n"], "dagger_points": int(nd),
                         "lambda": {"with": lw, "r1": lr},
                         "with": dict(zip(M, map(float, point[a, 0]))), "r1": dict(zip(M, map(float, point[a, 1])))})
    pooled, pb = BN._mean(point, 0), BN._mean(boot, 1)
    res = {"metrics": list(M), "resamples": resamples, "seed_label": BN.SEED_LABEL, "per_task": per_task,
           "pooled": {}, "with_minus_r1": {}}
    for b, v in enumerate(("with", "r1")):
        res["pooled"][v] = {m: {"value": float(pooled[b, j]), "ci95": BN._interval(pb[:, b, j])} for j, m in enumerate(M)}
    for j, m in enumerate(M):
        res["with_minus_r1"][m] = {"value": float(pooled[0, j] - pooled[1, j]), "ci95": BN._interval(pb[:, 0, j] - pb[:, 1, j])}
    res["dagger_points_with"] = {m: float(v) for m, v in zip(M, BN._mean(dag, 0))}
    return res


def cmd_offline(a) -> dict:
    res = {"decider": a.decider}
    if a.without:
        res["reproduction"] = reproduction(Path(a.without), Path(a.r1), a.decider)
    res["benefit"] = benefit_compare(Path(getattr(a, "with")), Path(a.r1), a.decider, resamples=int(a.resamples))
    lines = [f"DAgger round, offline: {a.decider}, retrained with the DAgger points against round 1"]
    if "reproduction" in res:
        lines.append(f"retrained without the DAgger points reproduces round 1 in every fold: {res['reproduction']['identical']}")
    lines.append("metric | with DAgger [95%] | round 1 [95%] | with minus round 1 [95%]   (registered held-out rows)")
    fmt = lambda c: "n/a" if c is None else f"[{c[0]:+.4f}, {c[1]:+.4f}]"  # noqa: E731
    for m in res["benefit"]["metrics"]:
        w, r, d = res["benefit"]["pooled"]["with"][m], res["benefit"]["pooled"]["r1"][m], res["benefit"]["with_minus_r1"][m]
        lines.append(f"{m} | {w['value']:+.4f} {fmt(w['ci95'])} | {r['value']:+.4f} {fmt(r['ci95'])} | "
                     f"{d['value']:+.4f} {fmt(d['ci95'])}")
    lines.append("with DAgger, on the test task's DAgger points only (descriptive): " +
                 ", ".join(f"{m} {v:+.4f}" for m, v in res["benefit"]["dagger_points_with"].items()))
    res["text"] = lines
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    lv = sub.add_parser("live")
    for k in ("--post", "--post-tag", "--r1", "--r1-tag", "--xvla", "--decider", "--out"):
        lv.add_argument(k, required=True)
    lv.add_argument("--xvla-score", default=None, help="the offline-scored arm's score file (default <xvla>/score.json)")
    lv.add_argument("--post-name", default="post"); lv.add_argument("--r1-name", default="round1")
    lv.add_argument("--base-name", default="xvla_within")
    of = sub.add_parser("offline")
    of.add_argument("--with", required=True); of.add_argument("--without", default=None)
    of.add_argument("--r1", required=True); of.add_argument("--decider", required=True); of.add_argument("--out", required=True)
    of.add_argument("--resamples", type=int, default=1000)
    a = ap.parse_args()
    res = cmd_live(a) if a.cmd == "live" else cmd_offline(a)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1, default=float))
    Path(a.out).with_suffix(".txt").write_text("\n".join(res["text"]) + "\n")
    print("\n".join(res["text"]))


if __name__ == "__main__":
    main()
