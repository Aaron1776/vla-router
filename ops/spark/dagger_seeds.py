"""Training-seed replicates for the DAgger round's offline comparison (exploratory; CPU only).

The registered interval of a contrast holds the trained models fixed, so it leaves out training-seed variation. This
retrains one decider with and without the DAgger points under other seed bases (`vlar_train.train.member_seeds`'s
`base`; base 0 is the registered run), every fold as `python -m vlar_train` does, and compares each pair on the
registered held-out rows with `dagger_analysis.benefit_compare`. The spread of the with-minus-without differences
across bases is the training-seed noise the registered interval does not show.

    python dagger_seeds.py --records-with VIEW --records-without VIEW1 --label-map P1 ... --dagger-map D ...
        --inclusion F --decider cascader_hist --bases 1-4 --out DIR
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--records-with", required=True); ap.add_argument("--records-without", required=True)
    ap.add_argument("--label-map", nargs="+", required=True); ap.add_argument("--dagger-map", nargs="+", required=True)
    ap.add_argument("--inclusion", required=True); ap.add_argument("--decider", required=True)
    ap.add_argument("--bases", default="1-4"); ap.add_argument("--out", required=True)
    ap.add_argument("--resamples", type=int, default=200)
    a = ap.parse_args()
    from vlar_train import run as RUN
    from vlar_train import train as T
    from vlar_train import variants as V
    from vlar_train.data import from_records
    import dagger_analysis as DA
    V.install()
    lo, _, hi = a.bases.partition("-")
    bases = list(range(int(lo), int(hi or lo) + 1))
    sets = {"with": from_records(a.records_with, list(a.label_map) + list(a.dagger_map), history=V.HISTORY, inclusion=a.inclusion),
            "without": from_records(a.records_without, a.label_map, history=V.HISTORY, inclusion=a.inclusion)}
    orig = T.member_seeds
    out = Path(a.out); rows = []
    for k in bases:
        RUN.member_seeds = lambda i, name, n, base=0, _k=k: orig(i, name, n, base=_k)   # noqa: E731
        for v, ps in sets.items():
            d = out / f"base{k}" / v
            if not (d / "summary.json").exists():
                RUN.run_cv(ps, deciders=[a.decider], out=d)
        res = DA.benefit_compare(out / f"base{k}" / "with", out / f"base{k}" / "without", a.decider, resamples=a.resamples)
        row = {"base": k, **{m: res["with_minus_r1"][m]["value"] for m in res["metrics"]}}
        rows.append(row)
        print(json.dumps(row), flush=True)
    RUN.member_seeds = orig
    summary = {"decider": a.decider, "bases": bases, "rows": rows,
               "mean": {m: float(np.mean([r[m] for r in rows])) for m in rows[0] if m != "base"},
               "sd": {m: float(np.std([r[m] for r in rows], ddof=1)) if len(rows) > 1 else None for m in rows[0] if m != "base"}}
    (out / "seeds.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({"mean": summary["mean"], "sd": summary["sd"]}))


if __name__ == "__main__":
    main()
