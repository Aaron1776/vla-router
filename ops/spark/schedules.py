"""The scripted escalation baselines of the Spark's evaluation (SPEC §10; the follow-up amendment's items (2)-(4)),
as pure decision rules: `choose(policy, ...)` says escalate or local at one decision point. Standard library only;
used by `evaluate.py`'s EvalRunner (routed episodes, `router` profile, record off, no live time cut).

Every rule escalates only at an offered point (`can_escalate`: at least one segment of π0.5 budget left). A value
given per task is a table {task: value} (JSON keys are strings); a single value applies to every task.
- `random` (a): escalate when the draw u < rate (`rate`, or `rates` per task).
- `step_matched` (d): as `random`, with one rate per task and third of the episode (`third_rates`, {task: [r1, r2,
  r3]}); thirds by the point's step: 0-169, 170-339, 340-519.
- `fixed` (b): fractional spacing 1/u, escalating at decision index i when floor((i+1)u) > floor(iu) (`usage`, or
  `usages` per task; u = 0 never escalates). Round 1's integer form (`spacing`: index % spacing == 0) still runs.
- `early_first` (c): escalate at the first N offered points of every episode (`n`, or `ns` per task).
- `control` (e): escalate at every offered point with step < `until_step` in the listed scenes (`scenes`, [[task,
  init], ...]); never elsewhere.
Random draws: `vlar_ops.plan.unit_uniform(rollout_seed, "eval_random", decision index)`, one stream for `random` and
`step_matched` alike, so escalating when the draw is below the rate gives common random numbers across rates and
baselines; independent of the deciders (no randomness at inference) and of model noise (`seeding.call_seed`).
"""
from __future__ import annotations

import math
from typing import Any, Callable, Mapping, Optional

STREAM = "eval_random"
THIRDS = (170, 340)                 # thirds of the episode by step: [0, 170), [170, 340), [340, 520)
SCRIPTED = ("random", "step_matched", "fixed", "early_first", "control")


def third_of(step: int) -> int:
    return 0 if step < THIRDS[0] else (1 if step < THIRDS[1] else 2)


def fixed_escalates(index: int, usage: float) -> bool:
    """The floor rule: escalate at decision index i when floor((i+1)u) > floor(iu)."""
    if not 0.0 <= usage <= 1.0:
        raise ValueError(f"fixed schedule usage must be in [0, 1], not {usage}")
    return math.floor((index + 1) * usage) > math.floor(index * usage)


def per_task(policy: Mapping[str, Any], one: str, table: str, task: int):
    """The policy's value for a task: `one` if given, else `table`[task]."""
    if one in policy:
        return policy[one]
    t = policy.get(table)
    if t is None:
        raise KeyError(f"policy has neither {one!r} nor {table!r}")
    v = t.get(str(task), t.get(task)) if isinstance(t, Mapping) else None
    if v is None:
        raise KeyError(f"policy {table!r} has no value for task {task}")
    return v


def check(policy: Mapping[str, Any], tasks) -> None:
    """Refuse a policy that lacks a value for one of the planned tasks (before any episode runs)."""
    m = policy["method"]
    for t in tasks:
        if m == "random":
            r = float(per_task(policy, "rate", "rates", t))
            if not 0.0 <= r <= 1.0:
                raise ValueError(f"task {t}: rate must be in [0, 1], not {r}")
        elif m == "step_matched":
            rs = per_task(policy, "_none", "third_rates", t)
            if len(rs) != 3 or not all(0.0 <= float(r) <= 1.0 for r in rs):
                raise ValueError(f"task {t}: third rates must be three numbers in [0, 1], not {rs}")
        elif m == "fixed":
            if "spacing" in policy:
                if int(policy["spacing"]) < 1:
                    raise ValueError("spacing must be at least 1")
            else:
                fixed_escalates(0, float(per_task(policy, "usage", "usages", t)))
        elif m == "early_first":
            if int(per_task(policy, "n", "ns", t)) < 0:
                raise ValueError(f"task {t}: N must be at least 0")
        elif m == "control":
            if int(policy["until_step"]) < 0 or not policy["scenes"]:
                raise ValueError("control needs until_step >= 0 and a scene list")


def choose(policy: Mapping[str, Any], *, task: int, init: int, rollout_seed: int, index: int, step: int,
           can_escalate: bool, escalations_so_far: int,
           uniform: Optional[Callable[[int, str, int], float]] = None) -> tuple[str, Optional[dict]]:
    """("escalate" | "local", extra fields for the decision record) at one decision point."""
    m = policy["method"]
    if m not in SCRIPTED:
        raise ValueError(f"{m!r} is not a scripted baseline ({SCRIPTED})")
    if not can_escalate:
        return "local", None
    if m in ("random", "step_matched"):
        if uniform is None:
            from vlar_ops.plan import unit_uniform as uniform
        u = uniform(rollout_seed, STREAM, index)
        if m == "random":
            rate = float(per_task(policy, "rate", "rates", task))
        else:
            rate = float(per_task(policy, "_none", "third_rates", task)[third_of(step)])
        return ("escalate" if u < rate else "local"), {"u": u}
    if m == "fixed":
        if "spacing" in policy:                                        # round 1's integer spacing
            return ("escalate" if index % int(policy["spacing"]) == 0 else "local"), None
        return ("escalate" if fixed_escalates(index, float(per_task(policy, "usage", "usages", task))) else "local"), None
    if m == "early_first":
        return ("escalate" if escalations_so_far < int(per_task(policy, "n", "ns", task)) else "local"), None
    scenes = {(int(t), int(i)) for t, i in policy["scenes"]}
    return ("escalate" if (task, init) in scenes and step < int(policy["until_step"]) else "local"), None
