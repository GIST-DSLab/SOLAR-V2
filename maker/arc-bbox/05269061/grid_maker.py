"""
ARC Task: 05269061 (RE-ARC) — LLM-generated grid_maker
"""
from __future__ import annotations

import inspect

import sys
import random
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from numpy.typing import NDArray

SOLAR_ROOT = Path(__file__).resolve().parents[3]
if str(SOLAR_ROOT) not in sys.path:
    sys.path.insert(0, str(SOLAR_ROOT))

REARC_ROOT = SOLAR_ROOT / "re-arc"
_rs = str(REARC_ROOT)
while _rs in sys.path:
    sys.path.remove(_rs)
sys.path.insert(0, _rs)

from maker.base_grid_maker import BaseGridMaker

import importlib
for _m in ["utils", "dsl", "generators"]:
    if _m in sys.modules:
        del sys.modules[_m]
from utils import *  # noqa: F401,F403  (unifint, choice, sample, etc.)
from dsl import *    # noqa: F401,F403

# ── LLM-generated: sample_colors / generate / derive_operations ───────────────
import random
import numpy as np

VARIANTS = [
    {"mode": "diag", "mirror": False},
    {"mode": "diag", "mirror": True},
    {"mode": "rows", "mirror": False},
]


def _unifint(lb, ub, bounds):
    a, b = bounds
    if b <= a:
        return a
    x = random.uniform(lb, ub)
    return int(min(max(a, round(a + (b - a) * x)), b))


def sample_colors(num_examples=None) -> dict:
    # background is hardcoded 0; line colours are per-instance and the rule does not
    # depend on them. Only the structural family (anti-diag / diag / rows) is planned.
    n_ex = num_examples if num_examples else 3
    if n_ex >= len(VARIANTS):
        ex = [dict(v) for v in VARIANTS]
        ex += [dict(random.choice(VARIANTS)) for _ in range(n_ex - len(VARIANTS))]
        random.shuffle(ex)
    else:
        ex = [dict(v) for v in random.sample(VARIANTS, n_ex)]
    plan = ex + [dict(random.choice(ex))]
    return {"instance_plan": plan}


def generate(diff_lb, diff_ub, max_h, max_w, mode=None, mirror=None) -> dict:
    if mode is None or mirror is None:
        v = random.choice(VARIANTS)
        mode, mirror = v["mode"], v["mirror"]
    colopts = list(range(1, 10))
    d = _unifint(diff_lb, diff_ub, (2, max(2, min(30, max_h, max_w))))
    go = np.zeros((d, d), dtype=int)
    gi = np.zeros((d, d), dtype=int)
    if mode == "diag":
        num = _unifint(diff_lb, diff_ub, (2, min(2 * d - 2, 9)))
        cols = [random.choice(colopts) for _ in range(num)]
        keeps = [random.choice(list(range(j, 2 * d - 1, num))) for j in range(num)]
        for k in range(2 * d - 1):
            col = cols[k % num]
            for r in range(d):
                c = k - r
                if 0 <= c < d:
                    go[r, c] = col
                    if keeps[k % num] == k:
                        gi[r, c] = col
    else:
        num = _unifint(diff_lb, diff_ub, (2, min(d, 9)))
        cols = [random.choice(colopts) for _ in range(num)]
        keeps = [random.choice(list(range(j, d, num))) for j in range(num)]
        for k in range(d):
            col = cols[k % num]
            go[k, :] = col
            if keeps[k % num] == k:
                gi[k, :] = col
    if mirror:
        gi = gi[:, ::-1]
        go = go[:, ::-1]
    return {"input": gi.tolist(), "output": go.tolist()}


def _line_index(fam, r, c, h, w):
    if fam == "rows":
        return r
    if fam == "anti":
        return r + c
    return r + (w - 1 - c)


def _analyse(I):
    """Find the line family whose lines are each uniform, and the period
    (= number of drawn lines, exactly one per residue class)."""
    h, w = I.shape
    for fam in ("anti", "diag", "rows"):
        lines = {}
        ok = True
        for r in range(h):
            for c in range(w):
                k = _line_index(fam, r, c, h, w)
                lines.setdefault(k, set()).add(int(I[r, c]))
        drawn = {}
        for k, vals in lines.items():
            if vals == {0}:
                continue
            if len(vals) != 1:
                ok = False
                break
            drawn[k] = vals.pop()
        if not ok or not drawn:
            continue
        n = len(drawn)
        res = {}
        for k, v in drawn.items():
            if k % n in res:
                ok = False
                break
            res[k % n] = v
        if ok and len(res) == n:
            return fam, n, res
    return None


def derive_operations(I, O, examples=None):
    I = np.asarray(I, dtype=int)
    h, w = I.shape
    ops, sels = [], []
    info = _analyse(I)
    if info is not None:
        fam, n, res = info
        g = I.copy()
        # Shifting the whole visible pattern by one period n along rows or columns maps
        # every drawn line onto a line of the same residue class -> same colour.
        shifts = []
        if n < w:
            shifts.append(([0, 0, h - 1, w - 1 - n], (0, n)))   # copy right by n
            shifts.append(([0, n, h - 1, w - 1 - n], (0, 0)))   # copy left by n
        if n < h:
            shifts.append(([0, 0, h - 1 - n, w - 1], (n, 0)))   # copy down by n
            shifts.append(([n, 0, h - 1 - n, w - 1], (0, 0)))   # copy up by n
        changed = True
        while changed:
            changed = False
            for src, (pr, pc) in shifts:
                r0, c0, hh, ww = src
                clip = g[r0:r0 + hh + 1, c0:c0 + ww + 1].copy()
                ng = g.copy()
                region = ng[pr:pr + hh + 1, pc:pc + ww + 1]
                mask = clip != 0
                region[mask] = clip[mask]
                if not np.array_equal(ng, g):
                    ops.append(29); sels.append(list(src))       # CopyO the current pattern (full rect)
                    ops.append(30); sels.append([pr, pc, 0, 0])  # Paste it one period over
                    g = ng
                    changed = True
        # cells the period shifts could not reach: paint with their residue-class colour
        for r in range(h):
            for c in range(w):
                if g[r, c] == 0:
                    col = res[_line_index(fam, r, c, h, w) % n]
                    ops.append(col); sels.append([r, c, 0, 0])
                    g[r, c] = col
    ops.append(34); sels.append([0, 0, h - 1, w - 1])
    return ops, sels


# ── GridMaker ─────────────────────────────────────────────────────────────────

class GridMaker(BaseGridMaker):

    def parse(self, **kwargs) -> List[Tuple[
        List[NDArray], List[NDArray],
        List[NDArray], List[NDArray],
        Dict[str, Any],
    ]]:
        num_samples  = kwargs.get("num_samples", 1)
        num_examples = kwargs.get("num_examples", 3)
        max_h, max_w = kwargs.get("max_grid_dim", [30, 30])
        dataset = []

        for _sn in range(num_samples):
            # Episode-level retry: if 10 attempts at some instance all fail, that's
            # transient (bad luck with the generator's randomness) — retry the WHOLE
            # episode from scratch (fresh colors/instance plan) up to 5 times, rather
            # than silently continuing with a partial episode (fewer examples than
            # requested, or a missing test instance with operations=[]/selections=[]
            # quietly appended as if it were a normal sample).
            for _episode_attempt in range(5):
                pr_in:  List[NDArray] = []
                pr_out: List[NDArray] = []
                ex_in:  List[NDArray] = []
                ex_out: List[NDArray] = []
                ops:  List[int]       = []
                sels: List[List[int]] = []

                # sample color roles once per episode → consistent across all instances
                # sample_colors() may optionally accept num_examples (to pre-plan
                # per-instance categories) — call it either way for compatibility
                # with grid_makers generated before this parameter existed.
                if "num_examples" in inspect.signature(sample_colors).parameters:
                    colors = sample_colors(num_examples=num_examples)
                else:
                    colors = sample_colors()

                # Plans are consumed by INDEX, not mutated: retries for instance j
                # must receive the same variant. category_plan is retained as a
                # backwards-compatible single-key form; new makers use kwargs dict entries.
                category_plan = colors.pop("category_plan", None) if isinstance(colors, dict) else None
                instance_plan = colors.pop("instance_plan", None) if isinstance(colors, dict) else None
                if category_plan is not None and instance_plan is not None:
                    raise ValueError(
                        "sample_colors must return only one of category_plan/instance_plan"
                    )
                if category_plan is not None and len(category_plan) != num_examples + 1:
                    # A wrong plan length is a deterministic bug in sample_colors(),
                    # not bad luck — retrying the episode won't fix it. Fail loudly
                    # instead of clamping the index and silently reusing an entry.
                    raise ValueError(
                        f"category_plan length {len(category_plan)} != "
                        f"num_examples+1 ({num_examples + 1}) for task 05269061"
                    )
                if instance_plan is not None:
                    if len(instance_plan) != num_examples + 1:
                        raise ValueError(
                            f"instance_plan length {len(instance_plan)} != "
                            f"num_examples+1 ({num_examples + 1}) for task 05269061"
                        )
                    if any(not isinstance(entry, dict) for entry in instance_plan):
                        raise ValueError("every instance_plan entry must be a kwargs dict")
                    if instance_plan[-1] not in instance_plan[:-1]:
                        raise ValueError(
                            "instance_plan test variant must appear among the examples"
                        )

                try:
                    j = 0
                    while j < num_examples + 1:
                        ok = False
                        for _ in range(10):
                            try:
                                call_kwargs = dict(colors)
                                if instance_plan is not None:
                                    call_kwargs.update(instance_plan[j])
                                elif category_plan is not None:
                                    call_kwargs["category"] = category_plan[j]
                                r = generate(
                                    random.uniform(0.2, 0.5),
                                    random.uniform(0.5, 0.8),
                                    max_h, max_w,
                                    **call_kwargs,
                                )
                                I = np.array(r["input"],  dtype=np.uint8)
                                O = np.array(r["output"], dtype=np.uint8)
                                # enforce max_grid_dim — skip oversized grids
                                if I.shape[0] > max_h or I.shape[1] > max_w:
                                    continue
                                if O.shape[0] > max_h or O.shape[1] > max_w:
                                    continue
                                ok = True
                                break
                            except (IndexError, ValueError, KeyError):
                                continue
                        if not ok:
                            raise RuntimeError(
                                f"Failed to generate instance {j} after 10 attempts "
                                f"for task 05269061"
                            )
                        if j == num_examples:
                            pr_in.append(I)
                            pr_out.append(O)
                            ops, sels = derive_operations(I, O)
                        else:
                            ex_in.append(I)
                            ex_out.append(O)
                        j += 1
                    break  # episode complete
                except RuntimeError:
                    continue
            else:
                raise RuntimeError(
                    f"Failed to build a complete episode for task 05269061 "
                    f"after 5 attempts"
                )

            dataset.append((ex_in, ex_out, pr_in, pr_out, {
                "id":         f"05269061-rearc-llm_{_sn + 1}",
                "concept":    "RE-ARC LLM",
                "operations": ops,
                "selections": sels,
            }))

        return dataset
