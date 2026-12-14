"""
ARC Task: 1b60fb0c (RE-ARC) — LLM-generated grid_maker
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
from collections import Counter
import numpy as np


def _unifint(diff_lb, diff_ub, bounds):
    a, b = bounds
    d = random.uniform(diff_lb, diff_ub)
    return min(max(a, round(a + (b - a) * d)), b)


def sample_colors(num_examples=None) -> dict:
    cols = [c for c in range(10) if c != 2]
    bgc, objc = random.sample(cols, 2)
    return {"bgc": bgc, "objc": objc}


def generate(diff_lb, diff_ub, max_h, max_w, bgc, objc, **kw) -> dict:
    h = _unifint(diff_lb, diff_ub, (10, max(10, min(30, max_h))))
    w = _unifint(diff_lb, diff_ub, (10, max(10, min(30, max_w))))
    odh = _unifint(diff_lb, diff_ub, (2, min(h, w) // 2))
    loci = random.randint(0, h - 2 * odh)
    locj = random.randint(0, w - 2 * odh)
    ncellsd = _unifint(diff_lb, diff_ub, (0, odh ** 2 // 2))
    ncells = random.choice((ncellsd, odh ** 2 - ncellsd))
    ncells = min(max(1, ncells), odh ** 2 - 1)
    allc = [(i, j) for i in range(odh) for j in range(odh)]
    cells = random.sample(allc, ncells)
    g = np.full((odh, odh), bgc, dtype=int)
    for (i, j) in cells:
        g[i, j] = objc
    gs = [g]
    for _ in range(3):
        gs.append(np.rot90(gs[-1], -1))
    offs = [(0, 0), (0, odh), (odh, odh), (odh, 0)]
    s = random.randint(0, odh)
    extra = [(0, s), (s, 0), (0, -s), (-s, 0)]
    cs = []
    for gg, (a, b), (c, d) in zip(gs, offs, extra):
        cs.append({(int(i) + a + c, int(j) + b + d) for i, j in zip(*np.where(gg == objc))})
    k = random.randrange(4)
    rem = cs[k]
    inobj = set().union(*[cs[i] for i in range(4) if i != k])
    rem = rem - inobj
    gi = np.full((h, w), bgc, dtype=int)
    for (i, j) in inobj:
        gi[i + loci, j + locj] = objc
    go = gi.copy()
    for (i, j) in rem:
        go[i + loci, j + locj] = 2
    return {"input": gi.tolist(), "output": go.tolist()}


def _missing_cells(I, bgc):
    H, W = I.shape
    x1 = {(r, c) for r in range(H) for c in range(W) if I[r, c] != bgc}
    if not x1:
        return set()
    R = np.rot90(I, -1)
    x4 = {(r, c) for r in range(R.shape[0]) for c in range(R.shape[1]) if R[r, c] != bgc}
    mr = min(r for r, _ in x4); mc = min(c for _, c in x4)
    x5 = {(r - mr, c - mc) for r, c in x4}
    ur = min(r for r, _ in x1); uc = min(c for _, c in x1)
    x7 = {(r + ur, c + uc) for r, c in x5}
    h1 = max(r for r, _ in x1) - ur + 1
    w1 = max(c for _, c in x1) - uc + 1
    k = max(h1, w1) - min(h1, w1) + 1
    r0 = min(r for r, _ in x7); r1 = max(r for r, _ in x7)
    c0 = min(c for _, c in x7); c1 = max(c for _, c in x7)
    cr = r0 + (r1 - r0 + 1) // 2; cc = c0 + (c1 - c0 + 1) // 2
    best, bestv = None, -1
    for orr in range(r0 - k - cr, r1 + k - cr + 1):
        for occ in range(c0 - k - cc, c1 + k - cc + 1):
            sh = {(r + orr, c + occ) for r, c in x7}
            S = x1 | sh
            a = min(r for r, _ in S); b = min(c for _, c in S)
            Sn = {(r - a, c - b) for r, c in S}
            hh = max(r for r, _ in Sn) + 1
            rot = {(j, hh - 1 - i) for i, j in Sn}
            if rot != Sn:
                continue
            v = len(x1 & sh)
            if v > bestv:
                bestv, best = v, sh
    if best is None:
        return set()
    return {(r, c) for r, c in best - x1 if 0 <= r < H and 0 <= c < W}


def _rects(cells):
    # group cells into rectangles: horizontal runs merged downward when identical
    cells = set(cells)
    runs = {}
    for r in sorted({r for r, _ in cells}):
        cs = sorted(c for rr, c in cells if rr == r)
        start = prev = cs[0]
        for c in cs[1:] + [None]:
            if c is not None and c == prev + 1:
                prev = c
                continue
            runs.setdefault(r, []).append((start, prev))
            if c is not None:
                start = prev = c
    rects = []
    open_ = {}
    for r in sorted(runs):
        new_open = {}
        for run in runs[r]:
            if run in open_ and open_[run][1] == r - 1:
                new_open[run] = (open_[run][0], r)
            else:
                new_open[run] = (r, r)
        for run, (a, b) in open_.items():
            if run not in new_open or new_open[run][0] != a:
                rects.append((a, run[0], b - a, run[1] - run[0]))
        open_ = new_open
    for run, (a, b) in open_.items():
        rects.append((a, run[0], b - a, run[1] - run[0]))
    rects.sort()
    return rects


def derive_operations(I, O, examples=None):
    I = np.asarray(I, dtype=int)
    H, W = I.shape
    # Colours are redrawn per instance, so the demonstrations' background colour
    # need not be this grid's. The background is the dominant colour of the grid.
    bgc = Counter(I.flatten().tolist()).most_common(1)[0][0]
    # missing rotational quarter, computed from I alone (complete 4-fold symmetry)
    miss = _missing_cells(I, bgc)
    ops, sels = [], []
    # paint the missing quarter with colour 2, in exact full rectangles of missing cells
    for (r, c, h, w) in _rects(miss):
        ops.append(2); sels.append([r, c, h, w])
    ops.append(34); sels.append([0, 0, H - 1, W - 1])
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
                        f"num_examples+1 ({num_examples + 1}) for task 1b60fb0c"
                    )
                if instance_plan is not None:
                    if len(instance_plan) != num_examples + 1:
                        raise ValueError(
                            f"instance_plan length {len(instance_plan)} != "
                            f"num_examples+1 ({num_examples + 1}) for task 1b60fb0c"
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
                                f"for task 1b60fb0c"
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
                    f"Failed to build a complete episode for task 1b60fb0c "
                    f"after 5 attempts"
                )

            dataset.append((ex_in, ex_out, pr_in, pr_out, {
                "id":         f"1b60fb0c-rearc-llm_{_sn + 1}",
                "concept":    "RE-ARC LLM",
                "operations": ops,
                "selections": sels,
            }))

        return dataset
