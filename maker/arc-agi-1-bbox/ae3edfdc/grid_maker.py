"""
ARC Task: ae3edfdc (RE-ARC) — LLM-generated grid_maker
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

def sample_colors(num_examples=None) -> dict:
    cols = [c for c in range(10) if c not in (1, 2, 3, 7)]
    return {"bgc": random.choice(cols)}

def _unifint(diff_lb, diff_ub, bounds):
    a, b = bounds
    lo = a + (b - a) * diff_lb
    hi = a + (b - a) * diff_ub
    v = random.uniform(lo, hi)
    return int(min(b, max(a, round(v))))

def generate(diff_lb, diff_ub, max_h, max_w, bgc=None, **kw) -> dict:
    if bgc is None:
        bgc = random.choice([c for c in range(10) if c not in (1, 2, 3, 7)])
    max_h = max(8, min(30, max_h)); max_w = max(8, min(30, max_w))
    h = _unifint(diff_lb, diff_ub, (8, max_h))
    w = _unifint(diff_lb, diff_ub, (8, max_w))
    go = [[bgc] * w for _ in range(h)]
    def nbrs(p):
        return [(p[0] + a, p[1] + b) for a in (-1, 0, 1) for b in (-1, 0, 1) if (a, b) != (0, 0)]
    def sgn(x):
        return (x > 0) - (x < 0)
    rd = (random.randint(1, h - 2), random.randint(1, w - 2))
    excl = set(nbrs(rd)) | {rd}
    rem = [(i, j) for i in range(1, h - 1) for j in range(1, w - 1) if (i, j) not in excl]
    bd = random.choice(rem)
    go[rd[0]][rd[1]] = 2
    go[bd[0]][bd[1]] = 1
    ngd = _unifint(diff_lb, diff_ub, (1, 8))
    gd = random.sample(nbrs(rd), ngd)
    nod = _unifint(diff_lb, diff_ub, (1, 8))
    od = random.sample(nbrs(bd), nod)
    for (i, j) in gd:
        go[i][j] = 3
    for (i, j) in od:
        go[i][j] = 7
    mpr = {}
    for d in gd:
        mpr[d] = (3, (sgn(d[0] - rd[0]), sgn(d[1] - rd[1])))
    for d in od:
        mpr[d] = (7, (sgn(d[0] - bd[0]), sgn(d[1] - bd[1])))
    ub = (len(gd) + len(od)) * ((h + w) // 5)
    ndist = _unifint(diff_lb, diff_ub, (1, ub))
    gi = [row[:] for row in go]
    for _ in range(ndist):
        options = []
        for loc, (col, dr) in mpr.items():
            ii, jj = loc[0] + dr[0], loc[1] + dr[1]
            if 0 <= ii < h and 0 <= jj < w and gi[ii][jj] == bgc:
                options.append((loc, col, dr))
        if not options:
            break
        loc, col, dr = random.choice(options)
        del mpr[loc]
        nl = (loc[0] + dr[0], loc[1] + dr[1])
        mpr[nl] = (col, dr)
        gi[loc[0]][loc[1]] = bgc
        gi[nl[0]][nl[1]] = col
    return {"input": gi, "output": go}

def derive_operations(I, O, examples=None):
    I = np.asarray(I, dtype=int)
    O = np.asarray(O, dtype=int)
    h, w = I.shape
    # background: generator paints the canvas with a colour outside {1,2,3,7}
    vals = [v for v in I.flatten().tolist() if v not in (1, 2, 3, 7)]
    if vals:
        bgc = max(set(vals), key=vals.count)
    else:
        bgc = 0
    ops, sels = [], []
    G = I.copy()

    def sgn(x):
        return (x > 0) - (x < 0)

    def center(col):
        p = np.argwhere(I == col)
        return (int(p[0][0]), int(p[0][1])) if len(p) else None

    c2, c1 = center(2), center(1)
    markers = []  # [cur_pos, colour, dest]
    for col, cen in ((3, c2), (7, c1)):
        if cen is None:
            continue
        for r, c in np.argwhere(I == col).tolist():
            dr, dc = sgn(r - cen[0]), sgn(c - cen[1])
            markers.append([(r, c), col, (cen[0] + dr, cen[1] + dc)])
    # closer to their centre first
    markers.sort(key=lambda m: max(abs(m[0][0] - m[2][0]), abs(m[0][1] - m[2][1])))

    MV = {(-1, 0): 20, (1, 0): 21, (0, 1): 22, (0, -1): 23}

    def unit_move(p, d):
        # move the single-cell marker (1x1 rectangle, nothing else inside) by d
        ops.append(MV[d]); sels.append([p[0], p[1], 0, 0])
        q = (p[0] + d[0], p[1] + d[1])
        G[q] = G[p]
        G[p] = 0
        if bgc != 0:
            # repair the vacated cell left at 0 by the move
            ops.append(bgc); sels.append([p[0], p[1], 0, 0])
            G[p] = bgc
        return q

    def try_step(m):
        (r, c), col, (tr, tc) = m
        dr, dc = sgn(tr - r), sgn(tc - c)
        if (dr, dc) == (0, 0):
            return False
        if G[r + dr, c + dc] != bgc:
            return False
        if dr != 0 and dc != 0:
            for first, second in (((dr, 0), (0, dc)), ((0, dc), (dr, 0))):
                mid = (r + first[0], c + first[1])
                if G[mid] == bgc:
                    p = unit_move((r, c), first)
                    p = unit_move(p, second)
                    m[0] = p
                    return True
            return False
        m[0] = unit_move((r, c), (dr, dc))
        return True

    lifted = []
    while True:
        progress = True
        while progress:
            progress = False
            for m in markers:
                if m in lifted:
                    continue
                while try_step(m):
                    progress = True
        stuck = [m for m in markers if m not in lifted and m[0] != m[2]]
        if not stuck:
            break
        # deadlock: lift one stuck marker off the board, retry the others
        m = stuck[0]
        r, c = m[0]
        ops.append(bgc); sels.append([r, c, 0, 0]); G[r, c] = bgc
        lifted.append(m)
    for m in lifted:
        tr, tc = m[2]
        ops.append(m[1]); sels.append([tr, tc, 0, 0]); G[tr, tc] = m[1]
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
                        f"num_examples+1 ({num_examples + 1}) for task ae3edfdc"
                    )
                if instance_plan is not None:
                    if len(instance_plan) != num_examples + 1:
                        raise ValueError(
                            f"instance_plan length {len(instance_plan)} != "
                            f"num_examples+1 ({num_examples + 1}) for task ae3edfdc"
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
                                f"for task ae3edfdc"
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
                    f"Failed to build a complete episode for task ae3edfdc "
                    f"after 5 attempts"
                )

            dataset.append((ex_in, ex_out, pr_in, pr_out, {
                "id":         f"ae3edfdc-rearc-llm_{_sn + 1}",
                "concept":    "RE-ARC LLM",
                "operations": ops,
                "selections": sels,
            }))

        return dataset
