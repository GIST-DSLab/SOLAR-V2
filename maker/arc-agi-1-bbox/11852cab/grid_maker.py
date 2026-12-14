"""
ARC Task: 11852cab (RE-ARC) — LLM-generated grid_maker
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
import sys
import numpy as np
from collections import Counter


def sample_colors(num_examples=None) -> dict:
    cols = list(range(10))
    bgc = random.choice(cols)
    rem = [c for c in cols if c != bgc]
    numc = random.randint(1, 9)
    return {"bgc": bgc, "ccols": random.sample(rem, numc)}


def generate(diff_lb, diff_ub, max_h, max_w, bgc=None, ccols=None) -> dict:
    from random import choice, randint, sample

    def unifint(lb, ub, rng):
        a, b = rng
        d = random.uniform(lb, ub)
        return max(a, min(b, round(a + (b - a) * d)))

    if bgc is None:
        bgc = random.randint(0, 9)
    if not ccols:
        rem = [c for c in range(10) if c != bgc]
        ccols = random.sample(rem, unifint(diff_lb, diff_ub, (1, 9)))
    r1 = ((0, 0), (0, 4), (4, 0), (4, 4))
    r2 = ((2, 0), (0, 2), (4, 2), (2, 4))
    r3 = ((1, 1), (3, 1), (1, 3), (3, 3))
    r4 = ((2, 2),)
    rings = [r4, r3, r2, r1]
    bx = {(i, j) for i in range(5) for j in range(5)}
    h = unifint(diff_lb, diff_ub, (7, max(7, max_h)))
    w = unifint(diff_lb, diff_ub, (7, max(7, max_w)))
    gi = [[bgc] * w for _ in range(h)]
    go = [[bgc] * w for _ in range(h)]
    inds = {(i, j) for i in range(1, h - 1) for j in range(1, w - 1)}
    nobjs = unifint(diff_lb, diff_ub, (1, max(1, (h * w) // 36)))
    succ = 0
    tr = 0
    maxtr = 10 * nobjs
    while succ < nobjs and tr < maxtr:
        tr += 1
        cands = [ij for ij in inds if ij[0] <= h - 5 and ij[0] <= w - 5]
        if not cands:
            break
        loc = choice(sorted(cands))
        plcd = {(i + loc[0], j + loc[1]) for i, j in bx}
        if plcd.issubset(inds):
            outb = {(i, j) for i in range(loc[0] - 1, loc[0] + 6)
                    for j in range(loc[1] - 1, loc[1] + 6)}
            ringcols = [choice(ccols) for _ in range(4)]
            pr = [[(i + loc[0], j + loc[1]) for i, j in r] for r in rings]
            idx = randint(1, 3)
            inds = inds - outb
            for g in (gi, go):
                for p in pr[0]:
                    g[p[0]][p[1]] = ringcols[0]
                for p in pr[idx]:
                    g[p[0]][p[1]] = ringcols[idx]
            remrings = pr[1:idx] + pr[idx + 1:]
            remcols = ringcols[1:idx] + ringcols[idx + 1:]
            numrs = unifint(diff_lb, diff_ub, (1, 2))
            locs = sample((0, 1), numrs)
            remrings = [rr for j, rr in enumerate(remrings) if j in locs]
            remcols = [c for j, c in enumerate(remcols) if j in locs]
            tgi = []
            for rr, c in zip(remrings, remcols):
                k = 4 - unifint(diff_lb, diff_ub, (0, 3))
                tgi += [(c, p) for p in sample(rr, k)]
            tgo = [(c, p) for rr, c in zip(remrings, remcols) for p in rr]
            rs = [p[0] for _, p in tgi]
            cs = [p[1] for _, p in tgi]
            if min(max(rs) - min(rs) + 1, max(cs) - min(cs) + 1) == 5:
                succ += 1
                for c, p in tgi:
                    gi[p[0]][p[1]] = c
                for c, p in tgo:
                    go[p[0]][p[1]] = c
    return {"input": gi, "output": go}


def derive_operations(I, O, examples=None):
    I = np.asarray(I, dtype=int)
    hi, wi = I.shape
    # background = canvas colour shared across the episode
    bgc = Counter(I.flatten().tolist()).most_common(1)[0][0]
    if examples:
        eb = Counter(np.asarray(examples[0][0]).flatten().tolist()).most_common(1)[0][0]
        if (I == eb).any():
            bgc = eb
    R1 = ((0, 0), (0, 4), (4, 0), (4, 4))
    R2 = ((2, 0), (0, 2), (4, 2), (2, 4))
    R3 = ((1, 1), (3, 1), (1, 3), (3, 3))
    rings = [R3, R2, R1]
    fgset = {(r, c) for r in range(hi) for c in range(wi) if I[r, c] != bgc}

    def box_ok(i, j):
        if i < 1 or j < 1 or i + 4 > hi - 2 or j + 4 > wi - 2:
            return False
        win = I[i:i + 5, j:j + 5]
        if win[2, 2] == bgc:
            return False
        for a in range(5):
            for b in range(5):
                if (a + b) % 2 and win[a, b] != bgc:
                    return False
        full = False
        for ring in rings:
            vals = [win[a, b] for a, b in ring if win[a, b] != bgc]
            if len(set(vals)) > 1:
                return False
            if len(vals) == 4:
                full = True
        return full

    cand_ok = {}

    def ok(i, j):
        if (i, j) not in cand_ok:
            cand_ok[(i, j)] = box_ok(i, j)
        return cand_ok[(i, j)]

    order = sorted(fgset)
    chosen = []
    covered = set()

    def sep(i, j):
        for (a, b) in chosen:
            if abs(a - i) < 6 and abs(b - j) < 6:
                return False
        return True

    sys.setrecursionlimit(10000)

    # partition the foreground into separated 5x5 pattern boxes (exact cover)
    def solve(k):
        while k < len(order) and order[k] in covered:
            k += 1
        if k == len(order):
            return True
        r, c = order[k]
        cands = []
        for i in range(r - 4, r + 1):
            for j in range(c - 4, c + 1):
                if ok(i, j) and sep(i, j):
                    cells = {(a, b) for a in range(i, i + 5)
                             for b in range(j, j + 5)} & fgset
                    cands.append((-len(cells), i, j, cells))
        cands.sort()
        for _, i, j, cells in cands:
            chosen.append((i, j))
            covered.update(cells)
            if solve(k + 1):
                return True
            chosen.pop()
            covered.difference_update(cells)
        return False

    ops, sels = [], []
    if solve(0):
        # per pattern, per partially-present ring: fill its missing cells with the ring's colour
        for (i, j) in sorted(chosen):
            win = I[i:i + 5, j:j + 5]
            for ring in rings:
                present = [win[a, b] for a, b in ring if win[a, b] != bgc]
                if not present or len(present) == 4:
                    continue
                col = int(present[0])
                for a, b in ring:
                    if win[a, b] == bgc:
                        ops.append(col)
                        sels.append([i + a, j + b, 0, 0])
    ops.append(34)
    sels.append([0, 0, hi - 1, wi - 1])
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
                        f"num_examples+1 ({num_examples + 1}) for task 11852cab"
                    )
                if instance_plan is not None:
                    if len(instance_plan) != num_examples + 1:
                        raise ValueError(
                            f"instance_plan length {len(instance_plan)} != "
                            f"num_examples+1 ({num_examples + 1}) for task 11852cab"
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
                                f"for task 11852cab"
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
                    f"Failed to build a complete episode for task 11852cab "
                    f"after 5 attempts"
                )

            dataset.append((ex_in, ex_out, pr_in, pr_out, {
                "id":         f"11852cab-rearc-llm_{_sn + 1}",
                "concept":    "RE-ARC LLM",
                "operations": ops,
                "selections": sels,
            }))

        return dataset
