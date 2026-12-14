"""
ARC Task: d687bc17 (RE-ARC) — LLM-generated grid_maker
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
from collections import Counter


def sample_colors(num_examples=None) -> dict:
    bgc, c1, c2, c3, c4 = random.sample(range(10), 5)
    return {"bgc": bgc, "c1": c1, "c2": c2, "c3": c3, "c4": c4}


def _unifint(diff_lb, diff_ub, bounds):
    a, b = bounds
    d = random.uniform(diff_lb, diff_ub)
    return min(max(a, round(a + (b - a) * d)), b)


def generate(diff_lb, diff_ub, max_h, max_w, bgc, c1, c2, c3, c4) -> dict:
    cols = list(range(10))
    h = _unifint(diff_lb, diff_ub, (5, max(5, max_h)))
    w = _unifint(diff_lb, diff_ub, (5, max(5, max_w)))
    gi = [[bgc] * w for _ in range(h)]
    for j in range(w):
        gi[0][j] = c1
    for i in range(h):
        gi[i][0] = c2
    for i in range(h):
        gi[i][w - 1] = c3
    for j in range(w):
        gi[h - 1][j] = c4
    for (i, j) in [(0, 0), (0, w - 1), (h - 1, 0), (h - 1, w - 1)]:
        gi[i][j] = bgc
    go = [row[:] for row in gi]
    cands = [(i, j) for i in range(2, h - 2) for j in range(2, w - 2)]
    ndots = _unifint(diff_lb, diff_ub, (1, min(len(cands), 2 * h + 2 * w)))
    dots = random.sample(cands, ndots)
    dots = [(random.choice((c1, c2, c3, c4)), ij) for ij in dots]

    n1 = [ij for c, ij in dots if c == c1]
    cov = sorted(set(j for _, j in n1))
    if len(cov) == w - 4 and w > 5:
        cov.remove(random.choice(cov))
    for jj in cov:
        loci = random.choice([i for i, j in n1 if j == jj])
        gi[loci][jj] = c1
        go[1][jj] = c1
    n2 = [ij for c, ij in dots if c == c2]
    cov = sorted(set(i for i, _ in n2))
    if len(cov) == h - 4 and h > 5:
        cov.remove(random.choice(cov))
    for ii in cov:
        locj = random.choice([j for i, j in n2 if i == ii])
        gi[ii][locj] = c2
        go[ii][1] = c2
    n3 = [ij for c, ij in dots if c == c4]
    cov = sorted(set(j for _, j in n3))
    if len(cov) == w - 4 and w > 5:
        cov.remove(random.choice(cov))
    for jj in cov:
        loci = random.choice([i for i, j in n3 if j == jj])
        gi[loci][jj] = c4
        go[h - 2][jj] = c4
    n4 = [ij for c, ij in dots if c == c3]
    cov = sorted(set(i for i, _ in n4))
    if len(cov) == h - 4 and h > 5:
        cov.remove(random.choice(cov))
    for ii in cov:
        locj = random.choice([j for i, j in n4 if i == ii])
        gi[ii][locj] = c3
        go[ii][w - 2] = c3

    noisecands = [(i, j) for i in range(h) for j in range(w) if gi[i][j] == bgc]
    noisecols = [c for c in cols if c not in (bgc, c1, c2, c3, c4)]
    ub = ((h * w) - 2 * h - 2 * (w - 2)) // 2 - ndots - 1
    nnoise = _unifint(diff_lb, diff_ub, (0, max(0, ub)))
    for (i, j) in random.sample(noisecands, min(nnoise, len(noisecands))):
        gi[i][j] = random.choice(noisecols)
    return {"input": gi, "output": go}


def derive_operations(I, O, examples=None):
    I = np.asarray(I, dtype=int)
    O = np.asarray(O, dtype=int)
    h, w = I.shape
    ops, sels = [], []

    # border colours read from the visible border lines
    c1 = int(I[0, 1])        # top    -> dots of this colour rise to row 1
    c2 = int(I[1, 0])        # left   -> slide to col 1
    c3 = int(I[1, w - 1])    # right  -> slide to col w-2
    c4 = int(I[h - 1, 1])    # bottom -> drop to row h-2
    border = {c1, c2, c3, c4}
    # background: strict majority of the interior (generator guarantees it)
    inner = I[1:h - 1, 1:w - 1].flatten().tolist()
    bgc = Counter(inner).most_common(1)[0][0]

    G = I.copy()

    # 1. erase noise (any non-border, non-bg colour) and recolour corners to bg,
    #    row by row in runs of consecutive noise cells
    for (r, c) in [(0, 0), (0, w - 1), (h - 1, 0), (h - 1, w - 1)]:
        if G[r, c] != bgc:
            ops.append(bgc); sels.append([r, c, 0, 0]); G[r, c] = bgc
    for r in range(1, h - 1):
        c = 1
        while c < w - 1:
            v = G[r, c]
            if v != bgc and v not in border:
                c0 = c
                while c < w - 1 and G[r, c] != bgc and G[r, c] not in border:
                    c += 1
                ops.append(bgc); sels.append([r, c0, 0, c - 1 - c0])
                G[r, c0:c] = bgc
            else:
                c += 1

    # 2. dots: each border-coloured interior cell gravitates to its border line
    dots = []
    for r in range(1, h - 1):
        for c in range(1, w - 1):
            v = int(G[r, c])
            if v == bgc or v not in border:
                continue
            if v == c1:
                dots.append(((r, c), (1, c), 20))
            elif v == c2:
                dots.append(((r, c), (r, 1), 23))
            elif v == c4:
                dots.append(((r, c), (h - 2, c), 21))
            elif v == c3:
                dots.append(((r, c), (r, w - 2), 22))

    def path(src, dst):
        (r0, c0), (r1, c1_) = src, dst
        if c0 == c1_:
            step = 1 if r1 > r0 else -1
            return [(r, c0) for r in range(r0 + step, r1 + step, step)]
        step = 1 if c1_ > c0 else -1
        return [(r0, c) for c in range(c0 + step, c1_ + step, step)]

    def trail_rect(src, dst):
        # cells the unit moves leave at 0: start .. one before the target
        (r0, c0), (r1, c1_) = src, dst
        if c0 == c1_:
            a, b = (r0, r1 - 1) if r1 > r0 else (r1 + 1, r0)
            return [a, c0, b - a, 0]
        a, b = (c0, c1_ - 1) if c1_ > c0 else (c1_ + 1, c0)
        return [r0, a, 0, b - a]

    DIR = {20: (-1, 0), 21: (1, 0), 22: (0, 1), 23: (0, -1)}
    pending = list(dots)
    while pending:
        pos_pending = {d[0] for d in pending}
        pick = None
        for d in pending:
            if int(G[d[0]]) == 0:
                pick = d; break           # 0-coloured dot: Move can't carry it
            if not any(p in pos_pending for p in path(d[0], d[1])):
                pick = d; break
        forced_paint = False
        if pick is None:                   # dependency cycle (rare)
            pick = pending[0]; forced_paint = True
        pending.remove(pick)
        src, dst, mop = pick
        col = int(G[src])
        if col == 0 or forced_paint:
            ops.append(col); sels.append([dst[0], dst[1], 0, 0]); G[dst] = col
            ops.append(bgc); sels.append([src[0], src[1], 0, 0]); G[src] = bgc
            continue
        dr, dc = DIR[mop]
        r, c = src
        while (r, c) != dst:
            ops.append(mop); sels.append([r, c, 0, 0])
            G[r, c] = 0
            r += dr; c += dc
            G[r, c] = col
        if bgc != 0:
            tr = trail_rect(src, dst)
            ops.append(bgc); sels.append(tr)
            G[tr[0]:tr[0] + tr[2] + 1, tr[1]:tr[1] + tr[3] + 1] = bgc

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
                        f"num_examples+1 ({num_examples + 1}) for task d687bc17"
                    )
                if instance_plan is not None:
                    if len(instance_plan) != num_examples + 1:
                        raise ValueError(
                            f"instance_plan length {len(instance_plan)} != "
                            f"num_examples+1 ({num_examples + 1}) for task d687bc17"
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
                                f"for task d687bc17"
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
                    f"Failed to build a complete episode for task d687bc17 "
                    f"after 5 attempts"
                )

            dataset.append((ex_in, ex_out, pr_in, pr_out, {
                "id":         f"d687bc17-rearc-llm_{_sn + 1}",
                "concept":    "RE-ARC LLM",
                "operations": ops,
                "selections": sels,
            }))

        return dataset
