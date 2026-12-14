"""
ARC Task: 444801d8 (RE-ARC) — LLM-generated grid_maker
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
from collections import Counter, deque
import numpy as np


def sample_colors(num_examples=None) -> dict:
    cols = list(range(10))
    bgc = random.choice(cols)
    remcols = [c for c in cols if c != bgc]
    numcols = random.randint(2, 9)
    ccols = random.sample(remcols, numcols)
    return {"bgc": bgc, "ccols": ccols}


def generate(diff_lb, diff_ub, max_h, max_w, bgc=None, ccols=None, **kwargs) -> dict:
    def unifint(lb, ub, rng):
        a, b = rng
        if b < a:
            b = a
        d = random.uniform(lb, ub)
        return max(a, min(b, int(round(a + (b - a) * d))))

    if bgc is None:
        bgc = random.randint(0, 9)
    if ccols is None or len(ccols) < 2:
        rem = [c for c in range(10) if c != bgc]
        ccols = random.sample(rem, random.randint(2, 9))

    h = unifint(diff_lb, diff_ub, (10, max(10, max_h)))
    w = unifint(diff_lb, diff_ub, (10, max(10, max_w)))
    nobjs = unifint(diff_lb, diff_ub, (1, max(1, (h * w) // 25)))

    gi = [[bgc] * w for _ in range(h)]
    go = [[bgc] * w for _ in range(h)]
    inds = {(i, j) for i in range(h) for j in range(w)}
    succ, tr, maxtr = 0, 0, 5 * nobjs
    while succ < nobjs and tr < maxtr:
        tr += 1
        oh = random.randint(4, 6)
        ow = 5
        # box rows 1..oh-1, cols 0..4, minus (1,2)
        bx = set()
        for i in range(1, oh):
            for j in range(5):
                if i in (1, oh - 1) or j in (0, 4):
                    bx.add((i, j))
        bx.discard((1, 2))
        fullobj = {(i, j) for i in range(oh) for j in range(5)}
        cands = [(i, j) for i in range(2, oh - 1) for j in range(1, 4)]
        dot = random.choice(cands)
        dcol, bxcol = random.sample(ccols, 2)
        inobj = {(bxcol, p) for p in bx} | {(dcol, dot)}
        outobj = {(bxcol, p) for p in bx} | {(dcol, p) for p in fullobj - bx}
        if random.choice((True, False)):
            # hmirror within bbox
            inrows = [p[0] for _, p in inobj]
            lo, hi_ = min(inrows), max(inrows)
            inobj = {(c, (lo + hi_ - i - 1, j)) for c, (i, j) in inobj}
            outobj = {(c, (oh - 1 - i, j)) for c, (i, j) in outobj}
        locs = [(i, j) for (i, j) in inds if i <= h - oh and j <= w - ow]
        if not locs:
            continue
        li, lj = random.choice(locs)
        outplcd = {(c, (i + li, j + lj)) for c, (i, j) in outobj}
        outi = {p for _, p in outplcd}
        if outi.issubset(inds):
            succ += 1
            inplcd = {(c, (i + li, j + lj)) for c, (i, j) in inobj}
            ini = [p for _, p in inplcd]
            r0 = min(p[0] for p in ini); r1 = max(p[0] for p in ini)
            c0 = min(p[1] for p in ini); c1 = max(p[1] for p in ini)
            ob = set()
            for i in range(r0 - 1, r1 + 2):
                for j in range(c0 - 1, c1 + 2):
                    if i in (r0 - 1, r1 + 1) or j in (c0 - 1, c1 + 1):
                        ob.add((i, j))
            inds = (inds - outi) - ob
            for c, (i, j) in inplcd:
                gi[i][j] = c
            for c, (i, j) in outplcd:
                go[i][j] = c
    return {"input": gi, "output": go}


def derive_operations(I, O, examples=None):
    I = np.asarray(I, dtype=int)
    O = np.asarray(O, dtype=int)
    hi, wi = I.shape
    ho, wo = O.shape
    bgc = Counter(I.flatten().tolist()).most_common(1)[0][0]

    # univalued 4-connected components of non-background
    seen = np.zeros_like(I, dtype=bool)
    comps = []
    for r in range(hi):
        for c in range(wi):
            if seen[r, c] or I[r, c] == bgc:
                continue
            col = I[r, c]
            q = deque([(r, c)]); seen[r, c] = True; cells = []
            while q:
                a, b = q.popleft(); cells.append((a, b))
                for da, db in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    x, y = a + da, b + db
                    if 0 <= x < hi and 0 <= y < wi and not seen[x, y] and I[x, y] == col:
                        seen[x, y] = True; q.append((x, y))
            comps.append((col, cells))

    boxes = [(col, cells) for col, cells in comps if len(cells) > 1]
    boxes.sort(key=lambda t: (min(p[0] for p in t[1]), min(p[1] for p in t[1])))

    ops, sels = [], []
    for col, cells in boxes:
        r0 = min(p[0] for p in cells); r1 = max(p[0] for p in cells)
        c0 = min(p[1] for p in cells); c1 = max(p[1] for p in cells)
        cset = set(cells)
        # dot color: the non-bg, non-box cell inside the bbox
        dcol = None
        for a in range(r0, r1 + 1):
            for b in range(c0, c1 + 1):
                if (a, b) not in cset and I[a, b] != bgc:
                    dcol = int(I[a, b])
        if dcol is None:
            continue
        mid = (c0 + c1) // 2
        gap_top = (r0, mid) not in cset
        gap = (r0, mid) if gap_top else (r1, mid)
        # 1. interior rectangle
        ops.append(dcol); sels.append([r0 + 1, c0 + 1, r1 - r0 - 2, c1 - c0 - 2])
        # 2. the gap in the rim
        ops.append(dcol); sels.append([gap[0], gap[1], 0, 0])
        # 3. the full row just outside the gap
        orow = r0 - 1 if gap_top else r1 + 1
        if 0 <= orow < hi:
            ops.append(dcol); sels.append([orow, c0, 0, c1 - c0])

    ops.append(34)
    sels.append([0, 0, ho - 1, wo - 1])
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
                        f"num_examples+1 ({num_examples + 1}) for task 444801d8"
                    )
                if instance_plan is not None:
                    if len(instance_plan) != num_examples + 1:
                        raise ValueError(
                            f"instance_plan length {len(instance_plan)} != "
                            f"num_examples+1 ({num_examples + 1}) for task 444801d8"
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
                                f"for task 444801d8"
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
                    f"Failed to build a complete episode for task 444801d8 "
                    f"after 5 attempts"
                )

            dataset.append((ex_in, ex_out, pr_in, pr_out, {
                "id":         f"444801d8-rearc-llm_{_sn + 1}",
                "concept":    "RE-ARC LLM",
                "operations": ops,
                "selections": sels,
            }))

        return dataset
