"""
ARC Task: 05f2a901 (RE-ARC) — LLM-generated grid_maker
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
    bgc, fgc, destc = random.sample(range(10), 3)
    return {"bgc": bgc, "fgc": fgc, "destc": destc}


def _unifint(diff_lb, diff_ub, bounds):
    a, b = bounds
    if b < a:
        b = a
    d = random.uniform(diff_lb, diff_ub)
    return min(b, max(a, a + round((b - a) * d)))


def generate(diff_lb, diff_ub, max_h, max_w, bgc, fgc, destc, **kw) -> dict:
    h = _unifint(diff_lb, diff_ub, (8, max(8, max_h)))
    w = _unifint(diff_lb, diff_ub, (8, max(8, max_w)))
    objh = _unifint(diff_lb, diff_ub, (2, min(w // 2, h // 2)))
    objw = _unifint(diff_lb, diff_ub, (objh, w // 2))
    bb = {(i, j) for i in range(objh) for j in range(objw)}
    sp = random.choice(sorted(bb))
    obj = {sp}
    bb.discard(sp)
    ncells = _unifint(diff_lb, diff_ub, (objh + objw, objh * objw))
    for _ in range(ncells - 1):
        cands = sorted({(i + di, j + dj) for (i, j) in obj
                        for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1))} & (bb - obj))
        obj.add(random.choice(cands))
    rs = [i for i, _ in obj]; cs = [j for _, j in obj]
    if (max(rs) - min(rs) + 1) * (max(cs) - min(cs) + 1) == len(obj):
        obj.discard(random.choice(sorted(obj)))
    rs = [i for i, _ in obj]; cs = [j for _, j in obj]
    r0, c0 = min(rs), min(cs)
    obj = {(i - r0, j - c0) for i, j in obj}
    objh = max(rs) - r0 + 1
    objw = max(cs) - c0 + 1
    loci = _unifint(diff_lb, diff_ub, (3, h - objh))
    locj = _unifint(diff_lb, diff_ub, (0, w - objw))
    gi = np.full((h, w), bgc, dtype=int)
    go = np.full((h, w), bgc, dtype=int)
    obj = {(i + loci, j + locj) for i, j in obj}
    for i, j in obj:
        if 0 <= i < h and 0 <= j < w:
            gi[i, j] = fgc
    sqd = random.randint(1, min(w, loci - 1))
    locisq = random.randint(0, loci - sqd - 1)
    locjsq = random.randint(locj - sqd + 1, locj + objw - 1)
    sq = {(i, j) for i in range(locisq, locisq + sqd) for j in range(locjsq, locjsq + sqd)}
    for i, j in sq:
        if 0 <= i < h and 0 <= j < w:
            gi[i, j] = destc
            go[i, j] = destc
    while len(obj & sq) == 0:
        obj = {(i - 1, j) for i, j in obj}
    obj = {(i + 1, j) for i, j in obj}
    for i, j in obj:
        if 0 <= i < h and 0 <= j < w:
            go[i, j] = fgc
    mfs = [lambda g: g, lambda g: g.T.copy(), lambda g: np.rot90(g, 2).T.copy(),
           np.fliplr, np.flipud, lambda g: np.rot90(g, -1), lambda g: np.rot90(g, 2),
           lambda g: np.rot90(g, 1)]
    for fn in random.sample(mfs, random.choice((1, 2))):
        gi = np.ascontiguousarray(fn(gi))
        go = np.ascontiguousarray(fn(go))
    return {"input": gi.tolist(), "output": go.tolist()}


def derive_operations(I, O, examples=None):
    I = np.asarray(I, dtype=int)
    hi, wi = I.shape
    cols = {}
    for r in range(hi):
        for c in range(wi):
            cols.setdefault(int(I[r, c]), []).append((r, c))

    def is_full(cells):
        rs = [r for r, _ in cells]; cs = [c for _, c in cells]
        return (max(rs) - min(rs) + 1) * (max(cs) - min(cs) + 1) == len(cells)

    # destination square: the colour whose cells exactly fill their bbox
    full = [k for k, v in cols.items() if is_full(v)]
    rest = [k for k in cols if k not in full]
    if len(full) == 1:
        destc = full[0]
    else:  # degenerate: pick the smallest full block
        destc = min(full, key=lambda k: len(cols[k]))
        rest = [k for k in cols if k != destc]
    # background = most frequent remaining colour, object = the other
    rest.sort(key=lambda k: -len(cols[k]))
    bgc = rest[0]
    fgc = rest[1]
    sq = set(cols[destc])
    obj = set(cols[fgc])

    sr = [r for r, _ in sq]; sc = [c for _, c in sq]
    orr = [r for r, _ in obj]; occ = [c for _, c in obj]
    if min(orr) > max(sr):
        dr, dc = -1, 0
    elif max(orr) < min(sr):
        dr, dc = 1, 0
    elif min(occ) > max(sc):
        dr, dc = 0, -1
    else:
        dr, dc = 0, 1
    mop = {(-1, 0): 20, (1, 0): 21, (0, 1): 22, (0, -1): 23}[(dr, dc)]

    # gravitate: step until the next step would overlap the square
    k = 0
    cur = set(obj)
    while True:
        nxt = {(r + dr, c + dc) for r, c in cur}
        if nxt & sq or k > hi + wi:
            break
        cur = nxt
        k += 1

    ops, sels = [], []

    def rect_cells(r0, c0, r1, c1):
        return {(r, c) for r in range(r0, r1 + 1) for c in range(c0, c1 + 1)}

    def move_rect(r0, c0, r1, c1):
        # Move a rectangle (object part + background only) k unit steps,
        # re-selecting it at its current position each step, then repaint
        # the trail it left behind with the background.
        src = rect_cells(r0, c0, r1, c1)
        for t in range(k):
            a, b = r0 + dr * t, c0 + dc * t
            ops.append(mop)
            sels.append([a, b, r1 - r0, c1 - c0])
        # every re-selected step leaves its trailing line at 0, so the whole
        # trail (swept region minus the final rectangle) is now 0
        swept_r = set()
        for t in range(k + 1):
            swept_r |= {(r + dr * t, c + dc * t) for r, c in src}
        dst = {(r + dr * k, c + dc * k) for r, c in src}
        hole = swept_r - dst
        if bgc != 0 and hole:
            hr = [r for r, _ in hole]; hc = [c for _, c in hole]
            ops.append(bgc)
            sels.append([min(hr), min(hc), max(hr) - min(hr), max(hc) - min(hc)])

    R0, C0, R1, C1 = min(orr), min(occ), max(orr), max(occ)
    # does the object's bounding rectangle ever touch the square along the path?
    swept = set()
    for t in range(k + 1):
        swept |= rect_cells(R0 + dr * t, C0 + dc * t, R1 + dr * t, C1 + dc * t)
    if k > 0 and fgc == 0:
        # a colour-0 object is invisible to Move (0 cells are never grabbed or
        # pasted), so it cannot be translated: erase it, redraw it shifted
        ops.append(bgc)
        sels.append([R0, C0, R1 - R0, C1 - C0])  # bbox holds only object + bg
        dest = sorted({(r + dr * k, c + dc * k) for r, c in obj})
        rows = {}
        for r, c in dest:
            rows.setdefault(r, []).append(c)
        for r in sorted(rows):
            cs_ = sorted(rows[r])
            start = prev = cs_[0]
            for c in cs_[1:] + [None]:
                if c is not None and c == prev + 1:
                    prev = c
                    continue
                ops.append(0)
                sels.append([r, start, 0, prev - start])
                if c is not None:
                    start = prev = c
    elif k > 0:
        if not (swept & sq):
            # the bbox holds only object + background the whole way: move it whole
            move_rect(R0, C0, R1, C1)
        else:
            # move the object line by line along the travel axis; each line's
            # span (first..last object cell) never reaches into the square
            if dr != 0:
                for c in range(C0, C1 + 1):
                    rr = [r for r, cc in obj if cc == c]
                    move_rect(min(rr), c, max(rr), c)
            else:
                for r in range(R0, R1 + 1):
                    cc = [c for rr, c in obj if rr == r]
                    move_rect(r, min(cc), r, max(cc))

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
                        f"num_examples+1 ({num_examples + 1}) for task 05f2a901"
                    )
                if instance_plan is not None:
                    if len(instance_plan) != num_examples + 1:
                        raise ValueError(
                            f"instance_plan length {len(instance_plan)} != "
                            f"num_examples+1 ({num_examples + 1}) for task 05f2a901"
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
                                f"for task 05f2a901"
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
                    f"Failed to build a complete episode for task 05f2a901 "
                    f"after 5 attempts"
                )

            dataset.append((ex_in, ex_out, pr_in, pr_out, {
                "id":         f"05f2a901-rearc-llm_{_sn + 1}",
                "concept":    "RE-ARC LLM",
                "operations": ops,
                "selections": sels,
            }))

        return dataset
