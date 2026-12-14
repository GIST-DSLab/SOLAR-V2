"""
ARC Task: 137eaa0f (RE-ARC) — LLM-generated grid_maker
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


def sample_colors(num_examples=None) -> dict:
    cols = list(range(10))
    bgc = random.choice(cols)
    dotc = random.choice([c for c in cols if c != bgc])
    return {"bgc": bgc, "dotc": dotc}


def generate(diff_lb, diff_ub, max_h, max_w, bgc=0, dotc=1) -> dict:
    from dsl import (interval, remove, canvas, totuple, asindices, fill, normalize,
                     insert, shift, toindices, paint, difference, mapply, neighbors, shape)
    from utils import unifint
    from random import choice, sample, randint
    cols = interval(0, 10, 1)
    h = unifint(diff_lb, diff_ub, (2, 4))
    w = unifint(diff_lb, diff_ub, (2, 4))
    remcols = remove(bgc, cols)
    remcols = remove(dotc, remcols)
    go = canvas(dotc, (h, w))
    inds = totuple(asindices(go))
    loc = choice(inds)
    reminds = remove(loc, inds)
    nc = unifint(diff_lb, diff_ub, (1, min(h * w - 1, 8)))
    choscols = sample(remcols, nc)
    cd = {c: set() for c in choscols}
    for c in choscols:
        ij = choice(reminds)
        cd[c].add(ij)
        reminds = remove(ij, reminds)
    for ri in reminds:
        cd[choice(choscols)].add(ri)
    for c, idxes in cd.items():
        go = fill(go, c, idxes)
    lo = min(h, w) * 2
    gih = unifint(diff_lb, diff_ub, (lo, max(lo, max_h)))
    giw = unifint(diff_lb, diff_ub, (lo, max(lo, max_w)))
    objs = tuple(normalize(insert((dotc, loc), frozenset({(c, ij) for ij in cd[c]}))) for c in choscols)
    maxtr = min(h, w) * 2
    for _ in range(200):
        succ = True
        gi = canvas(bgc, (gih, giw))
        inds = asindices(gi)
        for obj in objs:
            oh, ow = shape(obj)
            succ2 = False
            tr = 0
            while tr < maxtr and not succ2:
                if gih - oh < 0 or giw - ow < 0:
                    break
                loci = randint(0, gih - oh)
                locj = randint(0, giw - ow)
                plcd = shift(obj, (loci, locj))
                tr += 1
                if toindices(plcd).issubset(inds):
                    succ2 = True
            if succ2:
                gi = paint(gi, plcd)
                inds = difference(inds, toindices(plcd))
                inds = difference(inds, mapply(neighbors, toindices(plcd)))
            else:
                succ = False
                break
        if succ:
            return {'input': gi, 'output': go}
        maxtr = int(maxtr * 1.5)
        gih = randint(gih, max(gih, max_h))
        giw = randint(giw, max(giw, max_w))
    raise ValueError("placement failed")


def derive_operations(I, O, examples=None):
    import numpy as np
    from collections import Counter
    I = np.asarray(I, dtype=int)
    hi, wi = I.shape
    # background: the canvas colour, shared by every input of the episode
    cnt = Counter(I.flatten().tolist())
    if examples:
        for ex in examples:
            cnt.update(np.asarray(ex[0], dtype=int).flatten().tolist())
    bgc = cnt.most_common(1)[0][0]

    def ncomp(col):
        seen = set(); n = 0
        for r in range(hi):
            for c in range(wi):
                if I[r, c] == col and (r, c) not in seen:
                    n += 1
                    st = [(r, c)]; seen.add((r, c))
                    while st:
                        a, b = st.pop()
                        for da, db in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                            x, y = a + da, b + db
                            if 0 <= x < hi and 0 <= y < wi and I[x, y] == col and (x, y) not in seen:
                                seen.add((x, y)); st.append((x, y))
        return n

    fg = sorted(set(I.flatten().tolist()) - {bgc})
    ccount = Counter(I.flatten().tolist())
    # dot colour: one dot per object and one other colour per object, so the dot
    # colour's cell count equals the number of other foreground colours. The
    # episode's dot colour is fixed, so the demonstrations narrow it down.
    def cands(G):
        G = np.asarray(G, dtype=int)
        cc = Counter(G.flatten().tolist())
        f = [x for x in cc if x != bgc]
        return {x for x in f if cc[x] == len(f) - 1}
    cand = cands(I)
    if examples and len(cand) > 1:
        for ex in examples:
            nc_ = cand & cands(ex[0])
            if nc_:
                cand = nc_
    pool = sorted(cand) if cand else fg
    pool = sorted(pool, key=lambda col: (-ncomp(col), ccount[col]))

    def solve(dotc):
        dots = [(r, c) for r in range(hi) for c in range(wi) if I[r, c] == dotc]
        others = [col for col in fg if col != dotc]
        if len(dots) != len(others) or not others:
            return None
        cellsof = {col: [(r, c) for r in range(hi) for c in range(wi) if I[r, c] == col] for col in others}

        def dist(col, d):
            return min(abs(d[0] - a) + abs(d[1] - b) for a, b in cellsof[col])
        order = sorted(others, key=lambda col: min(dist(col, d) for d in dots))
        best = {}

        # every colour belongs to its own dot; aligned on the dots, the pieces
        # must tile a full rectangle of at most 4x4 (nearest dots tried first)
        def rec(i, used, occ):
            if i == len(order):
                allc = occ | {(0, 0)}
                rs = [p[0] for p in allc]; cs = [p[1] for p in allc]
                return (max(rs) - min(rs) + 1) * (max(cs) - min(cs) + 1) == len(allc)
            col = order[i]
            for d in sorted(dots, key=lambda d: dist(col, d)):
                if d in used:
                    continue
                o = {(a - d[0], b - d[1]) for a, b in cellsof[col]}
                if (0, 0) in o or o & occ:
                    continue
                allc = occ | o | {(0, 0)}
                rs = [p[0] for p in allc]; cs = [p[1] for p in allc]
                if max(rs) - min(rs) > 3 or max(cs) - min(cs) > 3:
                    continue
                best[col] = d
                if rec(i + 1, used | {d}, occ | o):
                    return True
            return False
        if not rec(0, frozenset(), frozenset()):
            return None
        return {col: (best[col], [(a - best[col][0], b - best[col][1]) for a, b in cellsof[col]])
                for col in others}

    offs = None
    for dotc in pool + [x for x in fg if x not in pool]:
        offs = solve(dotc)
        if offs is not None:
            break

    allo = [(0, 0)] + [o for col in offs for o in offs[col][1]]
    mr = min(o[0] for o in allo); mc = min(o[1] for o in allo)
    h = max(o[0] for o in allo) - mr + 1
    w = max(o[1] for o in allo) - mc + 1
    lr, lc = -mr, -mc  # dot location in the assembled frame

    ops, sels = [], []
    # Crop to the frame of one object that sits fully inside I: that object
    # (and its dot) is already in place; the rest is brought in around it.
    anchor = None
    for col in sorted(offs):
        d = offs[col][0]
        r0, c0 = d[0] - lr, d[1] - lc
        if r0 >= 0 and c0 >= 0 and r0 + h <= hi and c0 + w <= wi:
            anchor = (r0, c0); break
    if anchor is None:
        anchor = (0, 0)
    r0, c0 = anchor
    ops.append(33); sels.append([r0, c0, h - 1, w - 1])
    G = I[r0:r0 + h, c0:c0 + w].copy()

    def paint_rects(col, cells):
        cs = set(cells)
        runs = []
        for r in sorted({a for a, _ in cs}):
            cols_ = sorted(b for a, b in cs if a == r)
            s = cols_[0]; p = s
            for b in cols_[1:] + [None]:
                if b is not None and b == p + 1:
                    p = b; continue
                runs.append((r, s, p))
                if b is not None:
                    s = p = b
        rects = []
        for r, s, e in runs:
            for rc in rects:
                if rc[1] == s and rc[2] == e and rc[3] == r - 1:
                    rc[3] = r; break
            else:
                rects.append([r, s, e, r])
        for ra, s, e, rb in rects:
            if np.all(G[ra:rb + 1, s:e + 1] == col):
                continue  # already in place (anchor object) -> no op
            G[ra:rb + 1, s:e + 1] = col
            ops.append(int(col)); sels.append([ra, s, rb - ra, e - s])

    # the shared dot
    paint_rects(dotc, [(lr, lc)])
    # bring every colour's piece into the frame, aligned on the shared dot
    for col in sorted(offs):
        paint_rects(col, [(lr + a, lc + b) for a, b in offs[col][1]])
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
                        f"num_examples+1 ({num_examples + 1}) for task 137eaa0f"
                    )
                if instance_plan is not None:
                    if len(instance_plan) != num_examples + 1:
                        raise ValueError(
                            f"instance_plan length {len(instance_plan)} != "
                            f"num_examples+1 ({num_examples + 1}) for task 137eaa0f"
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
                                f"for task 137eaa0f"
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
                    f"Failed to build a complete episode for task 137eaa0f "
                    f"after 5 attempts"
                )

            dataset.append((ex_in, ex_out, pr_in, pr_out, {
                "id":         f"137eaa0f-rearc-llm_{_sn + 1}",
                "concept":    "RE-ARC LLM",
                "operations": ops,
                "selections": sels,
            }))

        return dataset
