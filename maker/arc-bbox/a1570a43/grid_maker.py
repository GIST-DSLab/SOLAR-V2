"""
ARC Task: a1570a43 (RE-ARC) — LLM-generated grid_maker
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
from random import randint, choice, sample
from dsl import *
from utils import unifint


def sample_colors(num_examples=None) -> dict:
    cols = list(range(10))
    bgc, dotc = random.sample(cols, 2)
    return {"bgc": bgc, "dotc": dotc}


def generate(diff_lb, diff_ub, max_h, max_w, bgc, dotc, **kwargs) -> dict:
    cols = interval(0, 10, 1)
    h = unifint(diff_lb, diff_ub, (4, max_h))
    w = unifint(diff_lb, diff_ub, (4, max_w))
    oh = unifint(diff_lb, diff_ub, (3, h))
    ow = unifint(diff_lb, diff_ub, (3, w))
    loci = randint(0, h - oh)
    locj = randint(0, w - ow)
    crns = {(loci, locj), (loci + oh - 1, locj), (loci, locj + ow - 1), (loci + oh - 1, locj + ow - 1)}
    cands = shift(asindices(canvas(-1, (oh - 2, ow - 2))), (loci + 1, locj + 1))
    remcols = remove(bgc, remove(dotc, cols))
    numc = unifint(diff_lb, diff_ub, (1, 8))
    ccols = sample(remcols, numc)
    gipro = canvas(bgc, (h, w))
    gipro = fill(gipro, dotc, crns)
    sp = choice(totuple(cands))
    obj = {sp}
    cands = remove(sp, cands)
    ncells = unifint(diff_lb, diff_ub, (oh + ow - 5, max(oh + ow - 5, ((oh - 2) * (ow - 2)) // 2)))
    for k in range(ncells - 1):
        obj.add(choice(totuple((cands - obj) & mapply(neighbors, obj))))
    while shape(obj) != (oh - 2, ow - 2):
        obj.add(choice(totuple((cands - obj) & mapply(neighbors, obj))))
    obj = {(choice(ccols), ij) for ij in obj}
    go = paint(gipro, obj)
    nperts = unifint(diff_lb, diff_ub, (1, max(h, w)))
    k = 0
    fullinds = asindices(go)
    while ulcorner(obj) == (loci + 1, locj + 1) or k < nperts:
        k += 1
        options = sfilter(
            neighbors((0, 0)),
            lambda ij: len(crns & shift(toindices(obj), ij)) == 0 and
            shift(toindices(obj), ij).issubset(fullinds)
        )
        direc = choice(totuple(options))
        obj = shift(obj, direc)
    gi = paint(gipro, obj)
    return {"input": gi, "output": go}


def derive_operations(I, O, examples=None):
    I = np.asarray(I, dtype=int)
    O = np.asarray(O, dtype=int)
    H, W = I.shape
    inputs = [I] + [np.asarray(e[0], dtype=int) for e in (examples or [])]

    # background: the canvas colour shared by all inputs of the episode
    cnt = Counter()
    for g in inputs:
        cnt.update(Counter(g.flatten().tolist()))
    common = set(range(10))
    for g in inputs:
        common &= set(np.unique(g).tolist())
    bgc = max(common, key=lambda c: cnt[c]) if common else Counter(I.flatten().tolist()).most_common(1)[0][0]

    def frame_of(g, c):
        cells = list(zip(*np.where(g == c)))
        if len(cells) != 4:
            return None
        rs = sorted({r for r, _ in cells}); cs = sorted({q for _, q in cells})
        if len(rs) != 2 or len(cs) != 2 or rs[1] - rs[0] < 2 or cs[1] - cs[0] < 2:
            return None
        if set(cells) != {(rs[0], cs[0]), (rs[0], cs[1]), (rs[1], cs[0]), (rs[1], cs[1])}:
            return None
        return rs[0], cs[0], rs[1], cs[1]

    def fits(g, c):
        fr = frame_of(g, c)
        if fr is None:
            return False
        r0, c0, r1, c1 = fr
        m = (g != bgc) & (g != c)
        if not m.any():
            return False
        rr, cc = np.where(m)
        return (rr.max() - rr.min() + 1, cc.max() - cc.min() + 1) == (r1 - r0 - 1, c1 - c0 - 1)

    # corner-dot colour: 4 cells at rectangle corners whose interior matches the object's bbox
    cands = [c for c in range(10) if c != bgc and all(fits(g, c) for g in inputs)]
    if not cands:
        cands = [c for c in range(10) if c != bgc and fits(I, c)]
    dotc = cands[0]
    r0, c0, r1, c1 = frame_of(I, dotc)
    corners = {(r0, c0), (r0, c1), (r1, c0), (r1, c1)}
    objm = (I != bgc) & (I != dotc)
    rr, cc = np.where(objm)
    sr, sc = int(rr.min()), int(cc.min())
    oh, ow = int(rr.max()) - sr + 1, int(cc.max()) - sc + 1
    tr, tc = r0 + 1, c0 + 1          # object's bbox goes just inside the frame
    dr, dc = tr - sr, tc - sc

    ops, sels = [], []
    has_zero = bool(((I == 0) & objm).any())

    def bbox_cells(r, c):
        return {(r + i, c + j) for i in range(oh) for j in range(ow)}

    def path(order):
        pos = [(sr, sc)]
        r, c = sr, sc
        for leg in order:
            if leg == "V":
                for _ in range(abs(dr)):
                    r += 1 if dr > 0 else -1; pos.append((r, c))
            else:
                for _ in range(abs(dc)):
                    c += 1 if dc > 0 else -1; pos.append((r, c))
        return pos

    order = None
    if bgc == 0 or not has_zero:
        for cand in (("V", "H"), ("H", "V")):
            if all(not (bbox_cells(r, c) & corners) for r, c in path(cand)):
                order = cand
                break

    if order is not None:
        # Rectangle = object bbox: holds only object + background along the whole path.
        r, c = sr, sc
        for leg in order:
            n = abs(dr) if leg == "V" else abs(dc)
            if n == 0:
                continue
            lr, lc = r, c
            for _ in range(n):
                if leg == "V":
                    ops.append(21 if dr > 0 else 20)
                else:
                    ops.append(22 if dc > 0 else 23)
                sels.append([int(x) for x in [r, c, oh - 1, ow - 1]])
                if leg == "V":
                    r += 1 if dr > 0 else -1
                else:
                    c += 1 if dc > 0 else -1
            if bgc != 0:
                # each re-grabbed step leaves one trailing 0 line: repair the swept strip
                if leg == "V":
                    k = n
                    vr = lr if dr > 0 else lr + oh - k
                    ops.append(bgc); sels.append([int(x) for x in [vr, lc, k - 1, ow - 1]])
                else:
                    k = n
                    vc = lc if dc > 0 else lc + ow - k
                    ops.append(bgc); sels.append([int(x) for x in [lr, vc, oh - 1, k - 1]])
    else:
        # Rectangle can't isolate the object along a Move path: erase + copy/paste.
        G = I.copy()
        inner = [p for p in corners if sr <= p[0] < sr + oh and sc <= p[1] < sc + ow]
        if inner:
            cr, cq = inner[0]
            rects = []
            if cr > sr: rects.append((sr, sc, cr - sr, ow))
            if cq > sc: rects.append((cr, sc, 1, cq - sc))
            if cq < sc + ow - 1: rects.append((cr, cq + 1, 1, sc + ow - 1 - cq))
            if cr < sr + oh - 1: rects.append((cr + 1, sc, sr + oh - 1 - cr, ow))
        else:
            rects = [(sr, sc, oh, ow)]
        for (a, b, hh, ww) in rects:
            if (G[a:a + hh, b:b + ww] != bgc).any():
                ops.append(bgc); sels.append([int(x) for x in [a, b, hh - 1, ww - 1]])
                G[a:a + hh, b:b + ww] = bgc
        for (a, b, hh, ww) in rects:
            src = I[a:a + hh, b:b + ww]
            reg = G[a + dr:a + dr + hh, b + dc:b + dc + ww]
            new = np.where(src != 0, src, reg)
            if (new != reg).any():
                ops.append(28); sels.append([int(x) for x in [a, b, hh - 1, ww - 1]])
                ops.append(30); sels.append([int(x) for x in [a + dr, b + dc, 0, 0]])
                G[a + dr:a + dr + hh, b + dc:b + dc + ww] = new
        if bgc != 0 and has_zero:
            # object cells of colour 0 are skipped by Paste: paint them, row run by row run
            for i in range(oh):
                j = 0
                while j < ow:
                    if objm[sr + i, sc + j] and I[sr + i, sc + j] == 0:
                        k = j
                        while k + 1 < ow and objm[sr + i, sc + k + 1] and I[sr + i, sc + k + 1] == 0:
                            k += 1
                        ops.append(0); sels.append([int(x) for x in [sr + i + dr, sc + j + dc, 0, k - j]])
                        j = k + 1
                    else:
                        j += 1

    ops.append(34); sels.append([int(x) for x in [0, 0, H - 1, W - 1]])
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
                        f"num_examples+1 ({num_examples + 1}) for task a1570a43"
                    )
                if instance_plan is not None:
                    if len(instance_plan) != num_examples + 1:
                        raise ValueError(
                            f"instance_plan length {len(instance_plan)} != "
                            f"num_examples+1 ({num_examples + 1}) for task a1570a43"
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
                                f"for task a1570a43"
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
                    f"Failed to build a complete episode for task a1570a43 "
                    f"after 5 attempts"
                )

            dataset.append((ex_in, ex_out, pr_in, pr_out, {
                "id":         f"a1570a43-rearc-llm_{_sn + 1}",
                "concept":    "RE-ARC LLM",
                "operations": ops,
                "selections": sels,
            }))

        return dataset
