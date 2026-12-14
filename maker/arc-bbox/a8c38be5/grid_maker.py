"""
ARC Task: a8c38be5 (RE-ARC) — LLM-generated grid_maker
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
    cols = list(range(10))
    bgc, sqc = random.sample(cols, 2)
    return {"bgc": bgc, "sqc": sqc}


def generate(diff_lb, diff_ub, max_h, max_w, bgc=None, sqc=None, **kw) -> dict:
    cols = interval(0, 10, 1)
    if bgc is None or sqc is None:
        bgc, sqc = sample(cols, 2)
    goh = unifint(diff_lb, diff_ub, (9, min(20, max_h - 4)))
    gow = unifint(diff_lb, diff_ub, (9, min(20, max_w - 4)))
    h = unifint(diff_lb, diff_ub, (goh + 4, max_h))
    w = unifint(diff_lb, diff_ub, (gow + 4, max_w))
    remcols = remove(bgc, remove(sqc, cols))
    numc = unifint(diff_lb, diff_ub, (1, 8))
    ccols = sample(remcols, numc)
    go = canvas(sqc, (goh, gow))
    go = fill(go, bgc, box(asindices(go)))
    loci1 = randint(2, goh - 7)
    loci2 = randint(loci1 + 4, goh - 3)
    locj1 = randint(2, gow - 7)
    locj2 = randint(locj1 + 4, gow - 3)
    f1 = hfrontier((loci1, 0))
    f2 = hfrontier((loci2, 0))
    f3 = vfrontier((0, locj1))
    f4 = vfrontier((0, locj2))
    fs = f1 | f2 | f3 | f4
    go = fill(go, sqc, fs)
    go = fill(go, bgc, {((loci1 + loci2) // 2, 1)})
    go = fill(go, bgc, {((loci1 + loci2) // 2, gow - 2)})
    go = fill(go, bgc, {(1, (locj1 + locj2) // 2)})
    go = fill(go, bgc, {(goh - 2, (locj1 + locj2) // 2)})
    objs = objects(go, T, F, T)
    objs = merge(set(recolor(choice(ccols), obj) for obj in objs))
    go = paint(go, objs)
    gi = go
    hdelt = h - goh
    hdelt1 = randint(1, hdelt - 3)
    hdelt2 = randint(1, hdelt - hdelt1 - 2)
    hdelt3 = randint(1, hdelt - hdelt1 - hdelt2 - 1)
    hdelt4 = hdelt - hdelt1 - hdelt2 - hdelt3
    wdelt = w - gow
    wdelt1 = randint(1, wdelt - 3)
    wdelt2 = randint(1, wdelt - wdelt1 - 2)
    wdelt3 = randint(1, wdelt - wdelt1 - wdelt2 - 1)
    wdelt4 = wdelt - wdelt1 - wdelt2 - wdelt3
    gi = gi[:loci2] + repeat(repeat(bgc, gow), hdelt2) + gi[loci2:]
    gi = gi[:loci1 + 1] + repeat(repeat(bgc, gow), hdelt3) + gi[loci1 + 1:]
    gi = repeat(repeat(bgc, gow), hdelt1) + gi + repeat(repeat(bgc, gow), hdelt4)
    gi = dmirror(gi)
    gi = gi[:locj2] + repeat(repeat(bgc, h), wdelt2) + gi[locj2:]
    gi = gi[:locj1 + 1] + repeat(repeat(bgc, h), wdelt3) + gi[locj1 + 1:]
    gi = repeat(repeat(bgc, h), wdelt1) + gi + repeat(repeat(bgc, h), wdelt4)
    gi = dmirror(gi)
    nswitcheroos = unifint(diff_lb, diff_ub, (0, 10))
    if choice((True, False)):
        gi = gi[loci1 + hdelt1 + 1:] + gi[:loci1 + hdelt1 + 1]
    if choice((True, False)):
        gi = dmirror(gi)
        gi = gi[locj1 + wdelt1 + 1:] + gi[:locj1 + wdelt1 + 1]
        gi = dmirror(gi)
    for k in range(nswitcheroos):
        o = asobject(gi)
        tmpc = canvas(bgc, (h + 12, w + 12))
        tmpc = paint(tmpc, shift(o, (6, 6)))
        objs = objects(tmpc, F, T, T)
        objs = apply(rbind(shift, (-6, -6)), objs)
        mpr = dict()
        for obj in objs:
            shp = shape(obj)
            if shp in mpr:
                mpr[shp].append(obj)
            else:
                mpr[shp] = [obj]
        if max([len(x) for x in mpr.values()]) == 1:
            break
        ress = [(kk, v) for kk, v in mpr.items() if len(v) > 1]
        res, abc = choice(ress)
        a, b = sample(abc, 2)
        ulca = ulcorner(a)
        ulcb = ulcorner(b)
        ap = shift(normalize(a), ulcb)
        bp = shift(normalize(b), ulca)
        gi = paint(gi, ap | bp)
    nshifts = unifint(diff_lb, diff_ub, (0, 30))
    for k in range(nshifts):
        o = asobject(gi)
        tmpc = canvas(bgc, (h + 12, w + 12))
        tmpc = paint(tmpc, shift(o, (6, 6)))
        objs = objects(tmpc, F, F, T)
        objs = apply(rbind(shift, (-6, -6)), objs)
        objs = sfilter(objs, compose(flip, rbind(bordering, gi)))
        if len(objs) == 0:
            break
        obj = choice(totuple(objs))
        direc1 = (randint(-1, 1), randint(-1, 1))
        direc2 = position({(h // 2, w // 2)}, {center(obj)})
        direc = choice((direc1, direc2))
        gi = fill(gi, bgc, obj)
        gi = paint(gi, shift(obj, direc))
    mfs = (identity, dmirror, cmirror, vmirror, hmirror, rot90, rot180, rot270)
    nmfs = choice((1, 2))
    for fn in sample(mfs, nmfs):
        gi = fn(gi)
        go = fn(go)
    # keep only instances whose 8 border segments are recoverable and reassemble to go
    if _find_segments(np.array(gi, dtype=int), bgc) is None:
        raise ValueError("segments not recoverable")
    if _derive_grid(np.array(gi, dtype=int), bgc) != [list(r) for r in go]:
        raise ValueError("reconstruction mismatch")
    return {"input": gi, "output": go}


def _components(I):
    H, W = I.shape
    seen = np.zeros((H, W), bool)
    comps = []
    for r in range(H):
        for c in range(W):
            if seen[r, c]:
                continue
            col = I[r, c]
            stack = [(r, c)]
            seen[r, c] = True
            cells = []
            while stack:
                y, x = stack.pop()
                cells.append((y, x))
                for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    ny, nx = y + dy, x + dx
                    if 0 <= ny < H and 0 <= nx < W and not seen[ny, nx] and I[ny, nx] == col:
                        seen[ny, nx] = True
                        stack.append((ny, nx))
            comps.append((int(col), set(cells)))
    return comps


def _bg_sq(I, bgc=None):
    cnt = Counter(I.flatten().tolist())
    if bgc is None:
        bgc = cnt.most_common(1)[0][0]
    rest = [(n, c) for c, n in cnt.items() if c != bgc]
    sqc = max(rest)[1]
    return bgc, sqc


def _classify(cells):
    rs = [r for r, _ in cells]; cs = [c for _, c in cells]
    r0, r1, c0, c1 = min(rs), max(rs), min(cs), max(cs)
    S = set(cells)
    top = {(r0, c) for c in range(c0, c1 + 1)}
    bot = {(r1, c) for c in range(c0, c1 + 1)}
    lef = {(r, c0) for r in range(r0, r1 + 1)}
    rig = {(r, c1) for r in range(r0, r1 + 1)}
    ul, ur, ll, lr = (r0, c0), (r0, c1), (r1, c0), (r1, c1)
    if S == top | lef:
        return "ul"
    if S == top | rig:
        return "ur"
    if S == bot | lef:
        return "ll"
    if S == bot | rig:
        return "lr"
    def cnt_row(r): return sum(1 for (y, x) in S if y == r)
    def cnt_col(c): return sum(1 for (y, x) in S if x == c)
    if top <= S and lr not in S and ll not in S and cnt_row(r1) == 1:
        return "top"
    if bot <= S and ur not in S and ul not in S and cnt_row(r0) == 1:
        return "bottom"
    if lef <= S and ur not in S and lr not in S and cnt_col(c1) == 1:
        return "left"
    if rig <= S and ul not in S and ll not in S and cnt_col(c0) == 1:
        return "right"
    return None


def _find_segments(I, bgc=None):
    bgc, sqc = _bg_sq(I, bgc)
    segs = {}
    for col, cells in _components(I):
        if col in (bgc, sqc):
            continue
        k = _classify(cells)
        if k is None:
            continue
        if k in segs:
            return None
        segs[k] = (col, cells)
    if len(segs) != 8:
        return None
    return bgc, sqc, segs


def _bbox(cells):
    rs = [r for r, _ in cells]; cs = [c for _, c in cells]
    return min(rs), min(cs), max(rs) - min(rs) + 1, max(cs) - min(cs) + 1


def _layout(segs):
    hw = {k: _bbox(v[1])[2:] for k, v in segs.items()}
    H = hw["ul"][0] + hw["ll"][0] + hw["left"][0] + 2
    W = hw["ul"][1] + hw["ur"][1] + hw["top"][1] + 2
    dest = {
        "ul": (0, 0),
        "ur": (0, W - hw["ur"][1]),
        "ll": (H - hw["ll"][0], 0),
        "lr": (H - hw["lr"][0], W - hw["lr"][1]),
        "left": (hw["ul"][0] + 1, 0),
        "top": (0, hw["ul"][1] + 1),
        "right": (hw["ur"][0] + 1, W - hw["right"][1]),
        "bottom": (H - hw["bottom"][0], hw["ll"][1] + 1),
    }
    return H, W, dest


def _derive_grid(I, bgc=None):
    bgc, sqc, segs = _find_segments(I, bgc)
    H, W, dest = _layout(segs)
    G = [[sqc] * W for _ in range(H)]
    for k, (col, cells) in segs.items():
        r0, c0, _, _ = _bbox(cells)
        dr, dc = dest[k]
        for r, c in cells:
            G[r - r0 + dr][c - c0 + dc] = col
    return G


def _rects(cells):
    left = set(cells)
    rects = []
    while left:
        r, c = min(left)
        cw = 0
        while (r, c + cw) in left:
            cw += 1
        rh = 0
        while (r + rh, c) in left:
            rh += 1
        if cw >= rh:
            rect = [(r, c + i) for i in range(cw)]
            rects.append([r, c, 0, cw - 1])
        else:
            rect = [(r + i, c) for i in range(rh)]
            rects.append([r, c, rh - 1, 0])
        left -= set(rect)
    return rects


def derive_operations(I, O, examples=None):
    I = np.asarray(I, dtype=int)
    bgc = None
    if examples:
        # background is shared by every input of the episode: majority colour over demos + I
        cnt = Counter()
        for ei, _ in examples:
            cnt.update(np.asarray(ei).flatten().tolist())
        cnt.update(I.flatten().tolist())
        bgc = cnt.most_common(1)[0][0]
    bgc, sqc, segs = _find_segments(I, bgc)
    H, W, dest = _layout(segs)
    ops, sels = [], []
    # 1. resize canvas to the assembled frame size (corner+edge+corner heights/widths + 2 joints)
    ops.append(33); sels.append([0, 0, H - 1, W - 1])
    # 2. lay the square's interior colour over the whole new canvas (full rectangle intended)
    ops.append(sqc); sels.append([0, 0, H - 1, W - 1])
    order = ["ul", "top", "ur", "right", "lr", "bottom", "ll", "left"]
    for k in order:
        col, cells = segs[k]
        r0, c0, bh, bw = _bbox(cells)
        dr, dc = dest[k]
        block = I[r0:r0 + bh, c0:c0 + bw]
        clean = all(block[r - r0, c - c0] == (col if (r, c) in cells else sqc)
                    for r in range(r0, r0 + bh) for c in range(c0, c0 + bw))
        if clean and col != 0:
            # the segment's bbox holds only the segment + interior colour: copy the full
            # rectangle from the input and paste it at the piece's slot in the frame
            ops.append(28); sels.append([r0, c0, bh - 1, bw - 1])
            ops.append(30); sels.append([dr, dc, 0, 0])
        else:
            # colour 0 (not copyable) or contaminated bbox: paint the segment's runs directly
            shifted = [(r - r0 + dr, c - c0 + dc) for r, c in cells]
            for rect in _rects(shifted):
                ops.append(col); sels.append(rect)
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
                        f"num_examples+1 ({num_examples + 1}) for task a8c38be5"
                    )
                if instance_plan is not None:
                    if len(instance_plan) != num_examples + 1:
                        raise ValueError(
                            f"instance_plan length {len(instance_plan)} != "
                            f"num_examples+1 ({num_examples + 1}) for task a8c38be5"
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
                                f"for task a8c38be5"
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
                    f"Failed to build a complete episode for task a8c38be5 "
                    f"after 5 attempts"
                )

            dataset.append((ex_in, ex_out, pr_in, pr_out, {
                "id":         f"a8c38be5-rearc-llm_{_sn + 1}",
                "concept":    "RE-ARC LLM",
                "operations": ops,
                "selections": sels,
            }))

        return dataset
