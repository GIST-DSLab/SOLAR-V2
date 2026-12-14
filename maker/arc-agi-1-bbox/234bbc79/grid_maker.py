"""
ARC Task: 234bbc79 (RE-ARC) — LLM-generated grid_maker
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
    bgc, dotc = random.sample(cols, 2)
    return {"bgc": bgc, "dotc": dotc}


def generate(diff_lb, diff_ub, max_h, max_w, bgc=None, dotc=None) -> dict:
    cols = interval(0, 10, 1)
    if bgc is None or dotc is None:
        bgc, dotc = sample(cols, 2)
    maxh = max(5, min(30, max_h))
    maxw_snake = max(6, min(20, max_w))
    maxfull = max(6, min(30, max_w))
    while True:
        h = unifint(diff_lb, diff_ub, (5, maxh))
        w = unifint(diff_lb, diff_ub, (6, maxw_snake))
        remcols = difference(cols, (bgc, dotc))
        go = canvas(bgc, (h, 30))
        ncols = unifint(diff_lb, diff_ub, (1, 8))
        ccols = sample(remcols, ncols)
        spi = randint(0, h - 1)
        snek = [(spi, 0)]
        go = fill(go, dotc, {(spi, 0)})
        while True:
            previ, prevj = snek[-1]
            if prevj == w - 1:
                if choice((True, False, False)):
                    break
            options = []
            if previ < h - 1:
                if go[previ + 1][prevj] == bgc:
                    options.append((previ + 1, prevj))
            if previ > 0:
                if go[previ - 1][prevj] == bgc:
                    options.append((previ - 1, prevj))
            if prevj < w - 1:
                options.append((previ, prevj + 1))
            if len(options) == 0:
                break
            loc = choice(options)
            snek.append(loc)
            go = fill(go, dotc, {loc})
        objs = []
        cobj = []
        for idx, cel in enumerate(snek):
            if len(cobj) > 2 and width(frozenset(cobj)) > 1 and snek[idx - 1] == add(cel, (0, -1)):
                objs.append(cobj)
                cobj = [cel]
            else:
                cobj.append(cel)
        if len(objs) == 0:
            continue
        objs[-1] += cobj
        nobjs = len(objs)
        if nobjs < 2:
            continue
        ntokeep = unifint(diff_lb, diff_ub, (2, nobjs))
        ntorem = nobjs - ntokeep
        for k in range(ntorem):
            idx = randint(0, len(objs) - 2)
            objs = objs[:idx] + [objs[idx] + objs[idx + 1]] + objs[idx + 2:]
        inobjs = []
        for idx, obj in enumerate(objs):
            col = choice(ccols)
            go = fill(go, col, set(obj))
            centerpart = recolor(col, set(obj[1:-1]))
            leftpart = {(dotc if idx > 0 else col, obj[0])}
            rightpart = {(dotc if idx < len(objs) - 1 else col, obj[-1])}
            inobj = centerpart | leftpart | rightpart
            inobjs.append(inobj)
        spacings = [1 for idx in range(len(inobjs) - 1)]
        if w > maxfull:
            continue
        fullw = unifint(diff_lb, diff_ub, (w, maxfull))
        for k in range(fullw - w - len(inobjs) - 1):
            idx = randint(0, len(spacings) - 1)
            spacings[idx] += 1
        lspacings = [0] + spacings
        gi = canvas(bgc, (h, fullw))
        ofs = 0
        for i, (lsp, obj) in enumerate(zip(lspacings, inobjs)):
            obj = set(obj)
            if i == 0:
                ulc = ulcorner(obj)
            else:
                ulci = randint(0, h - height(obj))
                ulcj = ofs + lsp
                ulc = (ulci, ulcj)
            ofs += width(obj) + lsp
            plcd = shift(normalize(obj), ulc)
            gi = paint(gi, plcd)
        # every piece must be fully on the canvas, with background to its right
        if ofs > fullw - 1:
            continue
        if sum(1 for row in gi for v in row if v != bgc) != len(snek):
            continue
        break
    ins = size(merge(fgpartition(gi)))
    while True:
        go2 = dmirror(dmirror(go)[:-1])
        if size(sfilter(asobject(go2), lambda cij: cij[0] != bgc)) < ins:
            break
        else:
            go = go2
    return {'input': gi, 'output': go}


def _components(G, bgc):
    hh, ww = G.shape
    seen = np.zeros((hh, ww), bool)
    comps = []
    for r in range(hh):
        for c in range(ww):
            if G[r, c] == bgc or seen[r, c]:
                continue
            stack = [(r, c)]
            seen[r, c] = True
            cells = []
            while stack:
                a, b = stack.pop()
                cells.append((a, b))
                for da, db in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    x, y = a + da, b + db
                    if 0 <= x < hh and 0 <= y < ww and not seen[x, y] and G[x, y] != bgc:
                        seen[x, y] = True
                        stack.append((x, y))
            comps.append(cells)
    return comps


def _dot_candidates(G, bgc):
    comps = _components(G, bgc)
    cands = set()
    for col in set(G.flatten().tolist()) - {bgc}:
        if all(sum(1 for (r, c) in cs if G[r, c] == col) in (1, 2) for cs in comps):
            cands.add(col)
    return cands


def _rects(cells):
    """Split a cell set into rectangles: row runs, merged down while identical."""
    cells = set(cells)
    runs = {}
    for r in sorted({r for r, _ in cells}):
        cs = sorted(c for rr, c in cells if rr == r)
        seg = []
        for c in cs:
            if seg and c == seg[-1] + 1:
                seg.append(c)
            else:
                if seg:
                    runs.setdefault(r, []).append((seg[0], seg[-1]))
                seg = [c]
        if seg:
            runs.setdefault(r, []).append((seg[0], seg[-1]))
    out = []
    used = set()
    for r in sorted(runs):
        for run in runs[r]:
            if (r, run) in used:
                continue
            r2 = r
            while (r2 + 1) in runs and run in runs[r2 + 1] and (r2 + 1, run) not in used:
                r2 += 1
                used.add((r2, run))
            used.add((r, run))
            out.append([r, run[0], r2 - r, run[1] - run[0]])
    return out


def _sim_move(G, rect, dr, dc):
    """ARCLE bbox Move emulation (transparent paste of nonzero cells)."""
    r, c, hh, ww = rect
    patch = G[r:r + hh + 1, c:c + ww + 1].copy()
    G[r:r + hh + 1, c:c + ww + 1] = 0
    H, W = G.shape
    for i in range(hh + 1):
        for j in range(ww + 1):
            v = patch[i, j]
            x, y = r + i + dr, c + j + dc
            if v != 0 and 0 <= x < H and 0 <= y < W:
                G[x, y] = v


def _sim_run(I, ops, sels):
    G = I.copy()
    for op, (r, c, hh, ww) in zip(ops, sels):
        if op <= 9:
            G[r:r + hh + 1, c:c + ww + 1] = op
        elif 20 <= op <= 23:
            d = {20: (-1, 0), 21: (1, 0), 22: (0, 1), 23: (0, -1)}[op]
            _sim_move(G, [r, c, hh, ww], d[0], d[1])
        elif op == 33:
            G = G[r:r + hh + 1, c:c + ww + 1].copy()
    return G


def derive_operations(I, O, examples=None):
    I = np.asarray(I, dtype=int)
    hi, wi = I.shape
    grids = [I] + ([np.asarray(e[0], dtype=int) for e in examples] if examples else [])

    # background: the generator paints one fixed episode colour as canvas
    cnt = Counter()
    for g in grids:
        cnt.update(g.flatten().tolist())
    bgc = cnt.most_common(1)[0][0]

    # connector-dot colour: occurs once or twice in every piece (episode-fixed)
    cands = None
    for g in grids:
        cs = _dot_candidates(g, bgc)
        cands = cs if cands is None else (cands & cs)
    if not cands:
        cands = _dot_candidates(I, bgc)
    Icnt = Counter(I.flatten().tolist())
    dotc = min(cands, key=lambda c: (Icnt.get(c, 0), c))

    pieces = sorted(_components(I, bgc), key=lambda cs: min(c for _, c in cs))
    n = len(pieces)

    ops, sels = [], []
    G = I.copy()

    def emit(op, sel):
        ops.append(op); sels.append(list(sel))

    def paint_cells(color, cells):
        for rect in _rects(cells):
            emit(color, rect)
            r, c, hh, ww = rect
            G[r:r + hh + 1, c:c + ww + 1] = color

    # plan: every piece after the first slides so its left dot lands just right
    # of the previous piece's right dot
    plan = []
    prev_rdot = None
    for k, cells in enumerate(pieces):
        cmap = {p: int(I[p]) for p in cells}
        dots = [p for p in cells if I[p] == dotc]
        body = [v for v in cmap.values() if v != dotc]
        pcol = Counter(body).most_common(1)[0][0]
        if k == 0:
            dr = dc = 0
        else:
            ldot = min(dots, key=lambda p: p[1])
            dr = prev_rdot[0] - ldot[0]
            dc = prev_rdot[1] + 1 - ldot[1]
        moved = {(r + dr, c + dc): v for (r, c), v in cmap.items()}
        mdots = [(r + dr, c + dc) for (r, c) in dots]
        plan.append((cells, cmap, dr, dc, moved, mdots, pcol))
        if k < n - 1:
            prev_rdot = max(mdots, key=lambda p: p[1])
    Wout = max(c for p in plan for (_, c) in p[4]) + 1

    footprint = set()
    for p in plan:
        footprint |= set(p[4])

    for cells, cmap, dr, dc, moved, mdots, pcol in plan:
        if dr == 0 and dc == 0:
            continue
        r0 = min(r for r, _ in cells); r1 = max(r for r, _ in cells)
        c0 = min(c for _, c in cells); c1 = max(c for _, c in cells)
        if pcol == 0 and bgc != 0:
            # a colour-0 piece is invisible to Move/Paste (0 = "nothing"):
            # draw it at its joined position, then clear where it was
            paint_cells(0, [q for q in moved if G[q] != 0])
            paint_cells(bgc, [q for q in cells if q not in moved
                              and q[1] < Wout and G[q] != bgc])
            continue
        cr, cc = r0, c0
        rect_hw = (r1 - r0, c1 - c0)
        # slide vertically to the joining row, then left until the dots meet
        for _ in range(abs(dr)):
            step = 1 if dr > 0 else -1
            emit(21 if dr > 0 else 20, [cr, cc, *rect_hw])
            _sim_move(G, [cr, cc, *rect_hw], step, 0)
            cr += step
        for _ in range(abs(dc)):
            step = 1 if dc > 0 else -1
            emit(22 if dc > 0 else 23, [cr, cc, *rect_hw])
            _sim_move(G, [cr, cc, *rect_hw], 0, step)
            cc += step

    # trim the canvas to the assembled chain (full left block of the grid)
    emit(33, [0, 0, hi - 1, Wout - 1])
    G = G[:, :Wout].copy()

    # everything outside the assembled pieces goes back to background
    paint_cells(bgc, [(r, c) for r in range(hi) for c in range(Wout)
                      if (r, c) not in footprint and G[r, c] != bgc])

    # joined dots take their own piece's colour
    for cells, cmap, dr, dc, moved, mdots, pcol in plan:
        for q in sorted(mdots, key=lambda p: p[1]):
            if G[q] != pcol:
                emit(pcol, [q[0], q[1], 0, 0])
                G[q] = pcol

    # drop any paint op whose effect is entirely overwritten later
    target = _sim_run(I, ops, sels)
    changed = True
    while changed:
        changed = False
        for k in range(len(ops)):
            if ops[k] > 9:
                continue
            o2 = ops[:k] + ops[k + 1:]
            s2 = sels[:k] + sels[k + 1:]
            F = _sim_run(I, o2, s2)
            if F.shape == target.shape and np.array_equal(F, target):
                ops, sels = o2, s2
                changed = True
                break

    ops.append(34); sels.append([0, 0, hi - 1, Wout - 1])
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
                        f"num_examples+1 ({num_examples + 1}) for task 234bbc79"
                    )
                if instance_plan is not None:
                    if len(instance_plan) != num_examples + 1:
                        raise ValueError(
                            f"instance_plan length {len(instance_plan)} != "
                            f"num_examples+1 ({num_examples + 1}) for task 234bbc79"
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
                                f"for task 234bbc79"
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
                    f"Failed to build a complete episode for task 234bbc79 "
                    f"after 5 attempts"
                )

            dataset.append((ex_in, ex_out, pr_in, pr_out, {
                "id":         f"234bbc79-rearc-llm_{_sn + 1}",
                "concept":    "RE-ARC LLM",
                "operations": ops,
                "selections": sels,
            }))

        return dataset
