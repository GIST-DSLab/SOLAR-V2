"""
ARC Task: 5168d44c (RE-ARC) — LLM-generated grid_maker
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

DIRECTIONS = [(1, 0), (0, 1), (1, 1)]


def sample_colors(num_examples=None) -> dict:
    cols = list(range(10))
    bgc = random.choice(cols)
    # dot / box colours are moved as part of a rectangle; ARCLE treats 0 as
    # transparent inside Move, so keep the moving content non-zero.
    rem = [c for c in cols if c != bgc and c != 0]
    dotcol = random.choice(rem)
    boxcol = random.choice([c for c in rem if c != dotcol])
    n_ex = num_examples if num_examples else 3
    if n_ex >= len(DIRECTIONS):
        exs = [{"direc": d} for d in DIRECTIONS]
        exs += [{"direc": random.choice(DIRECTIONS)} for _ in range(n_ex - len(DIRECTIONS))]
        random.shuffle(exs)
    else:
        exs = [{"direc": d} for d in random.sample(DIRECTIONS, n_ex)]
    plan = exs + [dict(random.choice(exs))]
    return {"bgc": bgc, "dotcol": dotcol, "boxcol": boxcol, "instance_plan": plan}


def generate(diff_lb, diff_ub, max_h=30, max_w=30, bgc=0, dotcol=1, boxcol=2,
             direc=None, **kwargs) -> dict:
    if direc is None:
        direc = random.choice(DIRECTIONS)
    direc = tuple(direc)
    h = unifint(diff_lb, diff_ub, (7, max(7, max_h)))
    w = unifint(diff_lb, diff_ub, (7, max(7, max_w)))
    doth = unifint(diff_lb, diff_ub, (1, h // 3))
    dotw = unifint(diff_lb, diff_ub, (1, w // 3))
    borderh = unifint(diff_lb, diff_ub, (1, h // 4))
    borderw = unifint(diff_lb, diff_ub, (1, w // 4))
    dotloci = randint(0, h - doth - 1 if direc == (0, 1) else h - doth - borderh - 1)
    dotlocj = randint(0, w - dotw - 1 if direc == (1, 0) else w - dotw - borderw - 1)
    dotloc = (dotloci, dotlocj)
    gi = canvas(bgc, (h, w))
    dotshap = (doth, dotw)
    starterdot = backdrop(frozenset({dotloc, add(dotloc, decrement(dotshap))}))
    bordershap = (borderh, borderw)
    offset = add(multiply(direc, dotshap), multiply(direc, bordershap))
    itv = interval(-15, 16, 1)
    itv = apply(lbind(multiply, offset), itv)
    dots = mapply(lbind(shift, starterdot), itv)
    gi = fill(gi, dotcol, dots)
    protobx = backdrop(frozenset({
        (dotloci - borderh, dotlocj - borderw),
        (dotloci + doth + borderh - 1, dotlocj + dotw + borderw - 1),
    }))
    bx = protobx - starterdot
    bxshifted = shift(bx, offset)
    go = fill(gi, boxcol, bxshifted)
    gi = fill(gi, boxcol, bx)
    return {"input": gi, "output": go}


def _components(mask):
    h, w = mask.shape
    seen = np.zeros_like(mask, dtype=bool)
    comps = []
    for r in range(h):
        for c in range(w):
            if mask[r, c] and not seen[r, c]:
                stack = [(r, c)]
                seen[r, c] = True
                cells = []
                while stack:
                    a, b = stack.pop()
                    cells.append((a, b))
                    for na, nb in ((a + 1, b), (a - 1, b), (a, b + 1), (a, b - 1)):
                        if 0 <= na < h and 0 <= nb < w and mask[na, nb] and not seen[na, nb]:
                            seen[na, nb] = True
                            stack.append((na, nb))
                comps.append(cells)
    return comps


def _bbox(cells):
    rs = [r for r, _ in cells]
    cs = [c for _, c in cells]
    return min(rs), min(cs), max(rs), max(cs)


def _rects(cells):
    """Split a cell set into full rectangles (row runs merged downward)."""
    cells = set(cells)
    out = []
    while cells:
        r, c = min(cells)
        c1 = c
        while (r, c1 + 1) in cells:
            c1 += 1
        r1 = r
        while all((r1 + 1, x) in cells for x in range(c, c1 + 1)):
            r1 += 1
        for a in range(r, r1 + 1):
            for b in range(c, c1 + 1):
                cells.discard((a, b))
        out.append([r, c, r1 - r, c1 - c])
    return out


def _rect_cells(r0, c0, r1, c1, h, w):
    return {(a, b) for a in range(max(r0, 0), min(r1, h - 1) + 1)
            for b in range(max(c0, 0), min(c1, w - 1) + 1)}


def derive_operations(I, O=None, examples=None):
    I = np.asarray(I, dtype=int)
    h, w = I.shape
    colours = sorted(set(I.flatten().tolist()))

    # background: the most frequent colour whose occurrences span the whole grid
    def spans(c):
        rr, cc = np.where(I == c)
        return rr.min() == 0 and rr.max() == h - 1 and cc.min() == 0 and cc.max() == w - 1
    cand = [c for c in colours if spans(c)] or colours
    bgc = max(cand, key=lambda c: int((I == c).sum()))
    others = [c for c in colours if c != bgc]
    ncomp = {c: len(_components(I == c)) for c in others}
    boxcol = min(others, key=lambda c: ncomp[c])   # the single frame
    dotcol = [c for c in others if c != boxcol][0]  # the repeated dots

    box_cells = list(zip(*np.where(I == boxcol)))
    sr0, sc0, sr1, sc1 = _bbox(box_cells)            # visible box rectangle
    dots = [_bbox(cm) for cm in _components(I == dotcol)]
    inner = [d for d in dots if sr0 <= d[0] and d[2] <= sr1 and sc0 <= d[1] and d[3] <= sc1][0]
    ir, ic = inner[0], inner[1]
    dh, dw = inner[2] - inner[0] + 1, inner[3] - inner[1] + 1

    same_col = len({d[1] for d in dots}) == 1
    same_row = len({d[0] for d in dots}) == 1
    if same_col:
        fwd = [d for d in dots if d[0] > ir]
    elif same_row:
        fwd = [d for d in dots if d[1] > ic]
    else:
        fwd = [d for d in dots if d[0] > ir and d[1] > ic]
    nxt = min(fwd, key=lambda d: (d[0] - ir) + (d[1] - ic))
    dr, dc = nxt[0] - ir, nxt[1] - ic

    ops, sels = [], []
    # Slide the frame (with the dot it encloses) onto the next dot, one cell per step.
    # The rectangle holds only frame + enclosed dot, so Move acts on exactly that.
    cur = [sr0, sc0, sr1, sc1]
    touched = _rect_cells(*cur, h, w)
    for op, ddr, ddc, n in ((21, 1, 0, dr), (22, 0, 1, dc)):
        for _ in range(n):
            ops.append(op)
            sels.append([cur[0], cur[1], cur[2] - cur[0], cur[3] - cur[1]])
            cur = [cur[0] + ddr, cur[1] + ddc,
                   min(cur[2] + ddr, h - 1), min(cur[3] + ddc, w - 1)]
            touched |= _rect_cells(*cur, h, w)
    moved = _rect_cells(*cur, h, w)

    # full frame at its destination (border thickness = spacing - dot size)
    if dr > 0:
        bh = dr - dh
        fr0, fr1 = ir - bh + dr, ir + dh + bh - 1 + dr
    else:
        fr0, fr1 = sr0, sr1
    if dc > 0:
        bw = dc - dw
        fc0, fc1 = ic - bw + dc, ic + dw + bw - 1 + dc
    else:
        fc0, fc1 = sc0, sc1
    frame = _rect_cells(fr0, fc0, fr1, fc1, h, w)
    dot_src = _rect_cells(ir, ic, inner[2], inner[3], h, w)

    vacated = touched - moved           # these cells were left at 0 by the slide
    if bgc != 0:
        for rc in _rects(vacated - frame - dot_src):
            ops.append(bgc); sels.append(rc)
    # the dot the frame used to enclose stays where it was
    ops.append(dotcol); sels.append([ir, ic, dh - 1, dw - 1])
    # frame parts that were clipped off the grid at the source
    for rc in _rects(frame - moved):
        ops.append(boxcol); sels.append(rc)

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
                        f"num_examples+1 ({num_examples + 1}) for task 5168d44c"
                    )
                if instance_plan is not None:
                    if len(instance_plan) != num_examples + 1:
                        raise ValueError(
                            f"instance_plan length {len(instance_plan)} != "
                            f"num_examples+1 ({num_examples + 1}) for task 5168d44c"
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
                                f"for task 5168d44c"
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
                    f"Failed to build a complete episode for task 5168d44c "
                    f"after 5 attempts"
                )

            dataset.append((ex_in, ex_out, pr_in, pr_out, {
                "id":         f"5168d44c-rearc-llm_{_sn + 1}",
                "concept":    "RE-ARC LLM",
                "operations": ops,
                "selections": sels,
            }))

        return dataset
