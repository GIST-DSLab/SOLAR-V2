"""
ARC Task: 045e512c (RE-ARC) — LLM-generated grid_maker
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

DIRS8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def sample_colors(num_examples=None) -> dict:
    cols = list(range(10))
    bgc, objc = random.sample(cols, 2)
    remcols = [c for c in cols if c not in (bgc, objc)]
    ncols = random.randint(1, 8)
    ccols = random.sample(remcols, ncols)
    return {"bgc": bgc, "objc": objc, "ccols": ccols}


def _unifint(lb, ub, rng):
    a, b = rng
    lo = a + (b - a) * lb
    hi = a + (b - a) * ub
    return max(a, min(b, int(round(random.uniform(lo, hi)))))


def _connected8(cells):
    cells = set(cells)
    if not cells:
        return False
    start = next(iter(cells))
    seen = {start}
    stack = [start]
    while stack:
        r, c = stack.pop()
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                n = (r + dr, c + dc)
                if n in cells and n not in seen:
                    seen.add(n)
                    stack.append(n)
    return len(seen) == len(cells)


def generate(diff_lb, diff_ub, max_h=30, max_w=30, bgc=0, objc=1, ccols=None, **kw):
    if ccols is None or len(ccols) == 0:
        ccols = [c for c in range(10) if c not in (bgc, objc)]
    h = _unifint(diff_lb, diff_ub, (11, max(11, max_h)))
    w = _unifint(diff_lb, diff_ub, (11, max(11, max_w)))
    while True:
        oh = _unifint(diff_lb, diff_ub, (2, min(4, (h - 2) // 3)))
        ow = _unifint(diff_lb, diff_ub, (2, min(4, (w - 2) // 3)))
        bounds = {(i, j) for i in range(oh) for j in range(ow)}
        c1 = (random.randint(0, oh - 1), 0)
        c2 = (0, random.randint(0, ow - 1))
        c3 = (oh - 1, random.randint(0, ow - 1))
        c4 = (random.randint(0, oh - 1), ow - 1)
        obj = {c1, c2, c3, c4}
        remcands = sorted(bounds - obj)
        ncells = _unifint(diff_lb, diff_ub, (0, len(remcands)))
        for _ in range(ncells):
            loc = random.choice(remcands)
            obj.add(loc)
            remcands.remove(loc)
        if _connected8(obj):
            break
    loci = random.randint(oh + 1, h - 2 * oh - 1)
    locj = random.randint(ow + 1, w - 2 * ow - 1)
    gi = np.full((h, w), bgc, dtype=int)
    go = np.full((h, w), bgc, dtype=int)
    sobj = [(i + loci, j + locj) for i, j in obj]
    for i, j in sobj:
        gi[i, j] = objc
        go[i, j] = objc
    ndirs = _unifint(diff_lb, diff_ub, (1, 8))
    dirs = random.sample(DIRS8, ndirs)
    dcols = [random.choice(ccols) for _ in range(ndirs)]
    hb = {loci - 2, loci + oh + 1}
    vb = {locj - 2, locj + ow + 1}
    for (dr, dc), col in zip(dirs, dcols):
        ind = [(i + dr * (oh + 1), j + dc * (ow + 1)) for i, j in sobj]
        ind = [(i, j) for i, j in ind if i in hb or j in vb]
        nd = _unifint(diff_lb, diff_ub, (0, len(ind) - 1))
        ninds = len(ind) - nd
        ind = random.sample(ind, ninds)
        if 0 < len(ind) < len(sobj):
            for i, j in ind:
                if 0 <= i < h and 0 <= j < w:
                    gi[i, j] = col
            for k in range(1, 10):
                for i, j in sobj:
                    ii, jj = i + k * dr * (oh + 1), j + k * dc * (ow + 1)
                    if 0 <= ii < h and 0 <= jj < w:
                        go[ii, jj] = col
    return {"input": gi.tolist(), "output": go.tolist()}


def derive_operations(I, O, examples=None):
    I = np.asarray(I, dtype=int)
    O = np.asarray(O, dtype=int)
    H, W = I.shape
    ops, sels = [], []

    # background: the canvas colour the generator paints first (dominant colour)
    bgc = Counter(I.flatten().tolist()).most_common(1)[0][0]

    # main object = largest 8-connected single-colour component
    seen = np.zeros_like(I, dtype=bool)
    best = []
    for r in range(H):
        for c in range(W):
            if seen[r, c] or I[r, c] == bgc:
                continue
            col = I[r, c]
            comp, stack = [], [(r, c)]
            seen[r, c] = True
            while stack:
                a, b = stack.pop()
                comp.append((a, b))
                for da in (-1, 0, 1):
                    for db in (-1, 0, 1):
                        na, nb = a + da, b + db
                        if 0 <= na < H and 0 <= nb < W and not seen[na, nb] and I[na, nb] == col:
                            seen[na, nb] = True
                            stack.append((na, nb))
            if len(comp) > len(best):
                best = comp
    r0 = min(a for a, _ in best)
    c0 = min(b for _, b in best)
    oh = max(a for a, _ in best) - r0 + 1
    ow = max(b for _, b in best) - c0 + 1
    shape = sorted((a - r0, b - c0) for a, b in best)
    sy, sx = oh + 1, ow + 1

    def runs(cells):
        # group cells into horizontal runs -> rectangles [r, c, 0, len-1]
        out = []
        cells = sorted(set(cells))
        i = 0
        while i < len(cells):
            r, c = cells[i]
            j = i
            while j + 1 < len(cells) and cells[j + 1] == (r, cells[j][1] + 1):
                j += 1
            out.append([r, c, 0, cells[j][1] - c])
            i = j + 1
        return out

    grid = I.copy()
    for dr, dc in DIRS8:
        br, bc = r0 + dr * sy, c0 + dc * sx
        first = [(br + a, bc + b) for a, b in shape]
        vis = [(a, b) for a, b in first if 0 <= a < H and 0 <= b < W]
        cols = [I[a, b] for a, b in vis if I[a, b] != bgc]
        if not cols:
            continue
        col = int(cols[0])
        # 1) complete the indicator into a full copy of the object in colour col
        todo = [(a, b) for a, b in vis if grid[a, b] != col]
        for rect in runs(todo):
            ops.append(col); sels.append(rect)
        for a, b in todo:
            grid[a, b] = col
        # 2) copy the completed block (its full bbox) and propagate outward
        copied = False
        k = 2
        while True:
            tr, tc = r0 + k * dr * sy, c0 + k * dc * sx
            cells = [(tr + a, tc + b) for a, b in shape]
            vis = [(a, b) for a, b in cells if 0 <= a < H and 0 <= b < W]
            if not vis:
                break
            # Paste is transparent to 0, so a colour-0 copy must be painted
            if col != 0 and 0 <= tr and tr + oh <= H and 0 <= tc and tc + ow <= W:
                if not copied:
                    # full rectangle of the first completed copy
                    ops.append(29); sels.append([br, bc, oh - 1, ow - 1])
                    copied = True
                ops.append(30); sels.append([tr, tc, 0, 0])
            else:
                # copy runs past the grid edge: paint only its on-grid cells
                for rect in runs(vis):
                    ops.append(col); sels.append(rect)
            for a, b in vis:
                grid[a, b] = col
            k += 1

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
                        f"num_examples+1 ({num_examples + 1}) for task 045e512c"
                    )
                if instance_plan is not None:
                    if len(instance_plan) != num_examples + 1:
                        raise ValueError(
                            f"instance_plan length {len(instance_plan)} != "
                            f"num_examples+1 ({num_examples + 1}) for task 045e512c"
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
                                f"for task 045e512c"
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
                    f"Failed to build a complete episode for task 045e512c "
                    f"after 5 attempts"
                )

            dataset.append((ex_in, ex_out, pr_in, pr_out, {
                "id":         f"045e512c-rearc-llm_{_sn + 1}",
                "concept":    "RE-ARC LLM",
                "operations": ops,
                "selections": sels,
            }))

        return dataset
