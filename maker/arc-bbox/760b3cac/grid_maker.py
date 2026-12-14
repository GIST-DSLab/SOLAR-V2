"""
ARC Task: 760b3cac (RE-ARC) — LLM-generated grid_maker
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
    bgc = random.choice(cols)
    # objc != 0: Copy/Paste treat 0 as transparent
    objc = random.choice([c for c in cols if c not in (bgc, 0)])
    indc = random.choice([c for c in cols if c not in (bgc, objc)])
    return {"bgc": bgc, "objc": objc, "indc": indc}


def _unif(lb, ub, rng):
    a, b = rng
    if b < a:
        b = a
    lo = a + int(round(lb * (b - a)))
    hi = a + int(round(ub * (b - a)))
    return random.randint(min(lo, hi), max(lo, hi))


def _is_indicator(cells):
    if len(cells) != 5:
        return False
    rs = [r for r, _ in cells]; cs = [c for _, c in cells]
    r0, c0 = min(rs), min(cs)
    if max(rs) - r0 != 2 or max(cs) - c0 != 2:
        return False
    box = {(r0 + i, c0 + j) for i in range(3) for j in range(3) if i != 1 or j != 1}
    corners = {(r0, c0), (r0, c0 + 2), (r0 + 2, c0), (r0 + 2, c0 + 2)}
    s = set(cells)
    return len(s & box) == 4 and len(s & corners) == 1


def generate(diff_lb, diff_ub, max_h=30, max_w=30, bgc=0, objc=1, indc=2) -> dict:
    lim = min(max_h, max_w)
    objL = {(0, 0), (1, 0), (1, 1), (1, 2), (2, 1)}
    h = _unif(diff_lb, diff_ub, (5, lim))
    w = _unif(diff_lb, diff_ub, (3, max(3, (lim - 1) // 2)))
    w = 2 * w + 1
    objh = _unif(diff_lb, diff_ub, (1, h - 3))
    bmax = max(0, (w // 2 - 1) // 3)  # keep the mirrored copy inside the grid
    objw = _unif(diff_lb, diff_ub, (min(1, bmax), bmax))
    objw = 2 * objw + 1
    gi = np.full((h, w), bgc, dtype=int)
    if random.choice((True, False)):
        obj = objL; sgn = -1
    else:
        obj = {(i, 2 - j) for i, j in objL}; sgn = 1
    for i, j in obj:
        gi[h - 3 + i, w // 2 - 1 + j] = indc
    inds = {(i, j) for i in range(objh) for j in range(objw)}

    def nbrs(s):
        out = set()
        for (i, j) in s:
            for di in (-1, 0, 1):
                for dj in (-1, 0, 1):
                    if di or dj:
                        out.add((i + di, j + dj))
        return out

    def width(s):
        js = [j for _, j in s]
        return max(js) - min(js) + 1

    while True:
        objx = {random.choice(sorted(inds))}
        numcd = _unif(diff_lb, diff_ub, (0, (objh * objw) // 2))
        numc = random.choice((numcd, objh * objw - numcd))
        numc = min(max(1, numc), objh * objw)
        for _ in range(numc - 1):
            objx.add(random.choice(sorted((inds - objx) & nbrs(objx))))
        while width(objx) != objw:
            objx.add(random.choice(sorted((inds - objx) & nbrs(objx))))
        if not _is_indicator(sorted(objx)):  # object must not look like the indicator
            break
    mi = min(i for i, _ in objx); mj = min(j for _, j in objx)
    objx = {(i - mi, j - mj) for i, j in objx}
    objh = max(i for i, _ in objx) + 1
    objw = max(j for _, j in objx) + 1
    loci = random.randint(0, h - 3 - objh)
    locj = w // 2 - objw // 2
    plcd = {(i + loci, j + locj) for i, j in objx}
    for i, j in plcd:
        gi[i, j] = objc
    go = gi.copy()
    lj = min(j for _, j in plcd); rj = max(j for _, j in plcd)
    for i, j in plcd:
        go[i, lj + rj - j + objw * sgn] = objc
    k = random.choice((0, 1, 2, 3))
    gi = np.rot90(gi, k); go = np.rot90(go, k)
    return {"input": gi.tolist(), "output": go.tolist()}


def derive_operations(I, O=None, examples=None):
    I = np.asarray(I, dtype=int)
    hi, wi = I.shape
    bgc = Counter(I.flatten().tolist()).most_common(1)[0][0]
    groups = {}
    for r in range(hi):
        for c in range(wi):
            if I[r, c] != bgc:
                groups.setdefault(int(I[r, c]), []).append((r, c))
    indcol = next(col for col, cells in groups.items() if _is_indicator(cells))
    ind = groups[indcol]
    objcol = next(col for col in groups if col != indcol)
    obj = groups[objcol]
    rs = [r for r, _ in ind]; cs = [c for _, c in ind]
    down = sum(1 for r in rs if r == max(rs)) == 2
    up = sum(1 for r in rs if r == min(rs)) == 2
    right = sum(1 for c in cs if c == max(cs)) == 2
    left = sum(1 for c in cs if c == min(cs)) == 2
    vertical = down or up
    dr = int(down) - int(up)
    dc = int(right) - int(left)
    orr = min(r for r, _ in obj); oc = min(c for _, c in obj)
    oh = max(r for r, _ in obj) - orr + 1
    ow = max(c for _, c in obj) - oc + 1
    tr, tc = orr + dr * oh, oc + dc * ow
    ops, sels = [], []
    block = I[orr:orr + oh, oc:oc + ow]
    flipped = np.flipud(block) if vertical else np.fliplr(block)
    mirror = not np.array_equal(flipped, block)
    # The mirrored copy may hang off the grid edge, and a paste cannot start at a
    # negative position. Paste only the part that lands inside the grid: first work
    # out which rows/columns of the target are visible, then copy the matching
    # sub-block of the source (the mirror reverses the axis, so the source
    # sub-block is the mirror image of the visible range).
    vr0, vr1 = max(tr, 0), min(tr + oh, hi)
    vc0, vc1 = max(tc, 0), min(tc + ow, wi)
    if vr1 > vr0 and vc1 > vc0:
        ar, br = vr0 - tr, vr1 - tr          # visible rows, relative to the target block
        ac, bc = vc0 - tc, vc1 - tc          # visible columns
        if mirror and vertical:
            sr0, sr1, sc0, sc1 = oh - br, oh - ar, ac, bc
        elif mirror:
            sr0, sr1, sc0, sc1 = ar, br, ow - bc, ow - ac
        else:
            sr0, sr1, sc0, sc1 = ar, br, ac, bc
        ops.append(28); sels.append([orr + sr0, oc + sc0, sr1 - sr0 - 1, sc1 - sc0 - 1])
        ops.append(30); sels.append([vr0, vc0, 0, 0])
        if mirror:
            ops.append(27 if vertical else 26); sels.append([vr0, vc0, vr1 - vr0 - 1, vc1 - vc0 - 1])
    ops.append(34); sels.append([0, 0, hi - 1, wi - 1])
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
                        f"num_examples+1 ({num_examples + 1}) for task 760b3cac"
                    )
                if instance_plan is not None:
                    if len(instance_plan) != num_examples + 1:
                        raise ValueError(
                            f"instance_plan length {len(instance_plan)} != "
                            f"num_examples+1 ({num_examples + 1}) for task 760b3cac"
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
                                f"for task 760b3cac"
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
                    f"Failed to build a complete episode for task 760b3cac "
                    f"after 5 attempts"
                )

            dataset.append((ex_in, ex_out, pr_in, pr_out, {
                "id":         f"760b3cac-rearc-llm_{_sn + 1}",
                "concept":    "RE-ARC LLM",
                "operations": ops,
                "selections": sels,
            }))

        return dataset
